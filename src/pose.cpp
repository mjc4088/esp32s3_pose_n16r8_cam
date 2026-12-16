#include "pose.h"
#include "conv_worker.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#ifdef ARDUINO_ARCH_ESP32
#include <esp_heap_caps.h>
#include "model_config.h"
#endif

namespace {
enum Op { Input, Spatial, Depth, Point, Pool, Shuffle, Average,
          Patch, ChannelNorm, Depth7, GeluPoint, ScaleAdd, Depth5, DepthH, DepthV,
          GeluAct, Clip6, Affine, Avg2, Concat, Residual, Multiply, HardGate,
          SigmoidGate, Position, ClassToken, TokenAttn, WindowAttn };
struct Layer {
  Op op;
  int w, c, a, b, first, stride, relu;
  unsigned offset, weights;
  int pixels() const { return w < 0 ? -w : w*w; }
};
#include "selected.h"
#ifdef ARDUINO_ARCH_ESP32
static_assert(selectedModelId == MODEL_ID, "Model mismatch. Check the PlatformIO pre-build script.");
#endif
constexpr int count = sizeof(layers) / sizeof(layers[0]);
constexpr int tileWords = 8192;
using Tick = void (*)();

struct FreeBlock {
  void operator()(float *p) const { free(p); }
};
using Block = std::unique_ptr<float[], FreeBlock>;
Block reserveWords(int n, bool external = false) {
#ifdef ARDUINO_ARCH_ESP32
  return Block(static_cast<float *>(heap_caps_malloc(n * sizeof(float), MALLOC_CAP_8BIT |
                      (external ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL))));
#else
  return Block(static_cast<float *>(malloc(n * sizeof(float))));
#endif
}

uint32_t crcStep(uint32_t state, const uint8_t *p, size_t n) {
  static const uint32_t lut[] = {
    0,0x1db71064,0x3b6e20c8,0x26d930ac,0x76dc4190,0x6b6b51f4,0x4db26158,0x5005713c,
    0xedb88320,0xf00f9344,0xd6d6a3e8,0xcb61b38c,0x9b64c2b0,0x86d3d2d4,0xa00ae278,0xbdbdf21c
  };
  while (n--) {
    state ^= *p++;
    state = (state >> 4) ^ lut[state & 15];
    state = (state >> 4) ^ lut[state & 15];
  }
  return state;
}

// One forward pass over MODEL.BIN. Only a single bank of filter rows is live.
class Weights {
  const uint8_t *flash;
  FILE *file;
  Block bank, large;
  unsigned crc = ~0U;
 public:
  unsigned pos = 0;
  Weights(const uint8_t *f, FILE *sd) : flash(f), file(sd), bank(reserveWords(tileWords)) {}
  bool ready() const {
    return bank && (flash || (file && !fseek(file, 0, SEEK_END) &&
           ftell(file) == long(modelBytes) && !fseek(file, 0, SEEK_SET)));
  }
  const float *take(int n) {
    const unsigned bytes = unsigned(n) * 4;
    if (n <= 0 || bytes > modelBytes - pos) return nullptr;
    large.reset();
    if (n > tileWords) large = reserveWords(n, true);
    float *p = n > tileWords ? large.get() : bank.get();
    if (!p) return nullptr;
    if (flash) memcpy(p, flash + pos, bytes);
    else {
      if (fread(p, 1, bytes, file) != bytes) return nullptr;
      crc = crcStep(crc, reinterpret_cast<const uint8_t *>(p), bytes);
    }
    pos += bytes;
    return p;
  }
  bool complete() const { return pos == modelBytes && (flash || ~crc == modelCrc); }
};

inline float gelu(float x) {
  return .5f*x*(1.f + erff(.7071067811865475f*x));
}

// Reuse a packed input tile in internal SRAM on both cores. Output rows are
// disjoint. Keep each dot product in training order, with four accumulators.
bool point(const Layer &l, const float *src, float *dst, Weights &weights,
           float *tile, ConvWorker &worker, Tick tick) {
  int in = layers[l.a].c, lanes = in-l.first, rec = lanes+1;
  int batch = std::max(1, tileWords / rec);
  int rows = std::min(128, tileWords / lanes);
  if (!rows) return false;
  for (int o = 0; o < l.c; o += batch) {
    int num = std::min(batch, l.c-o);
    const float *f = weights.take(num * rec);
    if (!f) return false;
    for (int p = 0; p < l.pixels(); p += rows) {
      int size = std::min(rows, l.pixels()-p);
      if (!l.first) memcpy(tile, src + p*in, size*lanes*4);
      else for (int t = 0; t < size; ++t)
        memcpy(tile + t*lanes, src + (p+t)*in + l.first, lanes*4);
      auto calculate = [&](int start, int end) {
        for (int t = start; t < end; ++t) {
          const float *x = tile + t*lanes;
          float *out = dst + (p+t)*l.c + o;
          int j = 0;
          for (; j+3 < num; j += 4) {
            const float *a = f+j*rec, *b = a+rec, *c = b+rec, *d = c+rec;
            float s0=a[0], s1=b[0], s2=c[0], s3=d[0];
            for (int k = 0; k < lanes; ++k) {
              float v = x[k];
              s0 += v*a[k+1]; s1 += v*b[k+1];
              s2 += v*c[k+1]; s3 += v*d[k+1];
            }
            out[j]=s0; out[j+1]=s1; out[j+2]=s2; out[j+3]=s3;
          }
          for (; j < num; ++j) {
            const float *a = f + j*rec;
            float sum = a[0];
            for (int k = 0; k < lanes; ++k) sum += x[k]*a[k+1];
            out[j] = sum;
          }
          if (l.relu) for (int k = 0; k < num; ++k) out[k] = std::max(0.f,out[k]);
          if (l.op == GeluPoint) for (int k = 0; k < num; ++k) out[k] = gelu(out[k]);
        }
      };
      worker.compute(size, lanes*num, calculate);
      tick();
    }
  }
  return true;
}

bool convolve(const Layer &l, const float *src, float *dst, Weights &weights,
              ConvWorker &worker, Tick tick) {
  const Layer &in = layers[l.a];
  const bool full = l.op == Spatial, wide = l.op == Depth7;
  int k = wide ? 7 : l.op == Depth || full ? 3 : 5;
  int h = l.op == DepthH ? 1 : k, w = l.op == DepthV ? 1 : k;
  int lanes = full ? in.c : 1, rec = h*w*lanes+1;
  int batch = wide ? l.c : std::min(l.c, std::max(1,tileWords/rec));
  for (int o=0; o<l.c; o+=batch) {
    int n = std::min(batch, l.c-o);
    auto f = weights.take(n*rec);
    if (!f) return false;
    int chunk = std::max(2, std::min(256, 524288/(n*rec)));
    for (int p=0; p<l.pixels(); p+=chunk) {
      int size = std::min(chunk, l.pixels()-p);
      worker.compute(size, n*rec, [&](int start,int end) {
        for (int i=start; i<end; ++i) {
          int y = (p+i)/l.w*l.stride-h/2, x = (p+i)%l.w*l.stride-w/2;
          float *out = dst+(p+i)*l.c+o;
          for (int j=0; j<n; ++j) out[j] = wide ? f[j] : f[j*rec];
          for (int r=std::max(0,-y); r<std::min(h,in.w-y); ++r)
            for (int s=std::max(0,-x); s<std::min(w,in.w-x); ++s) {
              const float *v = src+((y+r)*in.w+x+s)*in.c;
              int tap = r*w+s;
              if (full) {
                for (int j=0; j<n; ++j) {
                  const float *a = f+j*rec+1+tap*lanes;
                  float sum = out[j];
                  for (int z=0; z<lanes; ++z) sum += v[z]*a[z];
                  out[j] = sum;
                }
              } else if (wide) {
                for (int j=0; j<n; ++j) out[j] += v[j]*f[(tap+1)*n+j];
              } else {
                for (int j=0; j<n; ++j) out[j] += v[o+j]*f[j*rec+1+tap];
              }
            }
          if (l.relu) for (int j=0; j<n; ++j) out[j]=std::max(0.f,out[j]);
        }
      });
      tick();
    }
  }
  return true;
}

bool attention(const Layer &l, const float *src, float *dst, Weights &weights,
               float *scores, Tick tick) {
  bool swin = l.op == WindowAttn;
  int n = swin ? 49 : -l.w, dim = l.c/l.first, shift = swin ? l.stride : 0;
  float scale = 1.f/sqrtf(float(dim));
  for (int head=0; head<l.first; ++head) {
    const float *bias = swin ? weights.take(n*n) : nullptr;
    if (swin && !bias) return false;
    for (int win=0; win<l.pixels()/n; ++win) {
      int y0 = swin ? win/(l.w/7)*7+shift : 0;
      int x0 = swin ? win%(l.w/7)*7+shift : 0;
      auto pos = [&](int i) {
        return swin ? (y0+i/7)%l.w*l.w+(x0+i%7)%l.w : i;
      };
      auto region = [&](int i) { return 2*(y0+i/7>=l.w)+(x0+i%7>=l.w); };
      for (int i=0; i<n; ++i) {
        const float *q = src+3*pos(i)*l.c+head*dim;
        float peak = -INFINITY;
        for (int j=0; j<n; ++j) {
          const float *k = src+(3*pos(j)+1)*l.c+head*dim;
          float dot = 0;
          for (int z=0; z<dim; ++z) dot += q[z]*k[z];
          float score = dot*scale;
          if (swin) {
            score += bias[i*n+j];
            if (shift && region(i)!=region(j)) score -= 100.f;
          }
          scores[j]=score;
          peak=std::max(peak,score);
        }
        float *vsum = scores+n;
        std::fill_n(vsum,dim,0.f);
        float sum=0;
        for (int j=0; j<n; ++j) {
          float prob=expf(scores[j]-peak);
          const float *v = src+(3*pos(j)+2)*l.c+head*dim;
          sum += prob;
          for (int z=0; z<dim; ++z) vsum[z] += prob*v[z];
        }
        float *out=dst+pos(i)*l.c+head*dim;
        for (int z=0; z<dim; ++z) out[z]=vsum[z]/sum;
        tick();
      }
    }
  }
  return true;
}

bool transform(const Layer &l, const float *src, const float *other, float *dst,
               Weights &weights, Tick tick) {
  const Layer &in=layers[l.a], &rhs=layers[l.b];
  const int c=l.c;
  int params = l.op==ChannelNorm || l.op==Affine ? 2*c : l.op==ScaleAdd ? c : 0;
  auto f = params ? weights.take(params) : nullptr;
  if (params && !f) return false;
  if (l.op==Average) {
    std::fill_n(dst,c,0.f);
    for (int p=0; p<in.pixels(); ++p) {
      for (int j=0; j<c; ++j) dst[j]+=src[p*c+j];
      if (!(p%32)) tick();
    }
    for (int j=0; j<c; ++j) dst[j]/=in.pixels();
    return true;
  }
  for (int p=0; p<l.pixels(); ++p) {
    if (!(p%16)) tick();
    float *v=dst+p*c;
    int y=l.w>0 ? p/l.w : 0, x=l.w>0 ? p%l.w : 0;
    switch (l.op) {
      case Pool: case Avg2: {
        bool maxpool=l.op==Pool;
        int top=2*y-int(maxpool), left=2*x-int(maxpool), n=maxpool?3:2;
        std::fill_n(v,c,maxpool ? -INFINITY : 0.f);
        for (int iy=std::max(0,top); iy<std::min(in.w,top+n); ++iy)
          for (int ix=std::max(0,left); ix<std::min(in.w,left+n); ++ix) {
            auto a=src+(iy*in.w+ix)*c;
            for (int j=0; j<c; ++j) v[j]=maxpool ? std::max(v[j],a[j]) : v[j]+a[j]*.25f;
          }
        break;
      }
      case Patch: {
        int k=l.stride;
        for (int r=0; r<k; ++r)
          for (int s=0; s<k; ++s)
            memcpy(v+(l.first?s*k+r:r*k+s)*in.c,src+((y*k+r)*in.w+x*k+s)*in.c,in.c*4);
        break;
      }
      case Shuffle:
        for (int j=0; j<c/2; ++j) {
          v[2*j]=src[p*in.c+j]; v[2*j+1]=other[p*rhs.c+j];
        }
        break;
      case Concat:
        memcpy(v,src+p*in.c,in.c*4);
        memcpy(v+in.c,other+p*rhs.c,(c-in.c)*4);
        break;
      case ChannelNorm: {
        auto a=src+p*c;
        float mean=0, var=0;
        for (int j=0;j<c;++j) mean+=a[j];
        mean/=c;
        for (int j=0;j<c;++j) { float d=a[j]-mean; var+=d*d; }
        float inv=1.f/sqrtf(var/c+(l.first?1e-5f:1e-6f));
        for (int j=0;j<c;++j) v[j]=(a[j]-mean)*inv*f[j]+f[c+j];
        break;
      }
      case ClassToken: memcpy(v,src,c*4); break;
      case Position: {
        const float *bias=weights.take(c);
        if (!bias) return false;
        for (int j=0;j<c;++j) v[j]=bias[j]+(p?src[(p-1)*c+j]:0.f);
        break;
      }
      case HardGate: case SigmoidGate: {
        const float *gate=other+((y*rhs.w/l.w)*rhs.w+x*rhs.w/l.w)*c;
        for (int j=0;j<c;++j) {
          float alpha=l.op==HardGate ? std::max(0.f,std::min(1.f,(gate[j]+3.f)/6.f))
                                     : 1.f/(1.f+expf(-gate[j]));
          v[j]=src[p*c+j]*alpha;
        }
        break;
      }
      default:
        for (int j=0;j<c;++j) {
          int t=p*c+j;
          float a=src[t];
          switch (l.op) {
            case Affine: v[j]=a*f[j]+f[c+j]; break;
            case ScaleAdd: v[j]=a*f[j]+other[t]; break;
            case Residual: v[j]=a+other[t]; break;
            case Multiply: v[j]=a*other[t]; break;
            case Clip6: v[j]=std::min(6.f,std::max(0.f,a)); break;
            case GeluAct: v[j]=gelu(a); break;
            default: return false;
          }
        }
    }
  }
  return true;
}
}  // namespace

const char *modelName() { return architecture; }
bool isEmbedded() { return embedded; }
unsigned modelSize() { return modelBytes; }
unsigned workBytes() { return arenaWords*4; }

bool checkFlash(const uint8_t *data, unsigned bytes, Tick tick) {
  if (!data || bytes!=modelBytes) return false;
  uint32_t crc=~0U;
  for (unsigned p=0; p<bytes; p+=16384) {
    crc=crcStep(crc,data+p,std::min(16384u,bytes-p));
    tick();
  }
  return ~crc==modelCrc;
}

bool infer(const uint8_t *rgb, const uint8_t *flash, FILE *card, float *arena,
           Prediction &result, void (*progress)(int,int), Tick tick, float *logits) {
  result=Prediction{};
  Weights weights(flash,card);
  Block tile=reserveWords(tileWords);
  if (!arena || !rgb || !tile || !weights.ready()) return false;
  ConvWorker worker;
  const float mean[3]={.485f,.456f,.406f}, sigma[3]={.229f,.224f,.225f};
  float *input=arena+layers[0].offset;
  for (int i=0;i<224*224*3;++i) input[i]=(rgb[i]/255.f-mean[i%3])/sigma[i%3];
  for (int i=1;i<count;++i) {
    const Layer &l=layers[i];
    result.failedLayer=i;
    if (weights.pos!=l.weights || l.offset+l.pixels()*l.c>arenaWords) return false;
    progress(i,count-1);
    auto a=arena+layers[l.a].offset, b=arena+layers[l.b].offset, dst=arena+l.offset;
    bool ok;
    switch (l.op) {
      case Point: case GeluPoint:
        ok=point(l,a,dst,weights,tile.get(),worker,tick); break;
      case Spatial: case Depth: case Depth5: case DepthH: case DepthV: case Depth7:
        ok=convolve(l,a,dst,weights,worker,tick); break;
      case WindowAttn: case TokenAttn:
        ok=attention(l,a,dst,weights,tile.get(),tick); break;
      default: ok=transform(l,a,b,dst,weights,tick);
    }
    if (!ok) return false;
    tick();
  }
  if (!weights.complete()) return false;
  auto best=[&](int id,int offset) {
    auto scores=arena+layers[id].offset;
    for (int j=0;j<360;++j) if (!std::isfinite(scores[j])) return -1;
    if (logits) memcpy(logits+offset,scores,360*4);
    return int(std::max_element(scores,scores+360)-scores);
  };
  result.yaw=best(yawLayer,0);
  result.pitch=best(pitchLayer,360);
  result.mathMs=worker.mathUs/1000;
  result.dualTiles=worker.parallelTiles;
  result.failedLayer=0;
  return result.yaw>=0 && result.pitch>=0;
}
