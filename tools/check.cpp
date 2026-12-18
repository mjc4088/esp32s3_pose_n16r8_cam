#include "pose.h"
#include <cstdio>
#include <vector>
#include <cstring>
#include <chrono>
static void progress(int,int) {}
static void tick() {}
int main(int argc, char **argv) {
  if (argc!=4) return 2;
  FILE *rgb=fopen(argv[1],"rb"), *f=fopen(argv[2],"rb");
  std::vector<uint8_t> frame(224*224*3), flash;
  if (!rgb || !f || fread(frame.data(),1,frame.size(),rgb)!=frame.size()) return 3;
  fclose(rgb);
  if (isEmbedded()) {
    flash.resize(modelSize());
    if (fread(flash.data(),1,flash.size(),f)!=flash.size() || fgetc(f)!=EOF ||
        !checkFlash(flash.data(),flash.size(),tick)) return 4;
  }
  std::vector<float> arena(workBytes()/4);
  float logits[720];
  Prediction result;
  auto start=std::chrono::steady_clock::now();
  bool ok=infer(frame.data(),isEmbedded()?flash.data():nullptr,isEmbedded()?nullptr:f,
                arena.data(),result,progress,tick,logits);
  fclose(f);
  auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now()-start).count();
  printf("%s ok=%d layer=%d yaw=%d pitch=%d dual=%u host_ms=%lld\n",modelName(),ok,
         result.failedLayer,result.yaw,result.pitch,result.dualTiles,(long long)ms);
  if (!ok) return 5;
  FILE *out=fopen(argv[3],"wb");
  return !out || fwrite(logits,4,720,out)!=720 || fclose(out)!=0;
}
