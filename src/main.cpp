#include <Arduino.h>
#include <SD_MMC.h>
#include <esp_camera.h>
#include <esp_heap_caps.h>
#include <atomic>
#include <memory>
#include <new>
#include "board_pins.h"
#include "model_config.h"
#include "bmp_input.h"
#include "pose.h"

SET_LOOP_TASK_STACK_SIZE(16*1024);
extern const uint8_t flashStart[] asm("_binary_weights_bin_start");
extern const uint8_t flashEnd[] asm("_binary_weights_bin_end");
extern const uint8_t sampleStart[] asm("_binary_sample_rgb_start");
extern const uint8_t sampleEnd[] asm("_binary_sample_rgb_end");

namespace {
constexpr size_t rgbBytes=224*224*3;
uint8_t *rgb=nullptr;
float *arena=nullptr;
bool ready=false, mounted=false, cameraOn=false;
std::atomic<unsigned> uartErrors{0};

void tick() {
  static uint32_t last=0;
  uint32_t now=millis();
  if (now-last>=25) { last=now; delay(1); }
}
void report(int layer,int total) {
  if (layer==1 || layer==total || layer%10==0)
    Serial.printf("Layer %d/%d\n",layer,total);
}
bool mountCard() {
  if (mounted) return true;
  if (!SD_MMC.setPins(pins::sdClk,pins::sdCmd,pins::sdD0)) {
    Serial.println("Invalid SD_MMC pins."); return false;
  }
  // Single data line on the onboard socket. Never format a failed mount.
  for (int khz : {20000, 4000}) {
    if (SD_MMC.begin("/sdcard",true,false,khz)) {
      mounted=true;
      Serial.printf("TF ready: SD_MMC 1-bit, %d kHz\n",khz);
      return true;
    }
    SD_MMC.end();
  }
  Serial.println("Cannot mount TF. Check FAT32 and board_pins.h.");
  return false;
}

void run(const char *label, const uint8_t *pixels) {
  FILE *model=nullptr;
  if (!isEmbedded()) {
    if (!mountCard()) return;
    model=fopen("/sdcard" POSE_SD_PATH,"rb");
    if (!model) {
      Serial.printf("Cannot open SD %s for %s. Check card and filename.\n",POSE_SD_PATH,modelName());
      SD_MMC.end(); mounted=false;
      return;
    }
    long bytes = fseek(model,0,SEEK_END)==0 ? ftell(model) : -1;
    if (bytes!=long(modelSize()) || fseek(model,0,SEEK_SET)!=0) {
      Serial.printf("Invalid SD %s for %s: expected %u bytes, got %ld.\n",
                    POSE_SD_PATH,modelName(),modelSize(),bytes);
      fclose(model);
      return;
    }
  }
  Prediction p;
  Serial.printf("%s | MODEL %d | %s | %s\n",label,MODEL_ID,modelName(),isEmbedded()?"Flash":"SD " POSE_SD_PATH);
  uint32_t start=millis();
  bool ok=infer(pixels,isEmbedded()?flashStart:nullptr,model,arena,p,report,tick,nullptr);
  uint32_t elapsed=millis()-start;
  if (model) fclose(model);
  if (ok)
    Serial.printf("%s yaw=%d pitch=%d elapsed_ms=%lu conv_math_ms=%u dual_tiles=%u\n",
                  label,p.yaw,p.pitch,(unsigned long)elapsed,p.mathMs,p.dualTiles);
  else {
    Serial.printf("Inference failed at layer %d. Check model size/CRC, TF and memory.\n",p.failedLayer);
    if (!isEmbedded()) { SD_MMC.end(); mounted=false; }
  }
  Serial.printf("Min stack=%u free_psram=%u\n",(unsigned)uxTaskGetStackHighWaterMark(nullptr),
                (unsigned)ESP.getFreePsram());
}

bool decodeBmp(FILE *file,const uint8_t *memory=nullptr,uint32_t n=0) {
  std::unique_ptr<BmpInput> bmp(new (std::nothrow) BmpInput);
  if (!bmp || !(file ? bmp->open(file) : bmp->openMemory(memory,n))) return false;
  for (int y=0; y<224; ++y) {
    if (!bmp->readRow(y,rgb+y*224*3)) return false;
    tick();
  }
  return true;
}

void fromCard(const String &name) {
  String ext=name.substring(name.lastIndexOf('.')+1);
  bool bmp=ext.equalsIgnoreCase("BMP");
  if ((!bmp && !ext.equalsIgnoreCase("RGB")) || name.startsWith("/") ||
      name.indexOf("..")>=0 || name.indexOf('\\')>=0 || name.indexOf(':')>=0) {
    Serial.println("Use TEST, CAM, INFO or a relative .bmp/.rgb path."); return;
  }
  if (!mountCard()) return;
  FILE *file=fopen((String("/sdcard/")+name).c_str(),"rb");
  if (!file) {
    Serial.println("Cannot open image. Verify TF path.");
    SD_MMC.end(); mounted=false;
    return;
  }
  bool ok=bmp ? decodeBmp(file) :
          (fread(rgb,1,rgbBytes,file)==rgbBytes && fgetc(file)==EOF && !ferror(file));
  fclose(file);
  if (ok) run(name.c_str(),rgb);
  else Serial.println("Expected 512x512 uncompressed 24-bit BMP or 224x224 RGB888.");
}

bool startCamera() {
  if (cameraOn) return true;
  camera_config_t c={};
  c.pin_pwdn=pins::pwdn; c.pin_reset=pins::reset;
  c.pin_sccb_sda=pins::sda; c.pin_sccb_scl=pins::scl;
  c.pin_xclk=pins::xclk; c.pin_pclk=pins::pclk;
  c.pin_vsync=pins::vsync; c.pin_href=pins::href;
  c.pin_d0=pins::d0; c.pin_d1=pins::d1; c.pin_d2=pins::d2; c.pin_d3=pins::d3;
  c.pin_d4=pins::d4; c.pin_d5=pins::d5; c.pin_d6=pins::d6; c.pin_d7=pins::d7;
  c.xclk_freq_hz=20000000;
  c.ledc_channel=LEDC_CHANNEL_0; c.ledc_timer=LEDC_TIMER_0;
  c.pixel_format=PIXFORMAT_RGB565; c.frame_size=FRAMESIZE_240X240;
  c.fb_location=CAMERA_FB_IN_PSRAM; c.fb_count=1;
  c.grab_mode=CAMERA_GRAB_WHEN_EMPTY;
  esp_err_t err=esp_camera_init(&c);
  if (err!=ESP_OK) {
    Serial.printf("Camera init failed: 0x%x. Check ribbon and board_pins.h.\n",err);
    return false;
  }
  cameraOn=true;
  sensor_t *s=esp_camera_sensor_get();
  if (s) {
    Serial.printf("Camera sensor PID=0x%x\n",s->id.PID);
    s->set_vflip(s,pins::flipVertical);
    s->set_hmirror(s,pins::mirror);
  }
  delay(200);
  return true;
}
void capture() {
  bool first=!cameraOn;
  if (!startCamera()) return;
  // Discard stale frames and let automatic exposure settle.
  for (int i=0;i<(first?4:1);++i) {
    auto old=esp_camera_fb_get();
    if (old) esp_camera_fb_return(old);
  }
  auto fb=esp_camera_fb_get();
  if (!fb || fb->format!=PIXFORMAT_RGB565 || fb->width!=240 || fb->height!=240 ||
      fb->len<240*240*2) {
    if (fb) esp_camera_fb_return(fb);
    Serial.println("Camera capture failed."); return;
  }
  for (int y=0;y<224;++y) for (int x=0;x<224;++x) {
    int sy=(2*y+1)*240/448, sx=(2*x+1)*240/448;
    const uint8_t *p=fb->buf+2*(sy*240+sx);
    uint16_t v=(uint16_t(p[0])<<8)|p[1];
    uint8_t *dst=rgb+3*(y*224+x);
    dst[0]=((v>>11)*255+15)/31;
    dst[1]=(((v>>5)&63)*255+31)/63;
    dst[2]=((v&31)*255+15)/31;
  }
  esp_camera_fb_return(fb);
  run("CAM",rgb);
}

// Receive the original binary BMP protocol into idle PSRAM, without a TF file.
bool readExact(uint8_t *p,size_t n) {
  uint32_t last=millis();
  while (n) {
    size_t len=Serial.read(p,n>2048?2048:n);
    if (len) { last=millis(); n-=len; p+=len; }
    else if (millis()-last>4000) return false;
    else delay(1);
  }
  return true;
}
void receive(const uint8_t *prefix,unsigned errors) {
  uint8_t *buf=reinterpret_cast<uint8_t *>(arena);
  memcpy(buf,prefix,6);
  uint32_t n=buf[2]|(uint32_t(buf[3])<<8)|(uint32_t(buf[4])<<16)|(uint32_t(buf[5])<<24);
  if (n<54 || n>workBytes() || !readExact(buf+6,48) || !supportedBmpHeader(buf,n) ||
      !readExact(buf+54,n-54) || uartErrors.load()!=errors || !decodeBmp(nullptr,buf,n)) {
    Serial.println("Invalid or incomplete serial BMP.");
    uint32_t last=millis();
    while (millis()-last<500) { if (Serial.read()>=0) last=millis(); else delay(1); }
    return;
  }
  run("UART",rgb);
}
void info() {
  Serial.printf("ESP32-S3 CPU=%u MHz Flash=%u PSRAM=%u id=%d model=%s bytes=%u source=%s arena=%u\n",
    (unsigned)getCpuFrequencyMhz(),(unsigned)ESP.getFlashChipSize(),(unsigned)ESP.getPsramSize(),
    MODEL_ID,modelName(),modelSize(),isEmbedded()?"Flash":"SD " POSE_SD_PATH,workBytes());
}
} // namespace

void setup() {
  Serial.setRxBufferSize(16384);
  Serial.begin(115200);
  Serial.onReceiveError([](hardwareSerial_error_t){ ++uartErrors; });
  delay(1000);
  info();
  if (!psramFound() || ESP.getFlashChipSize()<16*1024*1024) {
    Serial.println("Check N16R8 hardware and QIO Flash / OPI PSRAM settings."); return;
  }
  arena=static_cast<float *>(ps_malloc(workBytes()));
  rgb=static_cast<uint8_t *>(ps_malloc(rgbBytes));
  if (!arena || !rgb) { Serial.println("Not enough PSRAM for this model."); return; }
  if (sampleEnd-sampleStart!=rgbBytes ||
      (isEmbedded() && !checkFlash(flashStart,flashEnd-flashStart,tick))) {
    Serial.println("Firmware data mismatch. Re-select the model, clean, rebuild and upload."); return;
  }
  ready=true;
  Serial.println("Ready: TEST, INFO, CAM, TF path or binary 512x512 BMP.");
}

void loop() {
  if (!ready || !Serial.available()) { delay(2); return; }
  unsigned errors=uartErrors.load();
  uint8_t header[6]={};
  size_t n=0;
  String cmd;
  uint32_t last=millis();
  while (millis()-last<350) {
    int c=Serial.read();
    if (c<0) { delay(1); continue; }
    last=millis();
    if (n<6) header[n++]=uint8_t(c);
    bool bmp=n>=2 && header[0]=='B' && header[1]=='M';
    if (bmp && n==6 && !header[5]) { receive(header,errors); return; }
    if ((c=='\n'||c=='\r') && !(bmp && n<6)) break;
    if (cmd.length()>=255) { Serial.println("Path too long."); return; }
    cmd+=char(c);
  }
  cmd.trim();
  if (cmd.isEmpty()) return;
  if (cmd.equalsIgnoreCase("TEST")) run("TEST",sampleStart);
  else if (cmd.equalsIgnoreCase("INFO")) info();
  else if (cmd.equalsIgnoreCase("CAM")) capture();
  else fromCard(cmd);
}
