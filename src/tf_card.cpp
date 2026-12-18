#include "tf_card.h"
#include "board_pins.h"
#include <Arduino.h>
#include <SdFat.h>
#include <driver/sdmmc_host.h>
#include <sdmmc_cmd.h>
#include <climits>
#include <new>

namespace tf {
namespace {
// Keep the board's native SDMMC wiring. SdFat only handles the filesystem.
class ReadOnlyCard final : public FsBlockDeviceInterface {
 public:
  sdmmc_card_t card{};
  Sector_t sectorCount() override { return card.csd.capacity; }
  bool isBusy() override { return false; }
  bool syncDevice() override { return true; }
  bool readSector(Sector_t sector,uint8_t *dst) override {
    return readSectors(sector,dst,1);
  }
  bool readSectors(Sector_t sector,uint8_t *dst,size_t count) override {
    return sector<sectorCount() && count<=sectorCount()-sector &&
           sdmmc_read_sectors(&card,dst,sector,count)==ESP_OK;
  }
  bool writeSector(Sector_t,const uint8_t *) override { return false; }
  bool writeSectors(Sector_t,const uint8_t *,size_t) override { return false; }
};

ReadOnlyCard device;
FsVolume volume;

bool tryMount(int khz) {
  sdmmc_host_t host=SDMMC_HOST_DEFAULT();
  host.flags=SDMMC_HOST_FLAG_1BIT;
  host.max_freq_khz=khz;
  sdmmc_slot_config_t slot=SDMMC_SLOT_CONFIG_DEFAULT();
  slot.width=1;
  slot.clk=static_cast<gpio_num_t>(pins::sdClk);
  slot.cmd=static_cast<gpio_num_t>(pins::sdCmd);
  slot.d0=static_cast<gpio_num_t>(pins::sdD0);
  slot.d1=slot.d2=slot.d3=GPIO_NUM_NC;

  if (sdmmc_host_init()!=ESP_OK) return false;
  if (sdmmc_host_init_slot(host.slot,&slot)==ESP_OK &&
      sdmmc_card_init(&host,&device.card)==ESP_OK &&
      device.card.csd.sector_size==512) {
    // Try the first MBR partition, then a filesystem starting at sector zero.
    if (volume.begin(&device) || volume.begin(&device,true,0)) return true;
  }
  volume.end();
  sdmmc_host_deinit();
  return false;
}

// Keep the same stdio interface as the desktop BMP decoder and model reader.
int readFile(void *cookie,char *dst,int count) {
  return static_cast<FsBaseFile *>(cookie)->read(dst,count);
}
fpos_t seekFile(void *cookie,fpos_t offset,int origin) {
  auto *file=static_cast<FsBaseFile *>(cookie);
  int64_t pos=offset;
  if (origin==SEEK_CUR) pos+=file->curPosition();
  else if (origin==SEEK_END) pos+=file->fileSize();
  else if (origin!=SEEK_SET) return -1;
  if (pos<0 || uint64_t(pos)>file->fileSize() || !file->seekSet(pos)) return -1;
  return static_cast<fpos_t>(pos);
}
int closeFile(void *cookie) {
  auto *file=static_cast<FsBaseFile *>(cookie);
  bool ok=file->close();
  delete file;
  return ok ? 0 : EOF;
}
}

bool mount() {
  if (volume.fatType()) return true;
  for (int khz : {20000,4000}) {
    if (!tryMount(khz)) continue;
    const char *type=volume.fatType()==FAT_TYPE_EXFAT ? "exFAT" :
                     volume.fatType()==FAT_TYPE_FAT32 ? "FAT32" : "FAT16";
    Serial.printf("TF ready: %s, SD_MMC 1-bit, %d kHz\n",type,khz);
    return true;
  }
  Serial.println("Cannot mount TF. Check FAT32/exFAT and board_pins.h.");
  return false;
}

void unmount() {
  if (!volume.fatType()) return;
  volume.end();
  sdmmc_host_deinit();
}

FILE *openRead(const char *path) {
  if (!volume.fatType()) return nullptr;
  auto *file=new (std::nothrow) FsBaseFile;
  if (!file) return nullptr;
  if (!file->open(&volume,path,O_RDONLY)) { delete file; return nullptr; }
  // ESP32 stdio uses signed 32-bit offsets. All supported inputs fit.
  FILE *stream=nullptr;
  if (file->isFile() && file->fileSize()<=LONG_MAX)
    stream=funopen(file,readFile,nullptr,seekFile,closeFile);
  if (!stream) closeFile(file);
  return stream;
}
}
