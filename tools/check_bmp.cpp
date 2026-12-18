#include "bmp_input.h"
#include <cstdio>
#include <vector>
#include <cstring>

// Compare the serial-RAM and TF-file decoders against the reference RGB.
int main(int argc, char **argv) {
  if (argc!=3) return 1;
  FILE *f=fopen(argv[1],"rb"), *ref=fopen(argv[2],"rb");
  if (!f || !ref || fseek(f,0,SEEK_END)) return 2;
  std::vector<uint8_t> data(ftell(f));
  rewind(f);
  if (fread(data.data(),1,data.size(),f)!=data.size()) return 3;
  rewind(f);
  BmpInput memory,card;
  if (memory.openMemory(data.data(),data.size()-1) ||
      !memory.openMemory(data.data(),data.size()) || !card.open(f)) return 4;
  for (int y=0;y<224;++y) {
    uint8_t a[672],b[672],c[672];
    if (!memory.readRow(y,a) || !card.readRow(y,b) || fread(c,1,672,ref)!=672) return 5;
    if (memcmp(a,b,672) || memcmp(a,c,672)) return 6;
  }
  fclose(f); fclose(ref);
  puts("PASS: UART BMP = TF BMP = RGB reference");
}
