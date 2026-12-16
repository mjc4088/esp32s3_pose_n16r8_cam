#pragma once
#include <cstdint>
#include <cstdio>

struct Prediction {
  int yaw = -1, pitch = -1;
  unsigned mathMs = 0, dualTiles = 0;
  int failedLayer = -1;
};

const char *modelName();
bool isEmbedded();
unsigned modelSize();
unsigned workBytes();
bool checkFlash(const uint8_t *data, unsigned bytes, void (*tick)());

// One preallocated PSRAM arena. No tensor or temporary file touches the TF card.
// Either flash or card must supply the matching little-endian float32 weights.
bool infer(const uint8_t *rgb, const uint8_t *flash, FILE *card, float *arena,
           Prediction &result, void (*progress)(int, int), void (*tick)(),
           float *logits = nullptr);
