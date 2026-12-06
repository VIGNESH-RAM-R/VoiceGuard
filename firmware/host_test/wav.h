// Minimal reader for 16-bit mono 4 kHz WAV files
#pragma once
#include <stdio.h>
#include <string.h>
#include <vector>
#include "../voiceguard/dsp.h"

static uint32_t le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t le16(const uint8_t *p) { return p[0] | p[1] << 8; }

// Minimal WAV reader: walks the chunks and returns samples scaled to -1..1
static bool readWav(const char *path, std::vector<float> &out) {
  FILE *f = fopen(path, "rb");
  if (!f) return false;
  std::vector<uint8_t> data;
  uint8_t buf[4096];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), f)) > 0) data.insert(data.end(), buf, buf + n);
  fclose(f);
  if (data.size() < 12 || memcmp(&data[0], "RIFF", 4) || memcmp(&data[8], "WAVE", 4)) return false;

  bool formatOk = false;
  for (size_t pos = 12; pos + 8 <= data.size();) {
    uint32_t size = le32(&data[pos + 4]);
    const uint8_t *body = data.data() + pos + 8;
    if (pos + 8 + size > data.size()) return false;
    if (!memcmp(&data[pos], "fmt ", 4) && size >= 16) {
      formatOk = le16(body) == 1 && le16(body + 2) == 1 && le32(body + 4) == (uint32_t)vg::FS
                 && le16(body + 14) == 16;
    } else if (!memcmp(&data[pos], "data", 4)) {
      for (uint32_t i = 0; i + 1 < size; i += 2)
        out.push_back((int16_t)le16(body + i) / 32768.0f);
      return formatOk;
    }
    pos += 8 + size + (size & 1);
  }
  return false;
}
