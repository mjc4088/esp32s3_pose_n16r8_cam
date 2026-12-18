#pragma once
#include <cstdio>

namespace tf {
bool mount();
FILE *openRead(const char *path);
// Close all streams before unmounting.
void unmount();
}
