// NXKit - platform layer of a Nintendo Switch homebrew app (libnx). Time, debug output, romfs files.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace nxk {
namespace platform {

// Starts the services the rest of NXKit needs (romfs, sdmc). Called by app::init.
void init();
void shutdown();

double nowMs();                                              // monotonic milliseconds
void log(const char* line);                                  // debug output (svcOutputDebugString + optional file)
void logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
// also appends every log line to this file (e.g. "sdmc:/app.log"); empty = off
void setLogFile(const char* path);
bool readFile(const char* path, std::vector<uint8_t>& out);  // "romfs:/..." or "sdmc:/..."
bool writeFile(const char* path, const void* data, size_t size);
// battery charge 0..1 (-1 = unknown) and whether a charger is connected (psm)
float batteryLevel();
bool charging();
// recent log lines (an on-screen overlay may show them)
const std::vector<std::string>& recentLog();

}  // namespace platform
}  // namespace nxk
