// NXKit - platform layer (libnx).
#include <nxk/platform.h>
#include <switch.h>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace nxk {
namespace platform {

static std::vector<std::string> g_recent;
static std::string g_logFile;
static bool g_romfs = false, g_psm = false, g_psmTried = false;

static bool psm() {
    if (!g_psmTried) {
        g_psmTried = true;
        g_psm = R_SUCCEEDED(psmInitialize());
    }
    return g_psm;
}

float batteryLevel() {
    u32 percent = 0;
    return psm() && R_SUCCEEDED(psmGetBatteryChargePercentage(&percent)) ? (float)percent / 100.0f : -1.0f;
}

bool charging() {
    PsmChargerType type = PsmChargerType_Unconnected;
    return psm() && R_SUCCEEDED(psmGetChargerType(&type)) && type != PsmChargerType_Unconnected;
}

void init() {
    if (!g_romfs) g_romfs = R_SUCCEEDED(romfsInit());
}

void shutdown() {
    if (g_psm) psmExit();
    g_psm = g_psmTried = false;
    if (g_romfs) romfsExit();
    g_romfs = false;
}

double nowMs() {
    static const uint64_t freq = armGetSystemTickFreq();
    return (double)armGetSystemTick() * 1000.0 / (double)freq;
}

void log(const char* line) {
    svcOutputDebugString(line, strlen(line));
    if (!g_logFile.empty()) {
        if (FILE* f = fopen(g_logFile.c_str(), "a")) {
            fputs(line, f);
            fputc('\n', f);
            fclose(f);
        }
    }
    g_recent.emplace_back(line);
    if (g_recent.size() > 32) g_recent.erase(g_recent.begin());
}

void logf(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    log(buf);
}

void setLogFile(const char* path) {
    g_logFile = path ? path : "";
    if (!g_logFile.empty())
        if (FILE* f = fopen(g_logFile.c_str(), "w")) fclose(f);
}

bool readFile(const char* path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize(size > 0 ? (size_t)size : 0);
    bool ok = size <= 0 || fread(out.data(), 1, (size_t)size, f) == (size_t)size;
    fclose(f);
    return ok;
}

bool writeFile(const char* path, const void* data, size_t size) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    bool ok = fwrite(data, 1, size, f) == size;
    fclose(f);
    return ok;
}

const std::vector<std::string>& recentLog() { return g_recent; }

}  // namespace platform
}  // namespace nxk
