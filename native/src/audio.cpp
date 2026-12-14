// NXKit - audio output (audout): 4 buffers of 48 kHz stereo s16 kept queued by a thread that calls the app's
// mixing callback for every buffer audout hands back.
#include <nxk/audio.h>
#include <nxk/platform.h>
#include <switch.h>
#include <cstdlib>
#include <cstring>

namespace nxk {
namespace audio {
namespace {

constexpr int kBuffers = 4;

struct Output {
    // (fields largest first: no padding)
    AudioOutBuffer bufs[kBuffers];
    Thread thread;
    Stats stats;
    uint64_t mixTicks = 0, windowStart = 0;
    MixFn mix = nullptr;
    void* user = nullptr;
    int16_t* memory = nullptr;
    size_t bufferBytes = 0;
    int frames = 0;
    int windowPeak = 0;
    volatile bool running = false;
    bool started = false, threadMade = false;
};
Output g_out;

void fill(AudioOutBuffer& b) {
    uint64_t t0 = armGetSystemTick();
    g_out.mix((int16_t*)b.buffer, g_out.frames, g_out.user);
    g_out.mixTicks += armGetSystemTick() - t0;
    const int16_t* s = (const int16_t*)b.buffer;
    int peak = g_out.windowPeak;
    for (int k = 0, n = g_out.frames * 2; k < n; k++) {
        int a = s[k] < 0 ? -s[k] : s[k];
        if (a > peak) peak = a;
    }
    g_out.windowPeak = peak;
    b.data_size = (u64)g_out.frames * 4;
    b.data_offset = 0;
    b.next = nullptr;
}

void audioThread(void*) {
    static const uint64_t freq = armGetSystemTickFreq();
    g_out.windowStart = armGetSystemTick();
    while (g_out.running) {
        AudioOutBuffer* released = nullptr;
        u32 count = 0;
        if (R_FAILED(audoutWaitPlayFinish(&released, &count, 100000000ULL)) || !released || !count) continue;
        // one buffer per call: refill it, then take any other buffer already played
        int got = 0;
        while (released && count) {
            fill(*released);
            audoutAppendAudioOutBuffer(released);
            got++;
            g_out.stats.buffers++;
            g_out.stats.framesOut += (uint64_t)g_out.frames;
            released = nullptr;
            count = 0;
            if (R_FAILED(audoutGetReleasedAudioOutBuffer(&released, &count))) break;
        }
        // every queued buffer had played out: the speakers ran dry while we mixed
        if (got >= kBuffers) g_out.stats.starved++;
        uint64_t now = armGetSystemTick();
        if (now - g_out.windowStart >= freq) {
            g_out.stats.mixMs = (float)((double)g_out.mixTicks * 1000.0 / (double)freq);
            g_out.stats.peak = g_out.windowPeak;
            g_out.windowPeak = 0;
            g_out.mixTicks = 0;
            g_out.windowStart = now;
        }
    }
}

}  // namespace

bool start(MixFn mix, void* user, int bufferFrames) {
    if (g_out.started) return true;
    if (!mix || bufferFrames <= 0) return false;
    if (R_FAILED(audoutInitialize())) {
        platform::log("nxk audio: audoutInitialize failed");
        return false;
    }
    if (R_FAILED(audoutStartAudioOut())) {
        platform::log("nxk audio: audoutStartAudioOut failed");
        audoutExit();
        return false;
    }
    g_out.mix = mix;
    g_out.user = user;
    g_out.frames = bufferFrames;
    // audout wants 0x1000-aligned buffers of a multiple of 0x1000 bytes
    g_out.bufferBytes = ((size_t)bufferFrames * 4 + 0xfff) & ~(size_t)0xfff;
    g_out.memory = (int16_t*)aligned_alloc(0x1000, g_out.bufferBytes * kBuffers);
    if (!g_out.memory) {
        audoutStopAudioOut();
        audoutExit();
        return false;
    }
    memset(g_out.memory, 0, g_out.bufferBytes * kBuffers);
    for (int b = 0; b < kBuffers; b++) {
        AudioOutBuffer& ab = g_out.bufs[b];
        memset(&ab, 0, sizeof ab);
        ab.buffer = (uint8_t*)g_out.memory + g_out.bufferBytes * b;
        ab.buffer_size = g_out.bufferBytes;
        fill(ab);
        audoutAppendAudioOutBuffer(&ab);
    }
    g_out.running = true;
    // above the main thread (0x2C): mixing is short and must not wait behind a frame
    if (R_FAILED(threadCreate(&g_out.thread, audioThread, nullptr, nullptr, 64 * 1024, 0x2B, -2)) || R_FAILED(threadStart(&g_out.thread))) {
        platform::log("nxk audio: cannot start the audio thread");
        g_out.running = false;
        audoutStopAudioOut();
        audoutExit();
        free(g_out.memory);
        g_out.memory = nullptr;
        return false;
    }
    g_out.threadMade = true;
    g_out.started = true;
    platform::logf("nxk audio: audout %u Hz, %d ch, %d x %d frames", audoutGetSampleRate(), (int)audoutGetChannelCount(), kBuffers, bufferFrames);
    return true;
}

void stop() {
    if (!g_out.started) return;
    g_out.running = false;
    if (g_out.threadMade) {
        threadWaitForExit(&g_out.thread);
        threadClose(&g_out.thread);
        g_out.threadMade = false;
    }
    audoutStopAudioOut();
    audoutExit();
    free(g_out.memory);
    g_out.memory = nullptr;
    g_out.started = false;
}

bool started() { return g_out.started; }
const Stats& stats() { return g_out.stats; }

}  // namespace audio
}  // namespace nxk
