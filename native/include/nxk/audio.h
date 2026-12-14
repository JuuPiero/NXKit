// NXKit - audio output: 48 kHz stereo signed 16-bit through audout, filled by a mixing callback on a
// thread of its own. The app owns everything above the speakers (voices, decoders, mixing).
#pragma once
#include <cstdint>

namespace nxk {
namespace audio {

// Fills `frames` interleaved stereo frames (L, R). Runs on the audio thread.
using MixFn = void (*)(int16_t* out, int frames, void* user);

constexpr int kSampleRate = 48000;

// Starts audout + the audio thread; `bufferFrames` per buffer (4 buffers queued: latency ≈ 4 × buffer).
// false when audout is unavailable (the app then keeps time itself).
bool start(MixFn mix, void* user, int bufferFrames = 1024);
void stop();
bool started();

struct Stats {
    uint64_t framesOut = 0;  // frames handed to audout
    uint32_t buffers = 0;    // buffers played
    uint32_t starved = 0;    // waits that found every buffer played (the thread fell behind)
    float mixMs = 0;         // mixing time of the last second
    int peak = 0;            // loudest sample of the last second (0..32767)
};
const Stats& stats();

}  // namespace audio
}  // namespace nxk
