// NXKit - input (libnx pad + touch screen) and scripted replay.
#include <nxk/input.h>
#include <switch.h>
#include <vector>

namespace nxk {
namespace input {
namespace {

struct Range {
    int from, to;
    uint32_t buttons;
    float tx, ty;
};

PadState g_pad;
bool g_init = false;
uint32_t g_held = 0, g_prev = 0;
float g_sticks[2][2] = {};
Touch g_touches[10];
int g_touchCount = 0;
std::vector<Range> g_replay;
uint32_t g_frame = 0;

// the player's vibration motors by controller style (a pair per style, single Joy-Cons one)
struct Rumble {
    HidNpadIdType id;
    HidNpadStyleTag style;
    int count;
    HidVibrationDeviceHandle handles[2];
    bool ok;
};
Rumble g_rumble[] = {
    {HidNpadIdType_Handheld, HidNpadStyleTag_NpadHandheld, 2, {}, false},
    {HidNpadIdType_No1, HidNpadStyleTag_NpadFullKey, 2, {}, false},
    {HidNpadIdType_No1, HidNpadStyleTag_NpadJoyDual, 2, {}, false},
    {HidNpadIdType_No1, HidNpadStyleTag_NpadJoyLeft, 1, {}, false},
    {HidNpadIdType_No1, HidNpadStyleTag_NpadJoyRight, 1, {}, false},
};
bool g_rumbleInit = false;
float g_low = 0, g_high = 0;
uint32_t g_rumbleStyles = 0;  // the styles connected when the values were last sent

// six-axis sensors by controller style (like the motors)
struct SixAxis {
    HidNpadIdType id;
    HidNpadStyleTag style;
    int count, use;  // handles of the style, the one read
    HidSixAxisSensorHandle handles[2];
    bool ok;
    u64 last;        // sampling number read last
};
SixAxis g_sixAxis[] = {
    {HidNpadIdType_Handheld, HidNpadStyleTag_NpadHandheld, 1, 0, {}, false, 0},
    {HidNpadIdType_No1, HidNpadStyleTag_NpadFullKey, 1, 0, {}, false, 0},
    {HidNpadIdType_No1, HidNpadStyleTag_NpadJoyDual, 2, 1, {}, false, 0},
    {HidNpadIdType_No1, HidNpadStyleTag_NpadJoyLeft, 1, 0, {}, false, 0},
    {HidNpadIdType_No1, HidNpadStyleTag_NpadJoyRight, 1, 0, {}, false, 0},
};
bool g_motionOn = false, g_motionInit = false, g_motionOk = false;
float g_acc[3] = {}, g_rate[3] = {};

void readMotion() {
    g_motionOk = false;
    for (SixAxis& s : g_sixAxis) {
        if (!s.ok || !(hidGetNpadStyleSet(s.id) & s.style)) continue;
        HidSixAxisSensorState st[16] = {};
        const size_t n = hidGetSixAxisSensorStates(s.handles[s.use], st, 16);  // newest first
        if (!n) continue;
        float a[3] = {}, w[3] = {};
        int used = 0;
        for (size_t i = 0; i < n; i++) {
            if (i && st[i].sampling_number <= s.last) break;  // (no new sample: the newest one again)
            a[0] += st[i].acceleration.x; a[1] += st[i].acceleration.y; a[2] += st[i].acceleration.z;
            w[0] += st[i].angular_velocity.x; w[1] += st[i].angular_velocity.y; w[2] += st[i].angular_velocity.z;
            used++;
        }
        s.last = st[0].sampling_number;
        for (int k = 0; k < 3; k++) {
            g_acc[k] = a[k] / (float)used;
            g_rate[k] = w[k] / (float)used * 6.2831853f;  // turns per second
        }
        g_motionOk = true;
        return;
    }
}

uint32_t connectedStyles() {
    return hidGetNpadStyleSet(HidNpadIdType_No1) | hidGetNpadStyleSet(HidNpadIdType_Handheld);
}

void sendRumble() {
    if (!g_rumbleInit) {
        g_rumbleInit = true;
        for (Rumble& r : g_rumble) r.ok = R_SUCCEEDED(hidInitializeVibrationDevices(r.handles, r.count, r.id, r.style));
    }
    g_rumbleStyles = connectedStyles();
    HidVibrationValue v[2];
    v[0] = v[1] = {g_low, 160.0f, g_high, 320.0f};
    for (Rumble& r : g_rumble)
        if (r.ok && (hidGetNpadStyleSet(r.id) & r.style)) hidSendVibrationValues(r.handles, v, r.count);
}

}  // namespace

void init() {
    if (g_init) return;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&g_pad);
    hidInitializeTouchScreen();
    g_init = true;
}

void update() {
    g_frame++;
    g_prev = g_held;
    if (g_motionOn) readMotion();
    if ((g_low > 0 || g_high > 0) && connectedStyles() != g_rumbleStyles) sendRumble();  // a controller came or left
    if (!g_replay.empty()) {
        g_held = 0;
        g_touchCount = 0;
        for (const Range& r : g_replay) {
            if ((int)g_frame < r.from || (int)g_frame > r.to) continue;
            g_held |= r.buttons;
            if (r.tx >= 0 && g_touchCount < 10) g_touches[g_touchCount++] = {0, r.tx, r.ty};
        }
        g_sticks[0][0] = (g_held & Right ? 1.f : 0.f) - (g_held & Left ? 1.f : 0.f);
        g_sticks[0][1] = (g_held & Up ? 1.f : 0.f) - (g_held & Down ? 1.f : 0.f);
        g_sticks[1][0] = g_sticks[1][1] = 0;
        return;
    }
    padUpdate(&g_pad);
    g_held = (uint32_t)(padGetButtons(&g_pad) & 0xFFFFu);
    for (int i = 0; i < 2; i++) {
        HidAnalogStickState s = padGetStickPos(&g_pad, (unsigned)i);
        g_sticks[i][0] = (float)s.x / (float)JOYSTICK_MAX;
        g_sticks[i][1] = (float)s.y / (float)JOYSTICK_MAX;
    }
    HidTouchScreenState ts = {};
    g_touchCount = 0;
    if (hidGetTouchScreenStates(&ts, 1)) {
        for (int i = 0; i < ts.count && i < 10; i++)
            g_touches[g_touchCount++] = {(int)ts.touches[i].finger_id, (float)ts.touches[i].x, (float)ts.touches[i].y};
    }
}

uint32_t held() { return g_held; }
uint32_t pressed() { return g_held & ~g_prev; }
uint32_t released() { return g_prev & ~g_held; }

void stick(int index, float* x, float* y) {
    int i = index ? 1 : 0;
    *x = g_sticks[i][0];
    *y = g_sticks[i][1];
}

void vibrate(float low, float high) {
    low = low > 0 ? (low < 1 ? low : 1) : 0;
    high = high > 0 ? (high < 1 ? high : 1) : 0;
    if (low == g_low && high == g_high) return;
    g_low = low;
    g_high = high;
    sendRumble();
}

void enableMotion(bool on) {
    if (on == g_motionOn) return;
    g_motionOn = on;
    if (!g_motionInit) {
        g_motionInit = true;
        for (SixAxis& s : g_sixAxis) s.ok = R_SUCCEEDED(hidGetSixAxisSensorHandles(s.handles, s.count, s.id, s.style));
    }
    for (SixAxis& s : g_sixAxis) {
        if (!s.ok) continue;
        if (on) hidStartSixAxisSensor(s.handles[s.use]);
        else hidStopSixAxisSensor(s.handles[s.use]);
    }
    if (on) readMotion();
    else g_motionOk = false;
}

bool motion(float a[3], float w[3]) {
    for (int k = 0; k < 3; k++) {
        a[k] = g_acc[k];
        w[k] = g_rate[k];
    }
    return g_motionOk;
}

int touchCount() { return g_touchCount; }
Touch touch(int i) { return i >= 0 && i < g_touchCount ? g_touches[i] : Touch{-1, 0, 0}; }

void addReplay(int from, int to, uint32_t buttons, float touchX, float touchY) {
    g_replay.push_back({from, to, buttons, touchX, touchY});
}

uint32_t frame() { return g_frame; }

}  // namespace input
}  // namespace nxk
