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

int touchCount() { return g_touchCount; }
Touch touch(int i) { return i >= 0 && i < g_touchCount ? g_touches[i] : Touch{-1, 0, 0}; }

void addReplay(int from, int to, uint32_t buttons, float touchX, float touchY) {
    g_replay.push_back({from, to, buttons, touchX, touchY});
}

uint32_t frame() { return g_frame; }

}  // namespace input
}  // namespace nxk
