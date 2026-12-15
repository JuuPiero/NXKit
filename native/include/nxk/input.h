// NXKit - controller and touch input (libnx pad / touch screen), with scripted replay for tests.
#pragma once
#include <cstdint>

namespace nxk {
namespace input {

// Button bits (libnx HidNpadButton order for the face / shoulder / stick buttons).
enum Button : uint32_t {
    A = 1u << 0, B = 1u << 1, X = 1u << 2, Y = 1u << 3,
    StickL = 1u << 4, StickR = 1u << 5, L = 1u << 6, R = 1u << 7,
    ZL = 1u << 8, ZR = 1u << 9, Plus = 1u << 10, Minus = 1u << 11,
    Left = 1u << 12, Up = 1u << 13, Right = 1u << 14, Down = 1u << 15,
};

struct Touch {
    int id;
    float x, y;  // screen pixels (1280 x 720), origin top-left
};

void init();
// reads the hardware (or the replay) for this frame
void update();

uint32_t held();
uint32_t pressed();   // went down this frame
uint32_t released();  // went up this frame
// sticks: -1..1, y up
void stick(int index, float* x, float* y);
int touchCount();
Touch touch(int i);

// rumble of the player's controllers (HD rumble: low = the strong ~160 Hz band, high = the light ~320 Hz one), 0..1.
// Keeps going until changed; controllers connected later get it too. 0, 0 stops.
void vibrate(float low, float high);

// motion of the player's controller (the console itself in handheld mode): acceleration in g and rotation rate in rad/s,
// the averages of the samples since the last update; axes x right, y up the screen / away when it lies flat, z out of the
// screen (flat, at rest: acceleration 0, 0, -1). False while off or without a sensor. Dual Joy-Con: the right one.
void enableMotion(bool on);
bool motion(float acceleration[3], float rate[3]);

// tests: from frame `from` to `to` (inclusive) the given buttons are held / a touch at x, y;
// replaces the hardware while any range is set
void addReplay(int from, int to, uint32_t buttons, float touchX = -1, float touchY = -1);
uint32_t frame();

}  // namespace input
}  // namespace nxk
