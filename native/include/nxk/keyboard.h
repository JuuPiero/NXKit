// NXKit - the system software keyboard (libnx swkbd applet). Modal: the app is suspended while it is open.
#pragma once
#include <string>

namespace nxk {
namespace keyboard {

struct Params {
    std::string initial;         // UTF-8 text already in the field (the cursor starts at its end)
    std::string hint;            // gray text of an empty field
    std::string header;          // title above the field
    int maxLength = 0;           // UTF-16 units; 0 = the applet's default (500)
    bool numeric = false;        // number pad
    const char* leftKey = "";    // number pad: the key left / right of 0 ("-", "."), empty = none
    const char* rightKey = "";
    bool password = false;       // typed characters are hidden
    bool multiline = false;      // the return key adds a line
};

// true = confirmed (out = the text), false = cancelled or not available (out untouched).
// Call it between frames, not between gfx::beginFrame and endFrame.
bool show(const Params& p, std::string& out);

}  // namespace keyboard
}  // namespace nxk
