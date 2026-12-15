// NXKit - software keyboard (libnx swkbd).
#include <nxk/keyboard.h>
#include <nxk/platform.h>
#include <switch.h>
#include <vector>

namespace nxk {
namespace keyboard {

bool show(const Params& p, std::string& out) {
    SwkbdConfig kb;
    Result rc = swkbdCreate(&kb, 0);
    if (R_FAILED(rc)) {
        platform::logf("nxk keyboard: swkbdCreate failed (0x%x)", rc);
        return false;
    }
    const int limit = p.maxLength > 0 && p.maxLength < 500 ? p.maxLength : 500;
    if (p.password) swkbdConfigMakePresetPassword(&kb);
    else swkbdConfigMakePresetDefault(&kb);
    if (p.numeric) {
        swkbdConfigSetType(&kb, SwkbdType_NumPad);
        swkbdConfigSetLeftOptionalSymbolKey(&kb, p.leftKey);
        swkbdConfigSetRightOptionalSymbolKey(&kb, p.rightKey);
    } else if (!p.password) {
        swkbdConfigSetType(&kb, SwkbdType_All);
    }
    swkbdConfigSetReturnButtonFlag(&kb, p.multiline ? 1 : 0);
    swkbdConfigSetStringLenMax(&kb, (u32)limit);
    if (!p.initial.empty()) swkbdConfigSetInitialText(&kb, p.initial.c_str());
    if (!p.hint.empty()) swkbdConfigSetGuideText(&kb, p.hint.c_str());
    if (!p.header.empty()) swkbdConfigSetHeaderText(&kb, p.header.c_str());
    std::vector<char> buf((size_t)limit * 3 + 1, 0);  // a UTF-16 unit is at most 3 bytes of UTF-8
    rc = swkbdShow(&kb, buf.data(), buf.size());
    swkbdClose(&kb);
    if (R_FAILED(rc)) return false;
    out = buf.data();
    return true;
}

}  // namespace keyboard
}  // namespace nxk
