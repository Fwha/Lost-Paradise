#include "common/keys.h"

#include <cstring>
#include <iterator>

namespace host {

namespace {

// USB HID scancode, settings id, label, evdev code, Windows scan code.
const KeyInfo kKeys[] = {
    {4, "A", "A", 30, 0x001E},
    {5, "B", "B", 48, 0x0030},
    {6, "C", "C", 46, 0x002E},
    {7, "D", "D", 32, 0x0020},
    {8, "E", "E", 18, 0x0012},
    {9, "F", "F", 33, 0x0021},
    {10, "G", "G", 34, 0x0022},
    {11, "H", "H", 35, 0x0023},
    {12, "I", "I", 23, 0x0017},
    {13, "J", "J", 36, 0x0024},
    {14, "K", "K", 37, 0x0025},
    {15, "L", "L", 38, 0x0026},
    {16, "M", "M", 50, 0x0032},
    {17, "N", "N", 49, 0x0031},
    {18, "O", "O", 24, 0x0018},
    {19, "P", "P", 25, 0x0019},
    {20, "Q", "Q", 16, 0x0010},
    {21, "R", "R", 19, 0x0013},
    {22, "S", "S", 31, 0x001F},
    {23, "T", "T", 20, 0x0014},
    {24, "U", "U", 22, 0x0016},
    {25, "V", "V", 47, 0x002F},
    {26, "W", "W", 17, 0x0011},
    {27, "X", "X", 45, 0x002D},
    {28, "Y", "Y", 21, 0x0015},
    {29, "Z", "Z", 44, 0x002C},
    {30, "1", "1", 2, 0x0002},
    {31, "2", "2", 3, 0x0003},
    {32, "3", "3", 4, 0x0004},
    {33, "4", "4", 5, 0x0005},
    {34, "5", "5", 6, 0x0006},
    {35, "6", "6", 7, 0x0007},
    {36, "7", "7", 8, 0x0008},
    {37, "8", "8", 9, 0x0009},
    {38, "9", "9", 10, 0x000A},
    {39, "0", "0", 11, 0x000B},
    {40, "Enter", "Enter", 28, 0x001C},
    {41, "Escape", "Esc", 1, 0x0001},
    {42, "Backspace", "Backspace", 14, 0x000E},
    {43, "Tab", "Tab", 15, 0x000F},
    {44, "Space", "Space", 57, 0x0039},
    {45, "Minus", "-", 12, 0x000C},
    {46, "Equals", "=", 13, 0x000D},
    {47, "LeftBracket", "[", 26, 0x001A},
    {48, "RightBracket", "]", 27, 0x001B},
    {49, "Backslash", "\\", 43, 0x002B},
    {51, "Semicolon", ";", 39, 0x0027},
    {52, "Apostrophe", "'", 40, 0x0028},
    {53, "Grave", "`", 41, 0x0029},
    {54, "Comma", ",", 51, 0x0033},
    {55, "Period", ".", 52, 0x0034},
    {56, "Slash", "/", 53, 0x0035},
    {57, "CapsLock", "Caps Lock", 58, 0x003A},
    {58, "F1", "F1", 59, 0x003B},
    {59, "F2", "F2", 60, 0x003C},
    {60, "F3", "F3", 61, 0x003D},
    {61, "F4", "F4", 62, 0x003E},
    {62, "F5", "F5", 63, 0x003F},
    {63, "F6", "F6", 64, 0x0040},
    {64, "F7", "F7", 65, 0x0041},
    {73, "Insert", "Insert", 110, 0xE052},
    {74, "Home", "Home", 102, 0xE047},
    {75, "PageUp", "Page Up", 104, 0xE049},
    {76, "Delete", "Delete", 111, 0xE053},
    {77, "End", "End", 107, 0xE04F},
    {78, "PageDown", "Page Down", 109, 0xE051},
    {79, "Right", "Right", 106, 0xE04D},
    {80, "Left", "Left", 105, 0xE04B},
    {81, "Down", "Down", 108, 0xE050},
    {82, "Up", "Up", 103, 0xE048},
    {84, "KeypadDivide", "Num /", 98, 0xE035},
    {85, "KeypadMultiply", "Num *", 55, 0x0037},
    {86, "KeypadMinus", "Num -", 74, 0x004A},
    {87, "KeypadPlus", "Num +", 78, 0x004E},
    {88, "KeypadEnter", "Num Enter", 96, 0xE01C},
    {89, "Keypad1", "Num 1", 79, 0x004F},
    {90, "Keypad2", "Num 2", 80, 0x0050},
    {91, "Keypad3", "Num 3", 81, 0x0051},
    {92, "Keypad4", "Num 4", 75, 0x004B},
    {93, "Keypad5", "Num 5", 76, 0x004C},
    {94, "Keypad6", "Num 6", 77, 0x004D},
    {95, "Keypad7", "Num 7", 71, 0x0047},
    {96, "Keypad8", "Num 8", 72, 0x0048},
    {97, "Keypad9", "Num 9", 73, 0x0049},
    {98, "Keypad0", "Num 0", 82, 0x0052},
    {99, "KeypadPeriod", "Num .", 83, 0x0053},
    {100, "NonUSBackslash", "\\ (ISO)", 86, 0x0056},
    {224, "LeftCtrl", "Left Ctrl", 29, 0x001D},
    {225, "LeftShift", "Left Shift", 42, 0x002A},
    {226, "LeftAlt", "Left Alt", 56, 0x0038},
    {228, "RightCtrl", "Right Ctrl", 97, 0xE01D},
    {229, "RightShift", "Right Shift", 54, 0x0036},
    {230, "RightAlt", "Right Alt", 100, 0xE038},
    {kMouseLeft, "MouseLeft", "Left Click", 0, 0},
    {kMouseRight, "MouseRight", "Right Click", 0, 0},
    {kMouseMiddle, "MouseMiddle", "Middle Click", 0, 0},
    {kMouseX1, "MouseBack", "Mouse Back", 0, 0},
    {kMouseX2, "MouseForward", "Mouse Forward", 0, 0},
    {kWheelUp, "WheelUp", "Wheel Up", 0, 0},
    {kWheelDown, "WheelDown", "Wheel Down", 0, 0},
};

} // namespace

const KeyInfo* keyByScancode(int scancode) {
    for (const KeyInfo& k : kKeys)
        if (k.scancode == scancode) return &k;
    return nullptr;
}
const KeyInfo* keyById(const char* id) {
    for (const KeyInfo& k : kKeys)
        if (!std::strcmp(k.id, id)) return &k;
    return nullptr;
}
const KeyInfo* keyByEvdev(int code) {
    for (const KeyInfo& k : kKeys)
        if (k.evdev && k.evdev == code) return &k;
    return nullptr;
}
const KeyInfo* keyByWinScan(int scan, bool extended) {
    const int w = (scan & 0xFF) | (extended ? 0xE000 : 0);
    for (const KeyInfo& k : kKeys)
        if (k.win && k.win == w) return &k;
    return nullptr;
}
const char* keyLabel(int scancode) {
    const KeyInfo* k = keyByScancode(scancode);
    return k ? k->label : "None";
}

void bindKey(KeyBindings& keys, int i, uint16_t key) {
    if (i < 0 || i >= kKeyBindings) return;
    if (key)
        for (uint16_t& k : keys)
            if (k == key) k = keys[size_t(i)];
    keys[size_t(i)] = key;
}

} // namespace host
