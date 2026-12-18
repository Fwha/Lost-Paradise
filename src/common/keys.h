// Keyboard controls: the keys the game's controller buttons and sticks are on, as the launcher's
// Settings (Keyboard tab) sets them and the host reads them (window.cpp). Keys are SDL scancodes
// (USB HID usage ids), so a binding stays on the same key whatever the keyboard layout. Kept free
// of SDL so the settings file can name them.
#pragma once

#include <array>
#include <cstdint>

namespace host {

// What a key can be bound to, in the order the Keyboard tab lists them.
enum class KeyAction {
    MoveUp, MoveDown, MoveLeft, MoveRight,         // left stick
    CameraUp, CameraDown, CameraLeft, CameraRight, // right stick
    DpadUp, DpadDown, DpadLeft, DpadRight,
    Cross, Circle, Square, Triangle,
    L1, R1, L2, R2, L3, R3,
    Options, TouchPad,
};
constexpr int kKeyActions = 24;
constexpr const char* kKeyActionNames[kKeyActions] = {
    "Move Up",   "Move Down",   "Move Left",   "Move Right",
    "Camera Up", "Camera Down", "Camera Left", "Camera Right",
    "D-Pad Up",  "D-Pad Down",  "D-Pad Left",  "D-Pad Right",
    "Cross",     "Circle",      "Square",      "Triangle",
    "L1",        "R1",          "L2",          "R2",          "L3", "R3",
    "Options",   "Touch Pad",
};
// The settings file's names for them: key_<id> = <key id>.
constexpr const char* kKeyActionIds[kKeyActions] = {
    "move_up",   "move_down",   "move_left",   "move_right",
    "camera_up", "camera_down", "camera_left", "camera_right",
    "dpad_up",   "dpad_down",   "dpad_left",   "dpad_right",
    "cross",     "circle",      "square",      "triangle",
    "l1",        "r1",          "l2",          "r2",          "l3", "r3",
    "options",   "touch_pad",
};

// Two bindings per action: binding i is action i % kKeyActions, the first set (i < kKeyActions)
// mostly keys, the second mostly the mouse. A "key" is an SDL scancode, or one of the mouse codes
// below; 0 is none.
constexpr int kKeySlots = 2;
constexpr int kKeyBindings = kKeyActions * kKeySlots;
using KeyBindings = std::array<uint16_t, kKeyBindings>;

// The mouse's buttons and wheel, past the last SDL scancode (511): kMouseButton + SDL's button
// number (1 left, 2 middle, 3 right, 4 and 5 the side buttons), and a notch of the wheel.
constexpr uint16_t kMouseButton = 600, kMouseLeft = 601, kMouseMiddle = 602, kMouseRight = 603, kMouseX1 = 604,
                   kMouseX2 = 605, kWheelUp = 610, kWheelDown = 611;
constexpr bool isMouseCode(int code) { return code > kMouseButton && code <= kWheelDown; }

// The keys as they always were: WASD moves, IJKL turns the camera, arrows are the d-pad, Enter
// Cross, Backspace Circle, Z Square, X Triangle, Q/E L1/R1, 1/3 L2/R2, Esc Options, Tab Touch Pad.
// And the mouse: left button Square (light attack), right Triangle (heavy attack), middle R3,
// the wheel the d-pad's up and down (the game's lists). Moving it turns the camera (Mouse
// Camera, not a binding).
constexpr KeyBindings kDefaultKeys = {
    26, 22, 4, 7,    // W S A D
    12, 14, 13, 15,  // I K J L
    82, 81, 80, 79,  // Up Down Left Right
    40, 42, 29, 27,  // Enter Backspace Z X
    20, 8, 30, 32,   // Q E 1 3
    0, 0,            // L3 R3: none
    41, 43,          // Esc Tab
    // The second set.
    0, 0, 0, 0,
    0, 0, 0, 0,
    kWheelUp, kWheelDown, 0, 0,
    0, 0, kMouseLeft, kMouseRight,
    0, 0, 0, 0,
    0, kMouseMiddle,
    0, 0,
};

// A key that can be bound, with its codes on each desktop (for the Settings window to read a
// pressed key): Linux evdev (X11/Wayland hardware keycode - 8) and the Windows scan code, with
// 0xE000 for an extended (E0-prefixed) key.
struct KeyInfo {
    uint16_t scancode;
    const char* id;    // in the settings file, no spaces
    const char* label; // shown
    uint16_t evdev, win; // 0 for the mouse
};
// nullptr for a key that cannot be bound (F8 to F12 are the host's own, and 0 is none).
const KeyInfo* keyByScancode(int scancode);
const KeyInfo* keyById(const char* id);
const KeyInfo* keyByEvdev(int code);
const KeyInfo* keyByWinScan(int scan, bool extended);
// The key's label, or "None".
const char* keyLabel(int scancode);
// Sets binding i (0 .. kKeyBindings - 1) to key, taking it from any other binding, which gets
// i's old key instead.
void bindKey(KeyBindings& keys, int i, uint16_t key);

} // namespace host
