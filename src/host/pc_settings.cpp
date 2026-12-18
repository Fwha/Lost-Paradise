#include "host/pc_settings.h"

#include "host/display_menu.h"
#include "host/display_settings.h"
#include "host/gpu/dlss.h"
#include "host/gpu/fsr.h"
#include "host/gpu/renderer.h"

#include <algorithm>

namespace host {

namespace {

// The F11 menu's settings: row r of display_menu.h's choices.
template <int R> std::vector<std::string> displayChoices() {
    std::vector<std::string> out;
    for (int i = 0, n = displayOptionCount(R); i < n; ++i) out.push_back(displayOptionName(R, i));
    return out;
}
template <int R> int displayValue() { return displayOptionValue(R); }
template <int R> void displayChoose(int i) { setDisplayOption(R, i); }
template <int R> constexpr PcSetting display(const char* label, const char* description) {
    return {label, description, &displayChoices<R>, &displayValue<R>, &displayChoose<R>};
}

// Off and the upscalers this GPU runs: DLSS needs an RTX card and NVIDIA's driver (and a build
// with the DLSS SDK), FSR runs on any GPU (a build with FSR-Vulkan).
std::vector<Upscaler> upscalers() {
    std::vector<Upscaler> out{Upscaler::Off};
    if (render::dlss::available()) out.push_back(Upscaler::Dlss);
    if (render::fsr::available()) out.push_back(Upscaler::Fsr);
    return out;
}
std::vector<std::string> upscalerChoices() {
    std::vector<std::string> out;
    for (Upscaler u : upscalers()) out.push_back(kUpscalerNames[int(u)]);
    return out;
}
int upscalerValue() {
    const std::vector<Upscaler> u = upscalers();
    const auto it = std::find(u.begin(), u.end(), displaySettings().upscaler);
    return it == u.end() ? 0 : int(it - u.begin());
}
void upscalerChoose(int i) {
    const std::vector<Upscaler> u = upscalers();
    if (i < 0 || i >= int(u.size())) return;
    displaySettings().upscaler = u[i];
    saveDisplaySettings();
}

// The levels the GPU does (render::maxAnisotropy): Off and up to its most.
std::vector<std::string> anisoChoices() {
    std::vector<std::string> out;
    for (int i = 0; i < kAnisoCount; ++i)
        if (i == 0 || kAnisoChoices[i] <= render::maxAnisotropy()) out.push_back(kAnisoNames[i]);
    return out;
}
int anisoValue() {
    int v = 0;
    for (int i = 0; i < kAnisoCount; ++i)
        if (kAnisoChoices[i] == displaySettings().anisotropy) v = i;
    return std::min(v, int(anisoChoices().size()) - 1);
}
void anisoChoose(int i) {
    if (i < 0 || i >= int(anisoChoices().size())) return;
    displaySettings().anisotropy = kAnisoChoices[i];
    saveDisplaySettings();
}

std::vector<std::string> onOff() { return {"Off", "On"}; }
int vsyncValue() { return displaySettings().vsync ? 1 : 0; }
void vsyncChoose(int i) {
    displaySettings().vsync = i != 0; // the window thread applies it (window.cpp)
    saveDisplaySettings();
}
int nativeValue() { return displaySettings().nativeRenderer ? 1 : 0; }
void nativeChoose(int i) {
    displaySettings().nativeRenderer = i != 0; // the renderer reads it at each frame's end
    saveDisplaySettings();
}
int uncapCutscenesValue() { return displaySettings().uncapCutscenes ? 1 : 0; }
void uncapCutscenesChoose(int i) {
    displaySettings().uncapCutscenes = i != 0;
    refreshFrameClock(); // at a 60 cap the clock now needs the host's step
    saveDisplaySettings();
}

std::vector<std::string> volumeChoices() {
    std::vector<std::string> out;
    for (int v : kVolumeChoices) out.push_back(std::to_string(v) + "%");
    return out;
}
int volumeValue() {
    for (int i = 0; i < kVolumeCount; ++i)
        if (kVolumeChoices[i] == displaySettings().volume) return i;
    return 10; // 100%
}
void volumeChoose(int i) {
    if (i < 0 || i >= kVolumeCount) return;
    displaySettings().volume = kVolumeChoices[i]; // the audio ports read it at each output
    saveDisplaySettings();
}

int mouseCameraValue() { return displaySettings().mouseCamera ? 1 : 0; }
void mouseCameraChoose(int i) {
    displaySettings().mouseCamera = i != 0; // the window thread holds or frees the cursor
    saveDisplaySettings();
}
std::vector<std::string> sensitivityChoices() {
    std::vector<std::string> out;
    for (int i = 1; i <= kMouseSensitivityMax; ++i) out.push_back(std::to_string(i));
    return out;
}
int sensitivityValue() { return std::clamp(displaySettings().mouseSensitivity, 1, kMouseSensitivityMax) - 1; }
void sensitivityChoose(int i) {
    displaySettings().mouseSensitivity = std::clamp(i + 1, 1, kMouseSensitivityMax);
    saveDisplaySettings();
}

} // namespace

// Descriptions stay on one line under the menu (about 90 characters): the game does not wrap them.
// Only what takes effect while the game runs: Resolution, Aspect Ratio, Upscale Quality, Skip
// Intro Logos and Button Icons, which wait for the next start, are in the launcher's Settings.
const std::vector<PcSetting>& pcSettings() {
    static const std::vector<PcSetting> settings = {
        display<0>("Window Mode", "Play in a window, a borderless window or fullscreen."),
        display<2>("Frame Rate Cap",
                   "Set the most frames shown per second. Uncapped follows the monitor's refresh rate."),
        {"Uncap Cutscenes", "Real-time cutscenes follow the cap instead of 30 fps. Videos stay at 30. Experimental.",
         &onOff, &uncapCutscenesValue, &uncapCutscenesChoose},
        {"VSync", "Show each frame at the monitor's refresh, without tearing. Off can lower input lag.", &onOff,
         &vsyncValue, &vsyncChoose},
        display<3>("FPS Counter", "Show the frame rate in the top right corner of the screen."),
        {"Upscaler",
         "Swap the game's anti-aliasing for NVIDIA DLSS (RTX cards) or AMD FSR 3.1 (any GPU).",
         &upscalerChoices, &upscalerValue, &upscalerChoose},
        {"Anisotropic Filtering", "Keep textures sharp at glancing angles, like the ground ahead. Off: as the game sets them.",
         &anisoChoices, &anisoValue, &anisoChoose},
        {"Master Volume", "How loud the game plays. Above 100% boosts it, with a limiter against distortion.",
         &volumeChoices, &volumeValue, &volumeChoose},
        {"Mouse Camera", "Turn the camera with the mouse. F11 frees the cursor.", &onOff, &mouseCameraValue,
         &mouseCameraChoose},
        {"Mouse Sensitivity", "How far the camera turns as you move the mouse.", &sensitivityChoices, &sensitivityValue,
         &sensitivityChoose},
        {"Native Renderer", "Draw the passes rebuilt for PC with their own shaders. Off: all as the game's own.", &onOff,
         &nativeValue, &nativeChoose},
    };
    return settings;
}

} // namespace host
