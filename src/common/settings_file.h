// The PC settings file, lpn-display.ini in the install folder: what the F11 menu, the game's PC
// SETTINGS screen and the launcher (src/launcher) all read and change. Kept free of the host so
// the launcher can share it.
#pragma once

#include "common/keys.h"

#include <cstdint>
#include <string>

namespace host {

enum class WindowMode { Windowed, Borderless, Fullscreen };
// The temporal upscaler that replaces the game's SMAA (gpu/upscale.h): NVIDIA DLSS (an RTX card
// with NVIDIA's driver) or AMD FSR 3.1 (any GPU). Off keeps the game's own anti-aliasing.
enum class Upscaler { Off, Dlss, Fsr };
constexpr int kUpscalerChoices = 3;
constexpr const char* kUpscalerNames[kUpscalerChoices] = {"Off", "DLSS", "FSR 3.1"};
// How small the upscaler's scene is drawn. Native anti-aliases at the resolution as set (DLAA,
// or FSR's native AA); the others draw the scene smaller (each side divided by
// kUpscaleRatios) and upscale it to the output size. Changing between Native and the others
// takes a restart (the game picks its render size at boot).
enum class UpscaleQuality { Native, Quality, Balanced, Performance };
constexpr int kUpscaleQualities = 4;
constexpr const char* kUpscaleQualityNames[kUpscaleQualities] = {"Native", "Quality", "Balanced", "Performance"};
constexpr double kUpscaleRatios[kUpscaleQualities] = {1.0, 1.5, 1.7, 2.0};
// "Off", "DLAA", "DLSS Quality", "FSR Native AA", "FSR Performance", ...
std::string upscaleLabel(Upscaler u, UpscaleQuality q);
// Which controller's buttons the menus' control hints show (host/pad_glyphs.h). Auto follows the
// controller plugged in.
enum class ButtonIcons { PlayStation, Xbox, Switch, Auto };
constexpr int kButtonIconChoices = 4;
constexpr const char* kButtonIconNames[kButtonIconChoices] = {"PlayStation", "Xbox", "Switch", "Auto"};
// The picture's shape. 16:9 is the game's own. The others render wider (or, at 16:10, narrower)
// at the resolution's height, with the 3D view widened to match (the same vertical field of view)
// and the HUD kept at 16:9 in the middle (display_settings.h).
enum class AspectRatio { Wide16x9, Wide16x10, Ultrawide21x9 };
constexpr int kAspectChoices = 3;
constexpr const char* kAspectNames[kAspectChoices] = {"16:9", "16:10", "21:9"};
double aspectValue(AspectRatio a); // 16/9, 16/10, 64/27 (2560x1080)
// Anisotropic filtering forced on the game's filtered textures (gpu/renderer.cpp), at most what
// the GPU supports. Off leaves each texture as the game sets it (a few ask for some themselves).
constexpr int kAnisoChoices[] = {0, 2, 4, 8, 16};
constexpr int kAnisoCount = int(sizeof kAnisoChoices / sizeof kAnisoChoices[0]);
constexpr const char* kAnisoNames[kAnisoCount] = {"Off", "2x", "4x", "8x", "16x"};
// Render Scale: the 3D scene drawn at this percentage of the resolution (each side), then scaled
// to it by the game's own final pass, as the base PS4 does from 1600x896 to 1920x1080. Above 100
// draws it bigger and scales it down (supersampling). Only with the Upscaler off: an upscaler's
// quality sets the scene's size itself. The scene is kept to 3840x2160 at most (the most the game
// draws, in its PS4 Pro 4K mode).
constexpr int kRenderScaleChoices[] = {50, 60, 70, 75, 80, 90, 100, 125, 150, 175, 200};
constexpr int kRenderScaleCount = int(sizeof kRenderScaleChoices / sizeof kRenderScaleChoices[0]);
constexpr int kRenderScaleDefault = 100;

// Shadow Quality: the size of the game's shadow maps (graphics_quality.h). Original is the PS4's
// 1024x1024; Low halves it, High doubles it.
enum class ShadowQuality { Low, Original, High };
constexpr int kShadowQualities = 3;
constexpr const char* kShadowQualityNames[kShadowQualities] = {"Low", "Original", "High"};
constexpr int kShadowMapSizes[kShadowQualities] = {512, 1024, 2048};

// Draw Distance: how far around the player the game streams in its full-detail map areas
// (graphics_quality.h); past them it draws its low-detail stand-ins. Original is the PS4's.
enum class DrawDistance { Near, Original, Far };
constexpr int kDrawDistances = 3;
constexpr const char* kDrawDistanceNames[kDrawDistances] = {"Near", "Original", "Far"};

// Geometry Quality: how many passers-by the game keeps on the streets at once
// (graphics_quality.h). Original is the PS4's 255; the game has no room for more.
enum class GeometryQuality { Low, Medium, Original };
constexpr int kGeometryQualities = 3;
constexpr const char* kGeometryQualityNames[kGeometryQualities] = {"Low", "Medium", "Original"};
constexpr int kCrowdSizes[kGeometryQualities] = {64, 128, 255};

// LoD Scaling: a multiplier on the distances at which passers-by drop to less frequent updates
// (graphics_quality.h). Scenery detail by distance is Draw Distance's.
constexpr int kLodScaleChoices = 4;
constexpr const char* kLodScaleNames[kLodScaleChoices] = {"0.5x", "1x (Original)", "2x", "4x"};
constexpr double kLodScales[kLodScaleChoices] = {0.5, 1.0, 2.0, 4.0};
constexpr int kLodScaleDefault = 1;

// Master Volume: a gain on all of the game's sound, in percent. 100 plays it as the game mixes it;
// above that is boosted, with a soft limiter keeping peaks from clipping (hle_services.cpp).
constexpr int kVolumeChoices[] = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200};
constexpr int kVolumeCount = int(sizeof kVolumeChoices / sizeof kVolumeChoices[0]);
constexpr int kVolumeDefault = 100;
// Speakers: the game mixes 7.1. Stereo folds it down to two channels itself (front at full level,
// centre and surrounds at -3 dB, as ITU-R BS.775 does); Surround hands the 7.1 to the system.
enum class Speakers { Stereo, Surround };
constexpr int kSpeakerChoices = 2;
constexpr const char* kSpeakerNames[kSpeakerChoices] = {"Stereo", "Surround 7.1"};

// Mouse Sensitivity: how far the camera turns for the mouse's movement, 1 to 10.
constexpr int kMouseSensitivityMax = 10, kMouseSensitivityDefault = 5;

struct DisplaySettings {
    WindowMode window = WindowMode::Windowed;
    // The game's 3D resolution; 0 keeps the game's own (1600x896, as on a base PS4).
    uint32_t width = 0, height = 0;
    // Frames a second shown at most (see setFpsCap); 0 leaves the rate to the game.
    int fps = 30;
    bool fpsCounter = false; // frames shown a second, in the top right corner
    Upscaler upscaler = Upscaler::Off;
    UpscaleQuality upscaleQuality = UpscaleQuality::Quality;
    bool skipIntro = false; // fast-forward the boot logos to the title screen
    // The launcher starts the game straight away instead of showing its window (launcher/main.cpp);
    // lpn-launcher --launcher (or Shift held on Windows) shows it anyway.
    bool skipLauncher = false;
    ButtonIcons buttonIcons = ButtonIcons::PlayStation; // as the game draws its own
    AspectRatio aspect = AspectRatio::Wide16x9;
    int anisotropy = 0; // one of kAnisoChoices
    int renderScale = kRenderScaleDefault; // percent, one of kRenderScaleChoices
    // The game's screen-space ambient occlusion (graphics_quality.h). Off draws no occlusion.
    bool ssao = true;
    ShadowQuality shadowQuality = ShadowQuality::Original;
    DrawDistance drawDistance = DrawDistance::Original;
    GeometryQuality geometryQuality = GeometryQuality::Original;
    int lodScale = kLodScaleDefault; // index into kLodScales
    // Present each frame at the monitor's refresh (no tearing). Off shows it as soon as it is
    // ready; the frame rate cap still paces the game.
    bool vsync = true;
    // Real-time cutscenes (the game's 1/30 s step) follow the frame rate cap instead of staying at
    // 30. Pre-rendered videos stay at 30 either way (display_settings.h). Experimental.
    bool uncapCutscenes = false;
    // Build every shader and pipeline the cache knows before the game starts, behind a progress
    // screen, instead of in the background while it plays (gpu/renderer.cpp).
    bool precompileShaders = true;
    // Draw the passes the native renderer has rebuilt (host/native, docs/native-renderer.md) with
    // its own shaders instead of the game's recompiled ones. Off draws everything as before.
    bool nativeRenderer = true;
    int volume = kVolumeDefault; // percent, one of kVolumeChoices
    Speakers speakers = Speakers::Stereo;
    KeyBindings keys = kDefaultKeys; // the keyboard's and mouse's controls (common/keys.h)
    // Moving the mouse turns the camera (the right stick), with the cursor kept in the window
    // while playing. Off: the mouse only shakes the pad, as before.
    bool mouseCamera = true;
    int mouseSensitivity = kMouseSensitivityDefault; // 1 .. kMouseSensitivityMax
    bool invertMouseY = false;
};

constexpr const char* kSettingsFile = "lpn-display.ini";

// Missing or unreadable: s is left as it is.
void readSettings(const std::string& path, DisplaySettings& s);
bool writeSettings(const std::string& path, const DisplaySettings& s);

// The size the game renders (and outputs) at: at 16:9 the resolution as set (0x0: the game's
// own); otherwise the resolution's height (896 for the game's own) and as wide as the aspect ratio
// makes it, to 32 pixels: 1080p at 21:9 is 2560x1080, at 16:10 1728x1080.
void renderSize(const DisplaySettings& s, uint32_t* width, uint32_t* height);
// How much smaller than the output the scene is drawn: 1 without an upscaler or at Native.
double upscaleRatio(const DisplaySettings& s);
// The scene's size for an output of outW x outH at a ratio: each side divided by it, to 8 pixels.
// A ratio below 1 (Render Scale above 100%) draws it bigger, to 3840x2160 at most.
void upscaledSceneSize(uint32_t outW, uint32_t outH, double ratio, uint32_t* w, uint32_t* h);

// The choices the menus offer.
constexpr const char* kWindowModeNames[] = {"Windowed", "Borderless Fullscreen", "Fullscreen"};
struct Resolution {
    uint32_t w, h; // 0x0: the game's own
    const char* label;
};
constexpr Resolution kResolutions[] = {
    {1280, 720, "1280x720"},
    {0, 0, "1600x896 (PS4)"},
    {1920, 1080, "1920x1080 (PS4 Pro)"},
    {2560, 1440, "2560x1440"},
    {3840, 2160, "3840x2160 (4K)"},
};
constexpr int kResCount = int(sizeof kResolutions / sizeof kResolutions[0]);
// The game runs at 60 and drops itself to 30 in cutscenes and 20 on loading screens. Above 60
// (90, or uncapped at the monitor's refresh rate) the frame clock is patched to keep its speed,
// and the pad history keeps one entry per 1/60 s so mashing moves still count (input_history.h).
// At 60, 90 or uncapped the title screen follows the cap too; cutscenes stay at 30 unless
// uncapCutscenes is on.
constexpr int kFpsChoices[] = {30, 60, 90, 0};
constexpr int kFpsCount = int(sizeof kFpsChoices / sizeof kFpsChoices[0]);

} // namespace host
