// The Settings window's options and tabs (settings_dialog.h). The controls are in
// settings_dialog_win32.cpp and settings_dialog_gtk.cpp.
#include "launcher/settings_dialog.h"

#include <algorithm>
#include <cmath>

namespace launcher::settings {

using host::DisplaySettings;

namespace {

std::vector<std::string> names(const char* const* n, int count) { return {n, n + count}; }

// A resolution from the ini that the list does not hold is shown after the list's own.
int resIndex(const DisplaySettings& s) {
    for (int i = 0; i < host::kResCount; ++i)
        if (host::kResolutions[i].w == s.width && host::kResolutions[i].h == s.height) return i;
    return host::kResCount;
}
std::vector<std::string> resChoices(const DisplaySettings& s) {
    std::vector<std::string> out;
    for (const host::Resolution& r : host::kResolutions) out.push_back(r.label);
    if (resIndex(s) == host::kResCount) out.push_back(std::to_string(s.width) + "x" + std::to_string(s.height));
    return out;
}
void resSet(DisplaySettings& s, int i) {
    if (i >= 0 && i < host::kResCount) s.width = host::kResolutions[i].w, s.height = host::kResolutions[i].h;
}

int fpsIndex(const DisplaySettings& s) {
    for (int i = 0; i < host::kFpsCount; ++i)
        if (host::kFpsChoices[i] == s.fps) return i;
    return host::kFpsCount;
}
std::vector<std::string> fpsChoices(const DisplaySettings& s) {
    std::vector<std::string> out;
    for (int f : host::kFpsChoices) out.push_back(f ? std::to_string(f) + " FPS" : "Uncapped");
    if (fpsIndex(s) == host::kFpsCount) out.push_back(std::to_string(s.fps) + " FPS");
    return out;
}

int anisoIndex(const DisplaySettings& s) {
    for (int i = 0; i < host::kAnisoCount; ++i)
        if (host::kAnisoChoices[i] == s.anisotropy) return i;
    return 0;
}

int scaleIndex(const DisplaySettings& s) {
    for (int i = 0; i < host::kRenderScaleCount; ++i)
        if (host::kRenderScaleChoices[i] == s.renderScale) return i;
    return int(std::find(std::begin(host::kRenderScaleChoices), std::end(host::kRenderScaleChoices), host::kRenderScaleDefault) -
               std::begin(host::kRenderScaleChoices));
}
std::vector<std::string> scaleChoices(const DisplaySettings&) {
    std::vector<std::string> out;
    for (int p : host::kRenderScaleChoices) out.push_back(std::to_string(p) + "%");
    return out;
}

int volumeIndex(const DisplaySettings& s) {
    for (int i = 0; i < host::kVolumeCount; ++i)
        if (host::kVolumeChoices[i] == s.volume) return i;
    return int(std::find(std::begin(host::kVolumeChoices), std::end(host::kVolumeChoices), host::kVolumeDefault) -
               std::begin(host::kVolumeChoices));
}
std::vector<std::string> volumeChoices(const DisplaySettings&) {
    std::vector<std::string> out;
    for (int v : host::kVolumeChoices) out.push_back(std::to_string(v) + "%");
    return out;
}

const std::vector<Tab> kTabs = {
    {"Display",
     {
         {"Window Mode", "Play in a window, a borderless window or fullscreen.", false,
          [](const DisplaySettings&) { return names(host::kWindowModeNames, 3); },
          [](const DisplaySettings& s) { return int(s.window); },
          [](DisplaySettings& s, int i) { s.window = host::WindowMode(i); }},
         {"Resolution", "The 3D rendering resolution.", true, resChoices, resIndex, resSet},
         {"Aspect Ratio", "Match your monitor's shape: the 3D view widens to fit, the HUD stays 16:9 in the middle.", true,
          [](const DisplaySettings&) { return names(host::kAspectNames, host::kAspectChoices); },
          [](const DisplaySettings& s) { return int(s.aspect); },
          [](DisplaySettings& s, int i) { s.aspect = host::AspectRatio(i); }},
         {"Frame Rate Cap", "The most frames shown per second. Uncapped follows the monitor's refresh rate.", false,
          fpsChoices, fpsIndex,
          [](DisplaySettings& s, int i) {
              if (i >= 0 && i < host::kFpsCount) s.fps = host::kFpsChoices[i];
          }},
         {"Uncap Cutscenes",
          "Real-time cutscenes follow the frame rate cap instead of 30 fps. Pre-rendered videos stay at 30. Experimental.",
          false, nullptr, [](const DisplaySettings& s) { return int(s.uncapCutscenes); },
          [](DisplaySettings& s, int v) { s.uncapCutscenes = v; }},
         {"VSync", "Show each frame at the monitor's refresh, without tearing. Off can lower input lag.", false, nullptr,
          [](const DisplaySettings& s) { return int(s.vsync); }, [](DisplaySettings& s, int v) { s.vsync = v; }},
         {"FPS Counter", "Show the frame rate in the top right corner of the screen.", false, nullptr,
          [](const DisplaySettings& s) { return int(s.fpsCounter); },
          [](DisplaySettings& s, int v) { s.fpsCounter = v; }},
     }},
    {"Graphics",
     {
         {"Upscaler",
          "Replace the game's anti-aliasing with NVIDIA DLSS (RTX cards with NVIDIA's driver) or AMD FSR 3.1 (any GPU). "
          "Off on a GPU that cannot run the one chosen.",
          true, [](const DisplaySettings&) { return names(host::kUpscalerNames, host::kUpscalerChoices); },
          [](const DisplaySettings& s) { return int(s.upscaler); },
          [](DisplaySettings& s, int i) { s.upscaler = host::Upscaler(std::clamp(i, 0, host::kUpscalerChoices - 1)); }},
         {"Upscale Quality",
          "Native anti-aliases at the resolution as set (DLAA). Quality, Balanced and Performance render the 3D scene "
          "smaller (1.5x, 1.7x, 2x) and upscale it, for more speed.",
          true, [](const DisplaySettings&) { return names(host::kUpscaleQualityNames, host::kUpscaleQualities); },
          [](const DisplaySettings& s) { return int(s.upscaleQuality); },
          [](DisplaySettings& s, int i) {
              s.upscaleQuality = host::UpscaleQuality(std::clamp(i, 0, host::kUpscaleQualities - 1));
          },
          "Upscaler"},
         {"Render Scale",
          "Draw the 3D scene at this share of the resolution and scale it to fit: below 100% for speed, above it for a "
          "sharper picture (at most 3840x2160). With an Upscaler on, its quality sets this instead.",
          true, scaleChoices, scaleIndex,
          [](DisplaySettings& s, int i) { s.renderScale = host::kRenderScaleChoices[std::clamp(i, 0, host::kRenderScaleCount - 1)]; },
          "Upscaler", true},
         {"Shadow Quality",
          "The size of the shadow maps: Original is the PS4's (1024x1024). High doubles it for sharper shadows; Low halves it for speed.",
          true, [](const DisplaySettings&) { return names(host::kShadowQualityNames, host::kShadowQualities); },
          [](const DisplaySettings& s) { return int(s.shadowQuality); },
          [](DisplaySettings& s, int i) { s.shadowQuality = host::ShadowQuality(std::clamp(i, 0, host::kShadowQualities - 1)); }},
         {"Draw Distance",
          "How far around you the city is drawn in full detail; past that the game draws simpler stand-ins. "
          "Original is the PS4's. Far loads more of the city at once; Near less, for speed.",
          true, [](const DisplaySettings&) { return names(host::kDrawDistanceNames, host::kDrawDistances); },
          [](const DisplaySettings& s) { return int(s.drawDistance); },
          [](DisplaySettings& s, int i) { s.drawDistance = host::DrawDistance(std::clamp(i, 0, host::kDrawDistances - 1)); }},
         {"Geometry Quality",
          "How many passers-by walk the streets at once: Original is the PS4's (up to 255). "
          "Medium and Low keep half and a quarter of that, for speed. The game has no room for more.",
          true, [](const DisplaySettings&) { return names(host::kGeometryQualityNames, host::kGeometryQualities); },
          [](const DisplaySettings& s) { return int(s.geometryQuality); },
          [](DisplaySettings& s, int i) { s.geometryQuality = host::GeometryQuality(std::clamp(i, 0, host::kGeometryQualities - 1)); }},
         {"LoD Scaling",
          "How far away passers-by keep their full detail: within 15 m (at 1x) they update every frame, out to 50 m "
          "every third, beyond that every fifth. Higher keeps distant people moving smoothly, at some CPU cost. "
          "The scenery's detail by distance is Draw Distance.",
          true, [](const DisplaySettings&) { return names(host::kLodScaleNames, host::kLodScaleChoices); },
          [](const DisplaySettings& s) { return s.lodScale; },
          [](DisplaySettings& s, int i) { s.lodScale = std::clamp(i, 0, host::kLodScaleChoices - 1); }},
         {"SSAO", "Ambient occlusion: the soft shading where things meet, such as under people's feet and in corners. Off for speed.",
          true, nullptr, [](const DisplaySettings& s) { return int(s.ssao); }, [](DisplaySettings& s, int v) { s.ssao = v; }},
         {"Anisotropic Filtering", "Keep textures sharp at a glancing angle, such as the ground ahead. Up to what your GPU supports.",
          false, [](const DisplaySettings&) { return names(host::kAnisoNames, host::kAnisoCount); }, anisoIndex,
          [](DisplaySettings& s, int i) { s.anisotropy = host::kAnisoChoices[std::clamp(i, 0, host::kAnisoCount - 1)]; }},
         {"Compile Shaders",
          "Build every shader seen in earlier runs before the game starts, so they don't stutter in play. In Background: they build while you play.",
          false, [](const DisplaySettings&) { return std::vector<std::string>{"At Startup", "In Background"}; },
          [](const DisplaySettings& s) { return int(!s.precompileShaders); },
          [](DisplaySettings& s, int i) { s.precompileShaders = i == 0; }},
         {"Native Renderer",
          "Draw the passes rebuilt for PC (so far the game's own anti-aliasing, with the Upscaler off) with their own "
          "shaders instead of the game's recompiled ones. Off draws everything as before.",
          false, nullptr, [](const DisplaySettings& s) { return int(s.nativeRenderer); },
          [](DisplaySettings& s, int v) { s.nativeRenderer = v; }},
     }},
    {"Audio",
     {
         {"Master Volume", "How loud the game plays. Above 100% boosts it, with a limiter keeping loud moments from distorting.",
          false, volumeChoices, volumeIndex,
          [](DisplaySettings& s, int i) { s.volume = host::kVolumeChoices[std::clamp(i, 0, host::kVolumeCount - 1)]; }},
         {"Speakers",
          "The game mixes 7.1 surround. Stereo folds it down to two channels for speakers and headphones; "
          "Surround 7.1 sends all eight channels for a surround system.",
          true, [](const DisplaySettings&) { return names(host::kSpeakerNames, host::kSpeakerChoices); },
          [](const DisplaySettings& s) { return int(s.speakers); },
          [](DisplaySettings& s, int i) { s.speakers = host::Speakers(std::clamp(i, 0, host::kSpeakerChoices - 1)); }},
     }},
    {"Controls",
     {
         {"Button Icons", "Which controller's buttons to show. Auto matches your controller.", true,
          [](const DisplaySettings&) { return names(host::kButtonIconNames, host::kButtonIconChoices); },
          [](const DisplaySettings& s) { return int(s.buttonIcons); },
          [](DisplaySettings& s, int i) { s.buttonIcons = host::ButtonIcons(i); }},
         {"Mouse Camera",
          "Turn the camera with the mouse. The cursor stays in the game window while you play; F11 frees it. "
          "Off: the mouse only shakes the controller, as before.",
          false, nullptr, [](const DisplaySettings& s) { return int(s.mouseCamera); },
          [](DisplaySettings& s, int v) { s.mouseCamera = v; }},
         {"Mouse Sensitivity", "How far the camera turns as you move the mouse.", false,
          [](const DisplaySettings&) {
              std::vector<std::string> out;
              for (int i = 1; i <= host::kMouseSensitivityMax; ++i) out.push_back(std::to_string(i));
              return out;
          },
          [](const DisplaySettings& s) { return std::clamp(s.mouseSensitivity, 1, host::kMouseSensitivityMax) - 1; },
          [](DisplaySettings& s, int i) { s.mouseSensitivity = std::clamp(i + 1, 1, host::kMouseSensitivityMax); },
          "Mouse Camera"},
         {"Invert Mouse Y", "Moving the mouse forward looks down instead of up.", false, nullptr,
          [](const DisplaySettings& s) { return int(s.invertMouseY); }, [](DisplaySettings& s, int v) { s.invertMouseY = v; },
          "Mouse Camera"},
     }},
    {"Keyboard & Mouse",
     {},
     true,
     "Click a box, then press a key, click a mouse button on it or turn the wheel. "
     "A key in use elsewhere swaps with the old one. X clears both."},
    {"Extras",
     {
         {"Skip Intro Logos", "Go straight to the title screen when the game starts.", false, nullptr,
          [](const DisplaySettings& s) { return int(s.skipIntro); }, [](DisplaySettings& s, int v) { s.skipIntro = v; }},
         {"Skip Launcher",
          "Start the game straight away, without the launcher. To see it again, start it with --launcher, hold Shift "
          "as it starts (Windows), or set skip_launcher = off in lpn-display.ini.",
          false, nullptr, [](const DisplaySettings& s) { return int(s.skipLauncher); },
          [](DisplaySettings& s, int v) { s.skipLauncher = v; }},
     }},
};

} // namespace

const std::vector<Tab>& tabs() { return kTabs; }

std::string tabNote(const Tab& t) {
    if (t.note) return t.note;
    std::vector<const char*> later;
    for (const Option& o : t.options)
        if (o.nextStart) later.push_back(o.label);
    if (later.empty()) return {};
    std::string s;
    for (size_t i = 0; i < later.size(); ++i)
        s += (i == 0 ? "" : i + 1 == later.size() ? " and " : ", ") + std::string(later[i]);
    return s + (later.size() == 1 ? " takes" : " take") + " effect the next time the game starts.";
}

Image coverCrop(const Image& art, int w, int h) {
    Image out;
    if (art.w <= 0 || art.h <= 0 || w <= 0 || h <= 0) return out;
    out.w = w, out.h = h;
    out.rgba.resize(size_t(w) * h * 4);
    const double scale = std::max(double(w) / art.w, double(h) / art.h);
    const double x0 = (art.w * scale - w) / 2, y0 = (art.h * scale - h) * 0.4;
    // Each output pixel averages the source pixels under it (the art is larger than the banner).
    const double step = 1 / scale;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const double sx = (x + x0) * step, sy = (y + y0) * step;
            const int ax = std::clamp(int(sx), 0, art.w - 1), ay = std::clamp(int(sy), 0, art.h - 1);
            const int bx = std::clamp(int(std::ceil(sx + step)), ax + 1, art.w), by = std::clamp(int(std::ceil(sy + step)), ay + 1, art.h);
            unsigned sum[4] = {};
            for (int j = ay; j < by; ++j)
                for (int i = ax; i < bx; ++i)
                    for (int c = 0; c < 4; ++c) sum[c] += art.rgba[(size_t(j) * art.w + i) * 4 + c];
            const unsigned n = unsigned((bx - ax) * (by - ay));
            for (int c = 0; c < 4; ++c) out.rgba[(size_t(y) * w + x) * 4 + c] = uint8_t(sum[c] / n);
        }
    return out;
}

} // namespace launcher::settings
