#include "common/settings_file.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace host {

namespace {

const char* modeKey(WindowMode m) {
    return m == WindowMode::Borderless ? "borderless" : m == WindowMode::Fullscreen ? "fullscreen" : "windowed";
}

const char* const kUpscalerKeys[kUpscalerChoices] = {"off", "dlss", "fsr"};
const char* const kQualityKeys[kUpscaleQualities] = {"native", "quality", "balanced", "performance"};
const char* const kButtonIconKeys[kButtonIconChoices] = {"playstation", "xbox", "switch", "auto"};
const char* const kAspectKeys[kAspectChoices] = {"16:9", "16:10", "21:9"};
const char* const kShadowKeys[kShadowQualities] = {"low", "original", "high"};
const char* const kDrawDistanceKeys[kDrawDistances] = {"near", "original", "far"};
const char* const kGeometryKeys[kGeometryQualities] = {"low", "medium", "original"};
const char* const kLodScaleKeys[kLodScaleChoices] = {"0.5", "1", "2", "4"};
const char* const kSpeakerKeys[kSpeakerChoices] = {"stereo", "surround"};

} // namespace

double aspectValue(AspectRatio a) {
    return a == AspectRatio::Wide16x10 ? 16.0 / 10 : a == AspectRatio::Ultrawide21x9 ? 64.0 / 27 : 16.0 / 9;
}

void renderSize(const DisplaySettings& s, uint32_t* width, uint32_t* height) {
    *width = s.width, *height = s.height;
    if (s.aspect == AspectRatio::Wide16x9) return;
    const uint32_t h = s.height ? s.height : 896;
    uint32_t w = uint32_t(h * aspectValue(s.aspect) / 32 + 0.5) * 32;
    // The game packs its display size into 12 bits a side (display_settings.cpp).
    w = std::min<uint32_t>(w, 4064);
    *width = w, *height = h;
}

std::string upscaleLabel(Upscaler u, UpscaleQuality q) {
    if (u == Upscaler::Off) return "Off";
    if (u == Upscaler::Dlss) return q == UpscaleQuality::Native ? "DLAA" : std::string("DLSS ") + kUpscaleQualityNames[int(q)];
    return q == UpscaleQuality::Native ? "FSR Native AA" : std::string("FSR ") + kUpscaleQualityNames[int(q)];
}

double upscaleRatio(const DisplaySettings& s) {
    return s.upscaler == Upscaler::Off ? 1.0 : kUpscaleRatios[int(s.upscaleQuality)];
}

void upscaledSceneSize(uint32_t outW, uint32_t outH, double ratio, uint32_t* w, uint32_t* h) {
    if (ratio == 1.0 || ratio <= 0) {
        *w = outW, *h = outH;
        return;
    }
    if (ratio < 1.0) // bigger than the output: no more pixels than 3840x2160, and no side past 4064
        ratio = std::max({ratio, std::sqrt(double(outW) * outH / (3840.0 * 2160.0)), outW / 4064.0, outH / 4064.0});
    if (ratio == 1.0) {
        *w = outW, *h = outH;
        return;
    }
    *w = std::max<uint32_t>(64, uint32_t(outW / ratio / 8 + 0.5) * 8);
    *h = std::max<uint32_t>(64, uint32_t(outH / ratio / 8 + 0.5) * 8);
}

void readSettings(const std::string& path, DisplaySettings& s) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return;
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        char key[64], value[64];
        if (std::sscanf(line, " %63[^= ] = %63s", key, value) != 2) continue;
        if (!std::strcmp(key, "window")) {
            for (WindowMode m : {WindowMode::Windowed, WindowMode::Borderless, WindowMode::Fullscreen})
                if (!std::strcmp(value, modeKey(m))) s.window = m;
        } else if (!std::strcmp(key, "resolution")) {
            unsigned w = 0, h = 0;
            if (std::sscanf(value, "%ux%u", &w, &h) == 2 && w >= 320 && h >= 180 && w <= 7680 && h <= 4320)
                s.width = w, s.height = h;
            else s.width = s.height = 0;
        } else if (!std::strcmp(key, "fps")) {
            const int fps = std::atoi(value);
            if (!std::strcmp(value, "uncapped")) s.fps = 0;
            else if (fps >= 10 && fps <= 240) s.fps = fps;
        } else if (!std::strcmp(key, "fps_counter")) {
            s.fpsCounter = !std::strcmp(value, "on");
        } else if (!std::strcmp(key, "upscaler")) {
            for (int i = 0; i < kUpscalerChoices; ++i)
                if (!std::strcmp(value, kUpscalerKeys[i])) s.upscaler = Upscaler(i);
        } else if (!std::strcmp(key, "upscale_quality")) {
            for (int i = 0; i < kUpscaleQualities; ++i)
                if (!std::strcmp(value, kQualityKeys[i])) s.upscaleQuality = UpscaleQuality(i);
        } else if (!std::strcmp(key, "dlss")) { // older files: dlss = off, dlaa, quality, balanced, performance
            if (!std::strcmp(value, "dlaa")) s.upscaler = Upscaler::Dlss, s.upscaleQuality = UpscaleQuality::Native;
            for (int i = 1; i < kUpscaleQualities; ++i)
                if (!std::strcmp(value, kQualityKeys[i])) s.upscaler = Upscaler::Dlss, s.upscaleQuality = UpscaleQuality(i);
        } else if (!std::strcmp(key, "skip_intro")) {
            s.skipIntro = !std::strcmp(value, "on");
        } else if (!std::strcmp(key, "skip_launcher")) {
            s.skipLauncher = !std::strcmp(value, "on");
        } else if (!std::strcmp(key, "button_icons")) {
            for (int i = 0; i < kButtonIconChoices; ++i)
                if (!std::strcmp(value, kButtonIconKeys[i])) s.buttonIcons = ButtonIcons(i);
        } else if (!std::strcmp(key, "renderer")) {
            s.nativeRenderer = std::strcmp(value, "translated") != 0;
        } else if (!std::strcmp(key, "precompile_shaders")) {
            s.precompileShaders = !std::strcmp(value, "on");
        } else if (!std::strcmp(key, "anisotropy")) {
            s.anisotropy = 0;
            for (int i = 1; i < kAnisoCount; ++i)
                if (std::atoi(value) == kAnisoChoices[i]) s.anisotropy = kAnisoChoices[i];
        } else if (!std::strcmp(key, "render_scale")) {
            const int v = std::atoi(value);
            for (int c : kRenderScaleChoices)
                if (v == c) s.renderScale = c;
        } else if (!std::strcmp(key, "ssao")) {
            s.ssao = std::strcmp(value, "off") != 0;
        } else if (!std::strcmp(key, "shadow_quality")) {
            for (int i = 0; i < kShadowQualities; ++i)
                if (!std::strcmp(value, kShadowKeys[i])) s.shadowQuality = ShadowQuality(i);
        } else if (!std::strcmp(key, "draw_distance")) {
            for (int i = 0; i < kDrawDistances; ++i)
                if (!std::strcmp(value, kDrawDistanceKeys[i])) s.drawDistance = DrawDistance(i);
        } else if (!std::strcmp(key, "geometry_quality")) {
            for (int i = 0; i < kGeometryQualities; ++i)
                if (!std::strcmp(value, kGeometryKeys[i])) s.geometryQuality = GeometryQuality(i);
        } else if (!std::strcmp(key, "lod_scale")) {
            for (int i = 0; i < kLodScaleChoices; ++i)
                if (!std::strcmp(value, kLodScaleKeys[i])) s.lodScale = i;
        } else if (!std::strcmp(key, "uncap_cutscenes")) {
            s.uncapCutscenes = !std::strcmp(value, "on");
        } else if (!std::strcmp(key, "vsync")) {
            s.vsync = std::strcmp(value, "off") != 0;
        } else if (!std::strcmp(key, "volume")) {
            const int v = std::atoi(value);
            for (int c : kVolumeChoices)
                if (v == c) s.volume = c;
        } else if (!std::strcmp(key, "speakers")) {
            for (int i = 0; i < kSpeakerChoices; ++i)
                if (!std::strcmp(value, kSpeakerKeys[i])) s.speakers = Speakers(i);
        } else if (!std::strncmp(key, "key_", 4)) { // key_cross, and key_cross_2 for the second set
            for (int i = 0; i < kKeyBindings; ++i) {
                const char* id = kKeyActionIds[i % kKeyActions];
                const size_t n = std::strlen(id);
                const char* rest = key + 4;
                if (std::strncmp(rest, id, n) || std::strcmp(rest + n, i < kKeyActions ? "" : "_2")) continue;
                if (!std::strcmp(value, "none")) s.keys[size_t(i)] = 0;
                else if (const KeyInfo* k = keyById(value)) bindKey(s.keys, i, k->scancode);
            }
        } else if (!std::strcmp(key, "mouse_camera")) {
            s.mouseCamera = std::strcmp(value, "off") != 0;
        } else if (!std::strcmp(key, "mouse_sensitivity")) {
            const int v = std::atoi(value);
            if (v >= 1 && v <= kMouseSensitivityMax) s.mouseSensitivity = v;
        } else if (!std::strcmp(key, "invert_mouse_y")) {
            s.invertMouseY = !std::strcmp(value, "on");
        } else if (!std::strcmp(key, "aspect")) {
            for (int i = 0; i < kAspectChoices; ++i)
                if (!std::strcmp(value, kAspectKeys[i])) s.aspect = AspectRatio(i);
        }
    }
    std::fclose(f);
}

bool writeSettings(const std::string& path, const DisplaySettings& s) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    std::fprintf(f, "window = %s\n", modeKey(s.window));
    if (s.width) std::fprintf(f, "resolution = %ux%u\n", s.width, s.height);
    else std::fprintf(f, "resolution = default\n");
    if (s.fps) std::fprintf(f, "fps = %d\n", s.fps);
    else std::fprintf(f, "fps = uncapped\n");
    std::fprintf(f, "fps_counter = %s\n", s.fpsCounter ? "on" : "off");
    std::fprintf(f, "upscaler = %s\n", kUpscalerKeys[int(s.upscaler)]);
    std::fprintf(f, "upscale_quality = %s\n", kQualityKeys[int(s.upscaleQuality)]);
    std::fprintf(f, "skip_intro = %s\n", s.skipIntro ? "on" : "off");
    std::fprintf(f, "skip_launcher = %s\n", s.skipLauncher ? "on" : "off");
    std::fprintf(f, "button_icons = %s\n", kButtonIconKeys[int(s.buttonIcons)]);
    std::fprintf(f, "aspect = %s\n", kAspectKeys[int(s.aspect)]);
    if (s.anisotropy) std::fprintf(f, "anisotropy = %dx\n", s.anisotropy);
    else std::fprintf(f, "anisotropy = off\n");
    std::fprintf(f, "render_scale = %d\n", s.renderScale);
    std::fprintf(f, "ssao = %s\n", s.ssao ? "on" : "off");
    std::fprintf(f, "shadow_quality = %s\n", kShadowKeys[int(s.shadowQuality)]);
    std::fprintf(f, "draw_distance = %s\n", kDrawDistanceKeys[int(s.drawDistance)]);
    std::fprintf(f, "geometry_quality = %s\n", kGeometryKeys[int(s.geometryQuality)]);
    std::fprintf(f, "lod_scale = %s\n", kLodScaleKeys[std::clamp(s.lodScale, 0, kLodScaleChoices - 1)]);
    std::fprintf(f, "vsync = %s\n", s.vsync ? "on" : "off");
    std::fprintf(f, "uncap_cutscenes = %s\n", s.uncapCutscenes ? "on" : "off");
    std::fprintf(f, "precompile_shaders = %s\n", s.precompileShaders ? "on" : "off");
    std::fprintf(f, "renderer = %s\n", s.nativeRenderer ? "native" : "translated");
    std::fprintf(f, "volume = %d\n", s.volume);
    std::fprintf(f, "speakers = %s\n", kSpeakerKeys[int(s.speakers)]);
    for (int i = 0; i < kKeyBindings; ++i) {
        const KeyInfo* k = keyByScancode(s.keys[size_t(i)]);
        std::fprintf(f, "key_%s%s = %s\n", kKeyActionIds[i % kKeyActions], i < kKeyActions ? "" : "_2", k ? k->id : "none");
    }
    std::fprintf(f, "mouse_camera = %s\n", s.mouseCamera ? "on" : "off");
    std::fprintf(f, "mouse_sensitivity = %d\n", s.mouseSensitivity);
    std::fprintf(f, "invert_mouse_y = %s\n", s.invertMouseY ? "on" : "off");
    return std::fclose(f) == 0;
}

} // namespace host
