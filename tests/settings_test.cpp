// Tests for lpn-display.ini's upscaler settings (common/settings_file.h): the older dlss key, a
// round trip, and the scene size an upscale ratio gives.

#include "common/settings_file.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

int failures = 0;

#define CHECK_EQ(a, b)                                                                              \
    do {                                                                                            \
        if ((a) != (b)) {                                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s == %s\n", __FILE__, __LINE__, #a, #b); \
            ++failures;                                                                             \
        }                                                                                           \
    } while (0)

host::DisplaySettings readText(const fs::path& p, const std::string& text) {
    std::ofstream(p) << text;
    host::DisplaySettings s;
    host::readSettings(p.string(), s);
    return s;
}

} // namespace

int main() {
    const fs::path ini = fs::temp_directory_path() / "lpn-settings-test.ini";

    // Older files: dlss = dlaa / quality / ... becomes the DLSS upscaler at that quality.
    host::DisplaySettings s = readText(ini, "dlss = dlaa\n");
    CHECK_EQ(s.upscaler, host::Upscaler::Dlss);
    CHECK_EQ(s.upscaleQuality, host::UpscaleQuality::Native);
    s = readText(ini, "dlss = performance\n");
    CHECK_EQ(s.upscaler, host::Upscaler::Dlss);
    CHECK_EQ(s.upscaleQuality, host::UpscaleQuality::Performance);
    s = readText(ini, "dlss = off\n");
    CHECK_EQ(s.upscaler, host::Upscaler::Off);

    // A round trip of the new keys.
    s = host::DisplaySettings{};
    s.upscaler = host::Upscaler::Fsr;
    s.upscaleQuality = host::UpscaleQuality::Balanced;
    CHECK_EQ(host::writeSettings(ini.string(), s), true);
    host::DisplaySettings t;
    host::readSettings(ini.string(), t);
    CHECK_EQ(t.upscaler, host::Upscaler::Fsr);
    CHECK_EQ(t.upscaleQuality, host::UpscaleQuality::Balanced);
    CHECK_EQ(host::upscaleLabel(t.upscaler, t.upscaleQuality), std::string("FSR Balanced"));
    CHECK_EQ(host::upscaleLabel(host::Upscaler::Dlss, host::UpscaleQuality::Native), std::string("DLAA"));

    // Skip Launcher: off by default, kept by a round trip.
    CHECK_EQ(host::DisplaySettings{}.skipLauncher, false);
    host::DisplaySettings skip;
    skip.skipLauncher = true;
    CHECK_EQ(host::writeSettings(ini.string(), skip), true);
    host::DisplaySettings skipRead;
    host::readSettings(ini.string(), skipRead);
    CHECK_EQ(skipRead.skipLauncher, true);
    CHECK_EQ(readText(ini, "skip_launcher = off\n").skipLauncher, false);

    // Ratios: Native and Off draw at the resolution; the others smaller, to 8 pixels.
    CHECK_EQ(host::upscaleRatio(t), 1.7);
    t.upscaler = host::Upscaler::Off;
    CHECK_EQ(host::upscaleRatio(t), 1.0);
    uint32_t w = 0, h = 0;
    host::upscaledSceneSize(1920, 1080, 1.5, &w, &h);
    CHECK_EQ(w, 1280u);
    CHECK_EQ(h, 720u);
    host::upscaledSceneSize(2560, 1440, 2.0, &w, &h);
    CHECK_EQ(w, 1280u);
    CHECK_EQ(h, 720u);
    host::upscaledSceneSize(1920, 1080, 1.0, &w, &h);
    CHECK_EQ(w, 1920u);
    CHECK_EQ(h, 1080u);

    // Render Scale: 50% of the PS4's 1600x896, 150% of 1080p, and 200% of 1440p kept to 4K.
    host::upscaledSceneSize(1600, 896, 100.0 / 50, &w, &h);
    CHECK_EQ(w, 800u);
    CHECK_EQ(h, 448u);
    host::upscaledSceneSize(1920, 1080, 100.0 / 150, &w, &h);
    CHECK_EQ(w, 2880u);
    CHECK_EQ(h, 1624u);
    host::upscaledSceneSize(2560, 1440, 100.0 / 200, &w, &h);
    CHECK_EQ(w, 3840u);
    CHECK_EQ(h, 2160u);
    // Its round trip, and a value the list does not hold kept at the default.
    s = host::DisplaySettings{};
    s.renderScale = 75;
    CHECK_EQ(host::writeSettings(ini.string(), s), true);
    t = host::DisplaySettings{};
    host::readSettings(ini.string(), t);
    CHECK_EQ(t.renderScale, 75);
    CHECK_EQ(readText(ini, "render_scale = 33\n").renderScale, 100);

    // SSAO and Shadow Quality: on and Original (the game's own) unless the file says otherwise.
    CHECK_EQ(readText(ini, "").ssao, true);
    CHECK_EQ(readText(ini, "").shadowQuality, host::ShadowQuality::Original);
    CHECK_EQ(readText(ini, "").drawDistance, host::DrawDistance::Original);
    CHECK_EQ(readText(ini, "").geometryQuality, host::GeometryQuality::Original);
    CHECK_EQ(readText(ini, "").lodScale, host::kLodScaleDefault);
    s = host::DisplaySettings{};
    s.drawDistance = host::DrawDistance::Far;
    s.geometryQuality = host::GeometryQuality::Low;
    s.lodScale = 3;
    s.ssao = false;
    s.shadowQuality = host::ShadowQuality::High;
    CHECK_EQ(host::writeSettings(ini.string(), s), true);
    t = host::DisplaySettings{};
    host::readSettings(ini.string(), t);
    CHECK_EQ(t.ssao, false);
    CHECK_EQ(t.shadowQuality, host::ShadowQuality::High);
    CHECK_EQ(t.drawDistance, host::DrawDistance::Far);
    CHECK_EQ(t.geometryQuality, host::GeometryQuality::Low);
    CHECK_EQ(t.lodScale, 3);

    // Keyboard controls: the old keys unless the file says otherwise; binding a key in use swaps
    // it with the control's old key; none and the swap survive the round trip.
    CHECK_EQ(readText(ini, "").keys == host::kDefaultKeys, true);
    s = host::DisplaySettings{};
    host::bindKey(s.keys, int(host::KeyAction::Cross), host::keyById("W")->scancode);
    CHECK_EQ(s.keys[size_t(host::KeyAction::MoveUp)], host::keyById("Enter")->scancode);
    s.keys[size_t(host::KeyAction::Circle)] = 0;
    s.keys[size_t(host::KeyAction::L3)] = host::keyById("LeftShift")->scancode;
    CHECK_EQ(host::writeSettings(ini.string(), s), true);
    t = host::DisplaySettings{};
    host::readSettings(ini.string(), t);
    CHECK_EQ(t.keys == s.keys, true);
    CHECK_EQ(readText(ini, "key_r3 = Space\nkey_cross = nonsense\n").keys[size_t(host::KeyAction::R3)],
             host::keyById("Space")->scancode);
    CHECK_EQ(readText(ini, "key_cross = nonsense\n").keys[size_t(host::KeyAction::Cross)],
             host::keyById("Enter")->scancode);
    CHECK_EQ(host::keyByWinScan(0x48, true)->scancode, host::keyByEvdev(103)->scancode); // Up
    // The second set (the mouse's by default) and the mouse settings.
    CHECK_EQ(s.keys[size_t(host::KeyAction::Square) + host::kKeyActions], host::kMouseLeft);
    s = host::DisplaySettings{};
    host::bindKey(s.keys, int(host::KeyAction::Cross) + host::kKeyActions, host::kMouseLeft); // from Square's
    CHECK_EQ(s.keys[size_t(host::KeyAction::Square) + host::kKeyActions], 0);
    s.mouseCamera = false, s.mouseSensitivity = 8, s.invertMouseY = true;
    CHECK_EQ(host::writeSettings(ini.string(), s), true);
    t = host::DisplaySettings{};
    host::readSettings(ini.string(), t);
    CHECK_EQ(t.keys == s.keys, true);
    CHECK_EQ(t.mouseCamera, false);
    CHECK_EQ(t.mouseSensitivity, 8);
    CHECK_EQ(t.invertMouseY, true);
    CHECK_EQ(readText(ini, "").mouseCamera, true);
    CHECK_EQ(host::keyByWinScan(0, false) == nullptr, true); // the mouse's entries have no scan code

    fs::remove(ini);
    if (failures) std::fprintf(stderr, "%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
