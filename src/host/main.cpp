// lpn-host: runs the original Lost Paradise eboot natively on Linux.
//
// The eboot and the game's bundled libc/Fios2 modules are mapped into this process and
// linked against each other; everything they import from the PS4 system libraries is
// bound to our C++ implementations, or to a logging stub until one exists.
#include "host/graphics_quality.h"
#include "host/guest_abi.h"
#include "common/game_dir.h"
#include "common/mods.h"
#include "host/cpu_compat.h"
#include "host/crash.h"
#include "host/display_settings.h"
#include "host/input_history.h"
#include "host/pause_menu.h"
#include "host/title_menu.h"
#include "host/draw_sites.h"
#include "host/gpu/frame_dump.h"
#include "host/hle.h"
#include "host/kernel.h"
#include "host/linker.h"
#include "host/load_exec.h"
#include "host/module.h"
#include "host/native/engine_capture.h"
#include "host/native/shader_names.h"
#include "host/mem_report.h"
#include "host/profile.h"
#include "host/tls.h"
#include "host/gpu/renderer.h"
#include "host/gpu/upscale.h"
#include "host/videoout.h"
#include "host/stall_report.h"
#include "host/window.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <timeapi.h>
#endif

namespace fs = std::filesystem;

namespace {

int usage() {
    std::fprintf(stderr,
                 "usage: lpn-host [<CUSA12776 dir>] --nids <aerolib.csv> [options]\n"
                 "  the game folder defaults to game/CUSA12776 (or another dump in game/) here\n"
                 "  --headless     no window (and no sound)\n"
                 "  --no-audio     no sound\n"
                 "  --trace-files  log every file the game opens\n"
                 "  --dump-frame N write frame N's draws and shaders to ./gpu-dump\n"
                 "  --screenshot N save the Nth displayed frame as screenshot.ppm\n"
                 "  --screenshot-every N  save every Nth displayed frame as screenshot-<frame>.ppm\n"
                 "  --press LIST   scripted button presses, e.g. cross@1800,options@2400 (frame numbers)\n"
                 "  --no-gpu       do not render (no Vulkan)\n"
                 "  --compute-only run GPU compute work but skip draws (fast; the game still progresses)\n"
                 "  --vblank HZ    display refresh rate (default 59.94; uncapped: the monitor's)\n"
                 "  --fps-cap N    show at most N frames a second, at even intervals (default: the F11 menu's; 0: uncapped)\n"
                 "  --data DIR     host folder for saves and downloads (default ./lpn-data)\n"
                 "  --mods DIR     folder of mods, replacement game files (default ./mods)\n"
                 "  --no-mods      play without mods\n"
                 "  --trace-hle N  log each system call's first use, and its first use after frame N\n"
                 "  --strict       stop at the first call to an unimplemented import\n"
                 "  --log-limit N  log the first N calls to each unimplemented import (default 3)\n"
                 "  --list-unimplemented  print every import still bound to a logging stub\n"
                 "  --exec PATH    run another executable of the game, an /app0 path (what the game's\n"
                 "                 sceSystemServiceLoadExec asks for), instead of eboot.bin\n"
                 "  --exec-arg A   an argument for it (repeatable)\n");
    return 2;
}


void onGuestExit() { std::fprintf(stderr, "[host] guest exit handler called\n"); }

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    // 1 ms sleeps: Windows' default timer tick is 15.6 ms, too coarse for the audio grains
    // (about 5 ms each) and the frame pacing, which sleep until a deadline.
    timeBeginPeriod(1);
    // The game runs on this thread, and PS4 code touches stack pages out of order (no stack
    // probes) while Windows only grows a stack page by page: the whole stack is committed here.
    // The executable's default commit is small (CMakeLists.txt), since every other thread, the
    // driver's and SDL's included, gets it too: 32 MB each came to over 3 GB (issue #194).
    {
        MEMORY_BASIC_INFORMATION mbi{};
        VirtualQuery(&mbi, &mbi, sizeof mbi); // the stack's reservation starts at AllocationBase
        const ULONG_PTR low = reinterpret_cast<ULONG_PTR>(mbi.AllocationBase);
        // Below the current frame only: the pages above are in use (and committed) already.
        const ULONG_PTR top = (reinterpret_cast<ULONG_PTR>(&mbi) & ~ULONG_PTR(0xFFF)) - 0x1000;
        DWORD old;
        if (top > low && (!VirtualAlloc(reinterpret_cast<void*>(low), top - low, MEM_COMMIT, PAGE_READWRITE) ||
                          !VirtualProtect(reinterpret_cast<void*>(low), top - low, PAGE_READWRITE, &old)))
            std::fprintf(stderr, "[host] cannot commit the main thread's stack: error %lu\n", GetLastError());
    }
#endif
    host::rememberCommandLine(argc, argv);
    host::profile::avoidRecorderCore(); // inherited by every thread started from here
    host::profile::start();
    host::mem_report::start();
    std::string gameDir, nidPath, dataDir = "lpn-data", modsDir = host::kModsFolder;
    bool listUnimplemented = false, headless = false, gpu = true, computeOnly = false;
    double fpsCap = -1; // -1: the F11 menu's
    std::string execPath;              // --exec: empty for eboot.bin
    std::vector<std::string> execArgs; // --exec-arg
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--nids") && i + 1 < argc) nidPath = argv[++i];
        else if (!std::strcmp(argv[i], "--data") && i + 1 < argc) dataDir = argv[++i];
        else if (!std::strcmp(argv[i], "--mods") && i + 1 < argc) modsDir = argv[++i];
        else if (!std::strcmp(argv[i], "--no-mods")) modsDir.clear();
        else if (!std::strcmp(argv[i], "--strict")) host::hleOptions().abortOnUnimplemented = true;
        else if (!std::strcmp(argv[i], "--trace-hle") && i + 1 < argc) {
            host::hleOptions().traceHle = true;
            host::hleOptions().traceFrom = std::strtoull(argv[++i], nullptr, 0);
        }
        else if (!std::strcmp(argv[i], "--headless")) headless = true;
        else if (!std::strcmp(argv[i], "--no-audio")) host::setAudioEnabled(false);
        else if (!std::strcmp(argv[i], "--dump-frame") && i + 1 < argc)
            host::enableFrameDump(unsigned(std::strtoul(argv[++i], nullptr, 0)), "gpu-dump");
        else if (!std::strcmp(argv[i], "--press") && i + 1 < argc) {
            if (!host::addScriptedPresses(argv[++i])) {
                std::fprintf(stderr, "bad --press list: %s\n", argv[i]);
                return 1;
            }
        } else if (!std::strcmp(argv[i], "--screenshot-every") && i + 1 < argc)
            host::setScreenshotEvery(std::strtoull(argv[++i], nullptr, 0));
        else if (!std::strcmp(argv[i], "--screenshot") && i + 1 < argc)
            host::setScreenshot(std::strtoull(argv[++i], nullptr, 0), "screenshot.ppm");
        else if (!std::strcmp(argv[i], "--no-gpu")) gpu = false;
        else if (!std::strcmp(argv[i], "--compute-only")) computeOnly = true;
        else if (!std::strcmp(argv[i], "--trace-files")) host::process().traceFiles = true;
        else if (!std::strcmp(argv[i], "--vblank") && i + 1 < argc) host::setVblankRate(std::atof(argv[++i]));
        else if (!std::strcmp(argv[i], "--fps-cap") && i + 1 < argc) fpsCap = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--list-unimplemented")) listUnimplemented = true;
        else if (!std::strcmp(argv[i], "--log-limit") && i + 1 < argc)
            host::hleOptions().logLimitPerImport = std::strtoull(argv[++i], nullptr, 0);
        else if (!std::strcmp(argv[i], "--exec") && i + 1 < argc) execPath = argv[++i];
        else if (!std::strcmp(argv[i], "--exec-arg") && i + 1 < argc) execArgs.push_back(argv[++i]);
        else if (argv[i][0] != '-' && gameDir.empty()) gameDir = argv[i];
        else return usage();
    }
    if (nidPath.empty()) return usage();
    if (gameDir.empty()) {
        gameDir = host::findGameDir(".");
        if (gameDir.empty()) {
            std::fprintf(stderr, "error: game not found: put the dump (the folder with eboot.bin) in %s/%s\n",
                         fs::current_path().string().c_str(), host::kGameFolder);
            return 1;
        }
        std::fprintf(stderr, "[host] game: %s\n", gameDir.c_str());
    }

#ifdef _WIN32
    // DLSS's Vulkan extension sets up CUDA, which needs address space the guest's reservation (at
    // the first module load) would take: make the device first (gpu/renderer.h prepareVulkan).
    // Whatever upscaler is chosen: the device is made with Streamline's additions either way (the
    // F11 menu can switch to DLSS in game), and made after the reservation they crash (#111).
    if (gpu && host::render::upscale::builtIn(host::Upscaler::Dlss)) {
        // The guest's thread pointer needs one of the TEB's 64 inline TLS slots: take it before
        // the driver's DLLs take theirs.
        host::guestThreadPointerSlot();
        host::render::prepareVulkan();
    }
#endif

    std::string error;
    ps4elf::NidDb nids;
    if (!nids.load(nidPath, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    // --exec: another executable of the game (a SEGA AGES minigame), whose code the eboot's
    // patches below know nothing of. Going back to /app0/eboot.bin is the game itself again.
    std::string mainRel = "eboot.bin"; // in the game folder
    if (!execPath.empty()) {
        if (execPath.rfind("/app0/", 0) != 0) {
            std::fprintf(stderr, "error: --exec %s is not in /app0\n", execPath.c_str());
            return 1;
        }
        mainRel = fs::path(execPath.substr(6)).lexically_normal().generic_string();
        if (mainRel.empty() || mainRel.rfind("..", 0) == 0) {
            std::fprintf(stderr, "error: --exec %s is outside the game folder\n", execPath.c_str());
            return 1;
        }
    }
    const bool isGame = mainRel == "eboot.bin";
    if (!isGame) std::fprintf(stderr, "[host] running %s instead of eboot.bin\n", execPath.c_str());

    // The executable comes first: it gets TLS module id 1, as on the console.
    std::vector<std::unique_ptr<host::Module>> owned;
    std::vector<fs::path> paths{fs::path(gameDir) / mainRel};
    for (const char* prx : {"libc.prx", "libSceFios2.prx"}) {
        const fs::path p = fs::path(gameDir) / "sce_module" / prx;
        if (fs::exists(p)) paths.push_back(p);
    }
    for (const auto& p : paths) {
        auto m = host::Module::load(p.string(), &error);
        if (!m) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        std::fprintf(stderr, "[host] loaded %-16s at %p (0x%zx bytes)\n", m->name().c_str(),
                     static_cast<void*>(m->base()), m->size());
        owned.push_back(std::move(m));
    }
    std::vector<host::Module*> modules;
    for (auto& m : owned) modules.push_back(m.get());

    host::process().main = modules[0];
    host::process().eboot = isGame ? modules[0] : nullptr;
#ifndef LPN_VERSION
#define LPN_VERSION "dev"
#endif
    std::fprintf(stderr, "[host] Lost Paradise %s\n", LPN_VERSION);
    host::process().gameDir = fs::absolute(gameDir).string();
    host::process().dataDir = fs::absolute(dataDir).string();
    host::process().titleId = host::gameTitleId(gameDir);
    if (!modsDir.empty()) host::loadMods(fs::absolute(modsDir).lexically_normal().string());
    host::prepareSaveFolder();
    if (!host::checkCpu()) return 1;
    for (auto* m : modules) host::scanMissingInstructions(*m); // before the code patches below
    host::installCrashHandler();
    host::registerBuiltinHle();
    host::layoutStaticTls(modules);

    // F11 menu settings (lpn-display.ini): the render resolution has to be in place before the
    // game starts, the window mode before the window opens. --fps-cap wins over the menu's cap.
    host::loadDisplaySettings();
    host::setFpsCap(fpsCap >= 0 ? fpsCap : host::displaySettings().fps);
    // The eboot's own code: patched only when it is the eboot that runs.
    if (isGame) {
        if (host::prepareFrameClock(*modules[0])) host::setFrameClock(int(fpsCap >= 0 ? fpsCap : host::displaySettings().fps));
        host::patchInputHistory(*modules[0]);
        host::patchTitleStart(*modules[0]);
        if (host::patchTitleMenu(*modules[0])) host::patchPauseMenu(*modules[0]);
        {
            uint32_t w, h; // with the Aspect Ratio's width
            host::renderSize(host::displaySettings(), &w, &h);
            // An upscaler below Native draws the scene smaller (one this build has).
            const host::DisplaySettings& ds = host::displaySettings();
            const double upscale = host::render::upscale::builtIn(ds.upscaler) ? host::upscaleRatio(ds) : 1.0;
            // Render Scale: only without an upscaler (one this build has), which sets the scene's size itself.
            const double gameScale = upscale > 1.0 || host::render::upscale::builtIn(ds.upscaler) ? 1.0 : 100.0 / ds.renderScale;
            host::patchRenderResolution(*modules[0], w, h, upscale, gameScale);
        }
        host::patchShadowMaps(*modules[0], host::kShadowMapSizes[int(host::displaySettings().shadowQuality)]);
        host::patchDrawDistance(*modules[0], int(host::displaySettings().drawDistance));
        host::patchCrowdLod(*modules[0], host::kLodScales[std::clamp(host::displaySettings().lodScale, 0, host::kLodScaleChoices - 1)]);
        host::patchCrowdSize(*modules[0], host::kCrowdSizes[int(host::displaySettings().geometryQuality)]);
        host::patchDrawSites(*modules[0]);
        host::native::installEngineCapture(*modules[0]);
    }

    const host::ThreadPointerSlot tpSlot = host::guestThreadPointerSlot();
    for (auto* m : modules) {
        const size_t n = m->patchThreadPointerReads(tpSlot.segment, tpSlot.disp);
        std::fprintf(stderr, "[host] %s: %zu thread pointer reads redirected\n", m->name().c_str(), n);
    }

    host::LinkStats stats;
    if (!host::linkModules(modules, nids, &stats, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::fprintf(stderr,
                 "[host] %zu relocations applied; imports: %zu to game modules, %zu to HLE, "
                 "%zu unimplemented\n",
                 stats.relocations, stats.toModules, stats.toHle, stats.unimplemented);
    if (listUnimplemented) {
        std::sort(stats.unimplementedNames.begin(), stats.unimplementedNames.end());
        for (const auto& n : stats.unimplementedNames) std::printf("%s\n", n.c_str());
        return 0;
    }

    for (auto* m : modules) host::patchMissingInstructions(*m);
    for (auto* m : modules)
        if (!m->protect(&error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    host::createGuestTls();
    if (headless) host::setAudioEnabled(false);
    host::startPresenter(headless);
    // The game's shader names, which the native renderer finds its passes by (host/native).
    if (gpu && isGame) host::native::indexShaderNames(host::process().gameDir);
    host::mem_report::now("before the renderer");
    if (gpu) host::render::startRenderer(computeOnly);
    std::atexit(host::printUnimplementedSummary);
    host::registerGuestThread("main");
    // A minigame that shows nothing (issue #207): log where its threads are.
    if (!isGame) host::startStallReport(8);

    // Start the bundled libraries the way the PS4 loader does: module_start(0, nullptr).
    for (size_t i = 1; i < modules.size(); ++i) {
        std::fprintf(stderr, "[host] starting %s\n", modules[i]->name().c_str());
        auto start = reinterpret_cast<int (LPN_GUEST*)(size_t, const void*, void*)>(modules[i]->entry());
        const int r = start(0, nullptr, nullptr);
        std::fprintf(stderr, "[host] %s module_start returned %d\n", modules[i]->name().c_str(), r);
    }

    std::fprintf(stderr, "[host] entering eboot at %s+0x%llx\n", modules[0]->name().c_str(),
                 (unsigned long long)(modules[0]->entry() - uint64_t(modules[0]->base())));
    // The entry's argument: argc (8 bytes with padding), then argv, null-terminated.
    static std::vector<std::string> guestArgv;
    guestArgv.push_back(isGame ? "eboot.bin" : execPath);
    guestArgv.insert(guestArgv.end(), execArgs.begin(), execArgs.end());
    static std::vector<uint64_t> params;
    params.push_back(guestArgv.size());
    for (const std::string& a : guestArgv) params.push_back(reinterpret_cast<uint64_t>(a.c_str()));
    params.push_back(0);
    params.push_back(0);
    auto entry = reinterpret_cast<void (LPN_GUEST*)(void*, void (LPN_GUEST*)())>(modules[0]->entry());
    entry(params.data(), reinterpret_cast<void (LPN_GUEST*)()>(host::guestEntry<&onGuestExit>()));
    std::fprintf(stderr, "[host] eboot entry returned\n");
    return 0;
}
