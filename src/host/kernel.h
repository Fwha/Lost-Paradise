// Shared state and conventions for the libkernel HLE (hle_kernel/memory/pthread/file.cpp).
#pragma once

#include "host/guest_abi.h"

#include <cstdint>
#include <string>

namespace host {

class Module;

struct Process {
    // The game's eboot.bin, which the eboot-specific code patches and reads: nullptr while
    // another executable of the game runs instead (--exec, a SEGA AGES minigame: load_exec.h).
    Module* eboot = nullptr;
    Module* main = nullptr; // the executable running: the eboot, or the --exec one
    std::string gameDir; // /app0
    std::string dataDir; // host folder for /download0, /savedata0, /temp0
    std::string titleId; // the dump's (e.g. CUSA12776): saves go in <dataDir>/savedata/<titleId>
    std::string saveDir; // folder /savedata0 points at while save data is mounted
    bool traceFiles = false;
};
Process& process();

// PS4 errno values follow FreeBSD, which differ from Linux for several codes.
int toPs4Errno(int linuxErrno);

// libkernel's sce* functions return 0x80020000 | errno on failure.
constexpr int32_t kSceKernelError = int32_t(0x80020000);
inline int32_t sceError(int ps4Errno) { return kSceKernelError | ps4Errno; }
inline int32_t sceErrorFromHost(int linuxErrno) { return sceError(toPs4Errno(linuxErrno)); }

// The guest's errno, as returned by libkernel's __error().
int* guestErrno();

// Nanoseconds since start on the game's process clock (sceKernelGetProcessTime*, pad
// timestamps). LPN_TIME_SCALE=<f> runs it f times as fast as real time: a test knob that sets
// the game's frame time apart from the frame rate (0.5 at 60 fps steps 1/120 s a frame).
uint64_t gameClockNs();
double gameTimeScale();

namespace ps4errno {
constexpr int kEPERM = 1, kENOENT = 2, kESRCH = 3, kEINTR = 4, kEIO = 5, kEBADF = 9, kEDEADLK = 11, kENOMEM = 12,
              kEACCES = 13, kEFAULT = 14, kEBUSY = 16, kEEXIST = 17, kEINVAL = 22, kEAGAIN = 35, kETIMEDOUT = 60,
              kENAMETOOLONG = 63, kENOTEMPTY = 66, kENOSYS = 78;
}

// Register the HLE functions of each libkernel area.
void registerKernelHle();
void registerMemoryHle();
void registerPthreadHle();
void registerFileHle();
// Mods (common/mods.h, mod_files.cpp). loadMods reads the mods folder before the game starts.
void loadMods(const std::string& modsDir);
// The host file a mod gives rel, a path in the game folder ("/data/2dpar/sprite_e.par"): its
// replacement, or a copy of the archive with the mods' changes in it; else empty.
std::string modFile(const std::string& rel);
// modFile(rel), else the game's own file.
std::string gameFile(const std::string& rel);
void registerGnmHle();
void registerServicesHle();

} // namespace host

// Registration helper: HLE("libkernel", sceKernelFoo) binds the symbol of that name.
#define HLE(lib, fn) ::host::registerHle(lib, #fn, ::host::guestEntry<&fn>())
// For PS4 names that clash with the host's libc (mmap, _write, ...).
#define HLE_NAMED(lib, name, fn) ::host::registerHle(lib, name, ::host::guestEntry<&fn>())
