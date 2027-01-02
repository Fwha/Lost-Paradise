// See mem_report.h. Each report splits the process's memory into:
//   game      - the guest range (8 GiB to 1 TiB): what the PS4 game allocated itself, direct
//               memory (its 5 GB budget) apart from the rest (modules, flexible memory, stacks)
//   heap      - the host's own private memory outside it: the renderer's caches and queues,
//               the shader and analysis caches, and the GPU driver's own allocations
//   gpu       - mappings of the GPU device (driver buffers the CPU can see)
//   files     - executables, libraries and other mapped files
// On Linux the sizes are resident (what the system monitor shows), on Windows committed.
#include "host/mem_report.h"

#include "host/gpu/renderer.h"
#include "host/native/native.h"
#include "host/profile.h"

#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <malloc.h>
#endif

namespace host {
uint64_t directMemoryAllocated(); // hle_memory.cpp
}

namespace host::mem_report {

namespace {

constexpr uint64_t kGuestStart = 0x200000000ull, kGuestEnd = 0x10000000000ull; // memory.cpp

struct Split {
    uint64_t direct = 0, guest = 0, heap = 0, gpu = 0, files = 0;
    uint64_t combined = 0, large = 0; // Windows, within heap: see measure()
    uint64_t total() const { return direct + guest + heap + gpu + files; }
};

double gb(uint64_t b) { return double(b) / double(1ull << 30); }

#ifdef _WIN32
// What of the heap is the GPU driver's shows by two signs no lock or heap walk is needed for:
// write-combined pages (memory the GPU reads), and allocations of 16 MB or more (the host's own
// containers rarely get there, video memory blocks and their system copies do).
constexpr uint64_t kLargeAllocation = 16ull << 20;

bool measure(Split& s) {
    MEMORY_BASIC_INFORMATION mbi;
    void* allocation = nullptr; // the one the regions walked belong to, and its committed heap bytes
    uint64_t committed = 0;
    auto endAllocation = [&] {
        if (committed >= kLargeAllocation) s.large += committed;
        committed = 0;
    };
    for (uint8_t* p = nullptr; VirtualQuery(p, &mbi, sizeof mbi) == sizeof mbi;) {
        const uint64_t a = uint64_t(mbi.BaseAddress), n = mbi.RegionSize;
        if (mbi.State == MEM_COMMIT) {
            const bool guest = a >= kGuestStart && a < kGuestEnd;
            if (guest) (mbi.Type == MEM_MAPPED ? s.direct : s.guest) += n;
            else if (mbi.Type == MEM_IMAGE) s.files += n;
            else if (mbi.Type == MEM_MAPPED) s.gpu += n; // sections: mostly driver-shared memory
            else {
                if (mbi.AllocationBase != allocation) endAllocation(), allocation = mbi.AllocationBase;
                committed += n;
                s.heap += n;
                if (mbi.Protect & PAGE_WRITECOMBINE) s.combined += n;
            }
        }
        const uint64_t next = a + n;
        if (next <= uint64_t(p)) break;
        p = reinterpret_cast<uint8_t*>(next);
    }
    endAllocation();
    return true;
}
#else
bool measure(Split& s) {
    FILE* f = std::fopen("/proc/self/smaps", "r");
    if (!f) return false;
    char line[512];
    enum { Direct, Guest, Heap, Gpu, Files } kind = Heap;
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {};
        int path = 0;
        // "lo-hi perms offset dev inode   path": a mapping's header line
        if (std::sscanf(line, "%llx-%llx %7s %*s %*s %*s %n", &lo, &hi, perms, &path) >= 3 && path > 0 &&
            std::strchr(line, '-') < std::strchr(line, ' ')) {
            const char* name = line + path;
            const bool anon = !*name || *name == '\n' || *name == '[';
            if (lo >= kGuestStart && lo < kGuestEnd) kind = anon ? Guest : Direct; // direct memory: the memfd
            else if (std::strstr(name, "/dev/dri") || std::strstr(name, "/dev/nvidia") || std::strstr(name, "/dev/kfd"))
                kind = Gpu;
            else if (anon || std::strstr(name, "memfd:")) kind = Heap;
            else kind = Files;
            continue;
        }
        unsigned long long kb = 0;
        if (std::sscanf(line, "Rss: %llu kB", &kb) == 1) {
            const uint64_t b = uint64_t(kb) << 10;
            switch (kind) {
            case Direct: s.direct += b; break;
            case Guest: s.guest += b; break;
            case Heap: s.heap += b; break;
            case Gpu: s.gpu += b; break;
            case Files: s.files += b; break;
            }
        }
    }
    std::fclose(f);
    return true;
}
#endif

std::mutex gMutex;

} // namespace

void now(const char* why) {
    std::lock_guard lock(gMutex);
    Split s;
    if (!measure(s)) return;
    char extra[256] = "";
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof pmc))
        std::snprintf(extra, sizeof extra, "; working set %.2f GB, private %.2f GB (in the heap: %.2f GB write-combined, %.2f GB in allocations of 16 MB or more)",
                      gb(pmc.WorkingSetSize), gb(pmc.PrivateUsage), gb(s.combined), gb(s.large));
#else
    const struct mallinfo2 mi = mallinfo2();
    std::snprintf(extra, sizeof extra, "; malloc %.2f GB in use, %.2f GB free in its pools", gb(mi.uordblks + mi.hblkhd), gb(mi.fordblks));
#endif
    render::MemoryCounters rc;
    render::memoryCounters(rc);
    std::fprintf(stderr,
                 "[mem] t=%.0f%s%s%s %.2f GB: game %.2f GB (direct %.2f of %.2f GB allocated, other %.2f), heap %.2f GB, gpu "
                 "%.2f GB, files %.2f GB%s; analysis page copies %.2f GB (in the heap); %llu shader programs kept by the "
                 "analysis; images %.2f GB, vram buffers %.2f GB (in video memory); %.2f GB of the game's imported\n",
                 profile::seconds(), why ? " (" : "", why ? why : "", why ? ")" : "", gb(s.total()), gb(s.direct + s.guest), gb(s.direct), gb(directMemoryAllocated()), gb(s.guest),
                 gb(s.heap), gb(s.gpu), gb(s.files), extra, gb(rc.analysisPages), (unsigned long long)rc.programs, gb(rc.images),
                 gb(rc.vramBuffers), gb(rc.imported));
}

void start() {
    std::thread([] {
        profile::nameThread("lpn-mem");
        profile::lowerThreadPriority();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(30));
            now();
            native::logFallbacks();
        }
    }).detach();
}

} // namespace host::mem_report
