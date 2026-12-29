#include "host/stall_report.h"

#include "host/linker.h"
#include "host/module.h"
#include "host/profile.h"
#include "host/videoout.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace host {

namespace {

#ifdef _WIN32
struct GuestThread {
    std::string name;
    DWORD tid;
    HANDLE handle;
};
std::mutex gThreadsMutex;
std::vector<GuestThread> gThreads;

std::string describe(uint64_t a) {
    char cell[160];
    if (Module* m = findModule(a)) {
        std::string name = m->name();
        if (const size_t dot = name.find('.'); dot != std::string::npos) name.resize(dot);
        std::snprintf(cell, sizeof cell, "%s+0x%llx", name.c_str(), (unsigned long long)(a - uint64_t(m->base())));
        return cell;
    }
    HMODULE mod = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(a), &mod) && mod) {
        char path[MAX_PATH] = {};
        GetModuleFileNameA(mod, path, MAX_PATH);
        const char* base = path;
        for (const char* p = path; *p; ++p)
            if (*p == '\\' || *p == '/') base = p + 1;
        std::snprintf(cell, sizeof cell, "%s+0x%llx", base, (unsigned long long)(a - uint64_t(uintptr_t(mod))));
        return cell;
    }
    std::snprintf(cell, sizeof cell, "0x%llx", (unsigned long long)a);
    return cell;
}

void report(int n) {
    struct Sample {
        uint64_t rip = 0, rsp = 0;
        uint64_t cpuMs = 0;
        bool ok = false;
        uint64_t stack[1024];
        size_t words = 0;
    };
    std::lock_guard lock(gThreadsMutex);
    std::fprintf(stderr, "[stall] flip %llu: where the game's %zu threads are (report %d)\n",
                 (unsigned long long)flipCount(), gThreads.size(), n);
    static Sample s; // big; only this thread uses it
    for (const auto& t : gThreads) {
        s = Sample{};
        FILETIME c, e, k, u;
        if (GetThreadTimes(t.handle, &c, &e, &k, &u)) {
            DWORD code = 0;
            if (GetExitCodeThread(t.handle, &code) && code != STILL_ACTIVE) continue;
            const uint64_t ticks = (uint64_t(k.dwHighDateTime) << 32 | k.dwLowDateTime) +
                                   (uint64_t(u.dwHighDateTime) << 32 | u.dwLowDateTime);
            s.cpuMs = ticks / 10000;
        }
        if (SuspendThread(t.handle) != DWORD(-1)) {
            CONTEXT ctx{};
            ctx.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
            if (GetThreadContext(t.handle, &ctx)) {
                s.ok = true, s.rip = ctx.Rip, s.rsp = ctx.Rsp;
                SIZE_T got = 0;
                // Up to the end of the stack's committed pages: read in page-sized pieces.
                for (size_t off = 0; off < sizeof s.stack; off += 512) {
                    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(s.rsp + off),
                                           reinterpret_cast<char*>(s.stack) + off, 512, &got) || got != 512)
                        break;
                    s.words = (off + 512) / 8;
                }
            }
            ResumeThread(t.handle);
        }
        if (!s.ok) {
            std::fprintf(stderr, "[stall]   %s (%lu): not readable\n", t.name.c_str(), t.tid);
            continue;
        }
        std::string line = describe(s.rip);
        int found = 0;
        for (size_t i = 0; i < s.words && found < 6; ++i)
            if (findModule(s.stack[i])) line += (found++ ? " < " : "  called from ") + describe(s.stack[i]);
        std::fprintf(stderr, "[stall]   %s (%lu, cpu %llu ms): at %s\n", t.name.c_str(), t.tid,
                     (unsigned long long)s.cpuMs, line.c_str());
    }
}
#endif

} // namespace

void registerGuestThread(const char* name) {
#ifdef _WIN32
    HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                          GetCurrentThreadId());
    if (!h) return;
    std::lock_guard lock(gThreadsMutex);
    gThreads.push_back({name ? name : "", GetCurrentThreadId(), h});
#else
    (void)name;
#endif
}

void startStallReport(int seconds) {
#ifdef _WIN32
    std::thread([seconds] {
        profile::nameThread("lpn-stall");
        uint64_t last = flipCount();
        auto since = std::chrono::steady_clock::now();
        const auto start = since;
        int reports = 0;
        bool timed = false;
        while (reports < 3) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const uint64_t now = flipCount();
            // One report 30 s in whatever happens: a game stuck with frames still coming shows too.
            if (!timed && std::chrono::steady_clock::now() - start >= std::chrono::seconds(30)) {
                timed = true;
                report(++reports);
                continue;
            }
            if (now != last) {
                last = now, since = std::chrono::steady_clock::now();
                continue;
            }
            if (std::chrono::steady_clock::now() - since < std::chrono::seconds(seconds)) continue;
            report(++reports);
            since = std::chrono::steady_clock::now(); // the next report after as long again
        }
    }).detach();
#else
    (void)seconds;
#endif
}

} // namespace host
