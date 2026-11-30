#pragma once

// LPN_PROFILE=1: once-a-second reports while playing, to find where and why the fps drops.
// Every line carries t=<seconds since start>; F10 writes a [mark] line at the moment it is
// pressed, so a drop seen on screen can be found in the log.
#include <atomic>
#include <cstdint>
#include <chrono>

namespace host::profile {

// Game file and decompression work, reported once a second as [io] t=... lines.
struct IoCounters {
    std::atomic<uint64_t> opens{0}, reads{0}, bytes{0}, readNs{0}, inflates{0}, inflateNs{0};
};
IoCounters& io();

bool on();

// HLE wait durations on the start() thread (guest main). EOP means graphics
// equeue waits; direct guest label polling is not observable at these hooks.
struct FrameCounters {
    std::atomic<uint64_t> flipNs{0}, eopNs{0}, otherEqNs{0}, semaNs{0};
    std::atomic<uint64_t> guardNs{0}, early{0}, strict{0};
    std::atomic<uint64_t> inFlight{0}, highWater{0};
};
FrameCounters& frames();
bool mainThread();
struct MainWait {
    std::atomic<uint64_t>* counter;
    std::chrono::steady_clock::time_point start{};
    explicit MainWait(std::atomic<uint64_t>& c) : counter(on() && mainThread() ? &c : nullptr) {
        if (counter) start = std::chrono::steady_clock::now();
    }
    ~MainWait() {
        if (counter) counter->fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
    }
};
double seconds(); // since the host started
void nameThread(const char* name); // shown in the [cpu] lines; 15 characters at most
void lowerThreadPriority(); // the calling thread yields to the game's (background work)
// Keeps the calling thread (and threads it starts) off the core set aside for the recorder
// (see nameThread); every thread but the recorder starts so, from main.
void avoidRecorderCore();
void mark(); // F10
void start(); // the [cpu] sampler (CPU use of each thread) and the [wait] sampler, once a second

} // namespace host::profile
