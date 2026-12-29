// When the game stops presenting frames, logs where each of its threads is (debugging hangs
// that only happen on a user's machine, such as issue #207's minigames on Windows).
#pragma once

namespace host {

// Called on each thread that runs game code, before it does.
void registerGuestThread(const char* name);
// Starts the watcher: after `seconds` without a new frame it logs every registered thread's
// instruction pointer and the game code on its stack, a few times at most;
// also once 30 s in. Windows only for now.
void startStallReport(int seconds);

} // namespace host
