// sceSystemServiceLoadExec: the game replaces itself with another executable of its own, such
// as the SEGA AGES minigames (/app0/data/minigame/segaages/ps4/*/sa_*_ps4.elf), which in turn
// load /app0/eboot.bin to go back (issue #207). The console starts a fresh process for it, and
// so does the host: lpn-host runs again with the same options plus --exec <path> and one
// --exec-arg per argument (exec on Linux; a new process on Windows, then this one leaves).
#pragma once

#include <string>
#include <vector>

namespace host {

// lpn-host's own command line, for loadExec to run it again. Call first thing in main.
void rememberCommandLine(int argc, char** argv);

// Runs lpn-host again on guestPath (an /app0 path) with args as the guest's argv[1..].
// Returns only if that fails, with the reason logged.
void loadExec(const std::string& guestPath, const std::vector<std::string>& args);

} // namespace host
