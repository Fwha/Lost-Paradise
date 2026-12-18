#pragma once

// [mem] lines: where the process's memory goes, every 30 seconds (and on F10), so RAM use can
// be cut where it counts (issue #194). Always on: one walk of the process's mappings each time.
namespace host::mem_report {

void start(); // the reporting thread
void now(const char* why = nullptr); // one report from the calling thread, tagged with why

} // namespace host::mem_report
