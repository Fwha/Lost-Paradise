// See load_exec.h.
#include "host/load_exec.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <iterator>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

namespace host {

namespace {

std::vector<std::string> gArgs; // argv[1..], as given

#ifdef _WIN32
std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}

// One argument as CommandLineToArgvW reads it back.
void appendQuoted(std::wstring& cmd, const std::wstring& a) {
    if (!cmd.empty()) cmd += L' ';
    if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        cmd += a;
        return;
    }
    cmd += L'"';
    for (size_t i = 0;; ++i) {
        size_t slashes = 0;
        while (i < a.size() && a[i] == L'\\') ++i, ++slashes;
        if (i == a.size()) {
            cmd.append(slashes * 2, L'\\');
            break;
        }
        if (a[i] == L'"') cmd.append(slashes * 2 + 1, L'\\'), cmd += L'"';
        else cmd.append(slashes, L'\\'), cmd += a[i];
    }
    cmd += L'"';
}
#else
// The options that name the executable: the new run's own replace them.
bool isExecOption(const char* a) { return !std::strcmp(a, "--exec") || !std::strcmp(a, "--exec-arg"); }
#endif

} // namespace

void rememberCommandLine(int argc, char** argv) { gArgs.assign(argv + 1, argv + argc); }

void loadExec(const std::string& guestPath, const std::vector<std::string>& args) {
    std::fprintf(stderr, "[system] game loads %s", guestPath.c_str());
    for (const std::string& a : args) std::fprintf(stderr, " \"%s\"", a.c_str());
    std::fprintf(stderr, ": starting lpn-host again on it\n");
    std::fflush(stdout);
    std::fflush(stderr);
#ifdef _WIN32
    // The narrow argv may have lost characters outside the code page (a game folder's name):
    // the wide command line is the one to repeat.
    int n = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &n);
    wchar_t exe[32768];
    const DWORD len = GetModuleFileNameW(nullptr, exe, DWORD(std::size(exe)));
    if (!wargv || !len || len >= std::size(exe)) {
        std::fprintf(stderr, "[system] cannot read lpn-host's command line (error %lu)\n", GetLastError());
        return;
    }
    std::wstring cmd;
    appendQuoted(cmd, exe);
    for (int i = 1; i < n; ++i) {
        if (!wcscmp(wargv[i], L"--exec") || !wcscmp(wargv[i], L"--exec-arg")) {
            ++i; // and its value
            continue;
        }
        appendQuoted(cmd, wargv[i]);
    }
    LocalFree(wargv);
    appendQuoted(cmd, L"--exec");
    appendQuoted(cmd, widen(guestPath));
    for (const std::string& a : args) appendQuoted(cmd, L"--exec-arg"), appendQuoted(cmd, widen(a));
    // The same play.log (the launcher made its handle inheritable) and no console window.
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "[system] cannot start lpn-host again (error %lu)\n", GetLastError());
        return;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    std::_Exit(0); // the new process takes over, as the launcher hands over to lpn-host
#else
    std::vector<std::string> all{"lpn-host"};
    for (size_t i = 0; i < gArgs.size(); ++i) {
        if (isExecOption(gArgs[i].c_str())) {
            ++i;
            continue;
        }
        all.push_back(gArgs[i]);
    }
    all.push_back("--exec");
    all.push_back(guestPath);
    for (const std::string& a : args) all.push_back("--exec-arg"), all.push_back(a);
    std::vector<char*> cargs;
    for (std::string& a : all) cargs.push_back(a.data());
    cargs.push_back(nullptr);
    // Same process id, so the AppImage's mount and whoever waits on lpn-host carry on; the
    // working folder, environment and play.log (stderr) carry over.
    execv("/proc/self/exe", cargs.data());
    std::fprintf(stderr, "[system] cannot start lpn-host again: %s\n", std::strerror(errno));
#endif
}

} // namespace host
