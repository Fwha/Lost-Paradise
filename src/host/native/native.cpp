#include "host/native/native.h"

#include <algorithm>
#include <atomic>
#include <cstdio>

namespace host::native {

Pass* aaPass();     // aa.cpp
Pass* shadowPass(); // shadow.cpp
Pass* prepassPass(); // prepass.cpp
Pass* materialPass(); // material.cpp
Pass* characterPass(); // character.cpp
Pass* particlePass(); // particle.cpp
Pass* postPass(); // post.cpp

namespace {

Pass* const* all() {
    static Pass* const list[] = {aaPass(), shadowPass(), prepassPass(), materialPass(), characterPass(), particlePass(), postPass()};
    return list;
}
constexpr size_t kPasses = 7;

std::atomic<uint64_t> gNativeDraws{0}, gFrames{0};
// Every pass's Declines (the passes are never destroyed).
std::mutex gDeclinesMutex;
std::vector<Declines*>& allDeclines() {
    static std::vector<Declines*> v;
    return v;
}

} // namespace

std::span<Pass* const> passes() { return {all(), kPasses}; }

Declines::Declines(const char* pass, const char* (*shader)(int), size_t perRole)
    : pass_(pass), shader_(shader), perRole_(perRole) {
    std::lock_guard lock(gDeclinesMutex);
    allDeclines().push_back(this);
}

bool Declines::note(int role, const char* why) {
    std::lock_guard lock(m_);
    auto& reasons = roles_[role].reasons;
    auto it = reasons.find(why);
    if (it == reasons.end()) {
        it = reasons.emplace(why, 0).first;
        if (reasons.size() <= perRole_)
            std::fprintf(stderr, "[native] %s: a %s draw left to the translated renderer (%s)\n", pass_, shader_(role), why);
    }
    ++it->second;
    return false;
}

void countNativeDraw() { gNativeDraws.fetch_add(1, std::memory_order_relaxed); }
void countFrame() { gFrames.fetch_add(1, std::memory_order_relaxed); }

void logFallbacks() {
    struct Reason {
        uint64_t draws;
        std::string text;
    };
    std::vector<Reason> top;
    uint64_t left = 0;
    {
        std::lock_guard lock(gDeclinesMutex);
        for (Declines* d : allDeclines()) {
            std::lock_guard own(d->m_);
            for (auto& [role, r] : d->roles_)
                for (auto& [why, n] : r.reasons) {
                    if (!n) continue;
                    left += n;
                    top.push_back({n, std::string(d->pass_) + " " + d->shader_(role) + " (" + why + ")"});
                    n = 0;
                }
        }
    }
    const uint64_t drawn = gNativeDraws.exchange(0), frames = gFrames.exchange(0);
    if (!frames || !(drawn + left)) return;
    std::sort(top.begin(), top.end(), [](const Reason& a, const Reason& b) { return a.draws > b.draws; });
    const double f = double(frames);
    std::string line;
    char b[64];
    for (size_t i = 0; i < top.size() && i < 6; ++i) {
        std::snprintf(b, sizeof b, "%s%.1f ", i ? ", " : ": ", double(top[i].draws) / f);
        line += b + top[i].text;
    }
    std::fprintf(stderr, "[native] draws a frame over %llu frames: %.0f native, %.1f left to the translated renderer%s\n",
                 (unsigned long long)frames, double(drawn) / f, double(left) / f, line.c_str());
}

void swizzle(const Target& t, int32_t out[4]) {
    // As gcn/translator.cpp's export: by components (0 to 4) and COMP_SWAP.
    static const char* const kSwizzle[5][4] = {{"xyzw", "xyzw", "xyzw", "xyzw"},
                                               {"xxxx", "yyyy", "zzzz", "wwww"},
                                               {"xyzw", "xwzw", "yxzw", "wxzw"},
                                               {"xyzw", "xywz", "zyxw", "wyxz"},
                                               {"xyzw", "zyxw", "wzyx", "wxyz"}};
    const char* s = kSwizzle[t.comps > 4 ? 4 : t.comps][t.swap & 3];
    for (int i = 0; i < 4; ++i) out[i] = s[i] == 'w' ? 3 : s[i] - 'x';
}

Claim claim(const std::string& psName) {
    for (Pass* p : passes())
        if (const int role = p->claims(psName)) return {p, role};
    return {};
}

// gl_VertexIndex 0, 1, 2: a triangle over the whole viewport.
const char* const kFullscreenVs = R"(#version 450
void main() {
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

} // namespace host::native
