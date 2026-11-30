#include "host/native/engine_capture.h"

#include "host/guest_abi.h"
#include "host/hooks.h"
#include "host/module.h"
#include "host/native/draw_origin.h"
#include "host/crash.h"
#include "host/display_settings.h"
#include "host/native/shader_names.h"
#include "host/native/native.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <string>
#include <type_traits>

namespace host::native {

namespace {

constexpr uint32_t kDrawIndex = 0xeac430; // engine drawIndex(ctx, count, first, baseVertex)
constexpr uint32_t kTextSize = 0x2291180;
// The stage shadow casters' drawIndex calls in 0xa51100 (return addresses): the two classes'
// intermediate and final flushes.
constexpr uint32_t kSites[] = {0xa5177a, 0xa518fe, 0xa51b79, 0xa51d37};
constexpr size_t kMaxQueued = 1 << 16;

using Fn = uint64_t(LPN_GUEST*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
Fn gDrawIndex = nullptr;
uint8_t* gBase = nullptr;
bool gOn = false;
bool gFixedCheck = false;
bool gFeed = false; // LPN_ENGINE_FEED
thread_local uint64_t tFixedContext = 0;

std::mutex gMutex;
std::deque<EngineDraw> gQueue;
bool gShadows = false; // LPN_ENGINE_SHADOWS
// Captures kept: a frame has a few hundred and the renderer is at most a few frames behind the
// game, so an id is drawn long before its slot comes round again (a lost one is logged).
constexpr uint32_t kCasters = 1 << 16;
std::mutex gCasterMutex;
std::vector<EngineCaster> gCasters(kCasters);
std::vector<uint32_t> gCasterIds(kCasters, ~0u);
uint32_t gNextCaster = 0;

// LPN_ENGINE_TIMING: how long the game spends in the stage caster loop (0xa51d90), in its
// per-batch state commit (0xe61ae0 called from 0xa51100) and in drawIndex for those casters,
// logged every 10 s of wall time: what skipping the engine's own state work could save.
bool gTiming = false;
Fn gCasterLoop = nullptr, gCommit = nullptr;
std::atomic<uint64_t> gLoopNs{0}, gCommitNs{0}, gDrawNs{0}, gDrawsCaptured{0}, gDrawsGame{0}, gLoops{0}, gCommits{0};
std::atomic<int64_t> gTimingStart{0};

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void timingReport(int64_t now) {
    int64_t start = gTimingStart.load();
    if (!start) {
        gTimingStart.compare_exchange_strong(start, now);
        return;
    }
    if (now - start < 10'000'000'000ll || !gTimingStart.compare_exchange_strong(start, now)) return;
    const double s = double(now - start) / 1e9;
    const uint64_t loops = gLoops.exchange(0), commits = gCommits.exchange(0);
    const uint64_t captured = gDrawsCaptured.exchange(0), game = gDrawsGame.exchange(0);
    std::fprintf(stderr,
                 "[native] engine timing over %.1f s: caster loop %.2f ms/s (%llu calls), its state commits %.2f ms/s (%llu), "
                 "its drawIndex %.2f ms/s (%llu drawn from captures, %llu by the game)\n",
                 s, double(gLoopNs.exchange(0)) / 1e6 / s, (unsigned long long)loops, double(gCommitNs.exchange(0)) / 1e6 / s,
                 (unsigned long long)commits, double(gDrawNs.exchange(0)) / 1e6 / s, (unsigned long long)captured,
                 (unsigned long long)game);
}

uint64_t casterLoop(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f) {
    const int64_t t = nowNs();
    const uint64_t r = gCasterLoop(a, b, c, d, e, f);
    const int64_t n = nowNs();
    gLoopNs += uint64_t(n - t);
    ++gLoops;
    timingReport(n);
    return r;
}

uint64_t commit(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f) {
    const auto* frame = static_cast<const uint64_t*>(LPN_GUEST_FRAME());
    const uint64_t ret = frame[1] - reinterpret_cast<uint64_t>(gBase);
    if (!gTiming || ret < 0xa51100 || ret >= 0xa51d90) {
        const uint64_t r = gCommit(a, b, c, d, e, f);
        if (gFixedCheck || gFeed) tFixedContext = a;
        return r;
    }
    const int64_t t = nowNs();
    const uint64_t r = gCommit(a, b, c, d, e, f);
    if (gFixedCheck || gFeed) tFixedContext = a;
    gCommitNs += uint64_t(nowNs() - t);
    ++gCommits;
    return r;
}

bool readGuestFloats(uint64_t addr, float* out, size_t n) {
    if (!addr || addr >= (1ull << 40)) return false;
    std::memcpy(out, reinterpret_cast<const void*>(addr), n * 4);
    return true;
}

bool displaySettingsNative() { return displaySettings().nativeRenderer; }

bool readable(uint64_t a) { return a > 0x100000000ull && a < (1ull << 40); }

// What the alpha-tested casters need besides the opaque ones' (Codex's reading of eabdb0 and
// e61ae0): fetch slot 1 through the metadata at S+0x698 (table at +0x10 of 8-byte entries:
// offset/4 in bits 0-7, stream in 8-15, then V# word 3), and the texture through the pixel
// shader's slot table and S+0x8e8.
void readAlphaInputsNow(uint64_t ctx, uint64_t s, EngineDraw& d) {
    const uint64_t f = *reinterpret_cast<const uint64_t*>(s + 0x698);
    if (readable(f)) {
        const uint64_t t = *reinterpret_cast<const uint64_t*>(f + 0x10);
        const uint32_t n = *reinterpret_cast<const uint32_t*>(f + 0x18);
        if (readable(t)) {
            d.attributeCount = std::min<uint32_t>(n, 16);
            std::memcpy(d.attributes, reinterpret_cast<const void*>(t), 8 * d.attributeCount);
        }
        // The coordinates: the one attribute after the position in a two-channel float format
        // (16_16 or 32_32; the table has unused all-zero entries between: Fwha's check runs).
        int found = -1;
        for (uint32_t i = 1; i < d.attributeCount; ++i) {
            const uint32_t w3 = d.attributes[i][1], dfmt = (w3 >> 15) & 0xF, nfmt = (w3 >> 12) & 7;
            if ((dfmt == 5 || dfmt == 11) && nfmt == 7) {
                if (found >= 0) {
                    found = -2; // two of them: not known which
                    break;
                }
                found = int(i);
            }
        }
        if (found >= 0) {
            const uint32_t a = d.attributes[found][0];
            d.uvOffset = (a & 0xFF) * 4, d.uvStream = (a >> 8) & 0xFF;
            d.uvWord3 = d.attributes[found][1];
            // As stored: x and y (the shader reads them raw).
            d.uvKnown = !(a & 0xFF0000) && d.uvStream == 0 && (d.uvWord3 & 0x3F) == (4 | 5 << 3);
        }
    }
    const uint64_t h = *reinterpret_cast<const uint64_t*>(ctx + 0xb8);
    if (!readable(h)) return;
    for (int j = 0; j < 16; ++j) {
        const uint16_t m = *reinterpret_cast<const uint16_t*>(h + 0x1c + 2 * j);
        if (m == 0xFFFF || !(m & 0x8000) || (m & 0x3FFF) != 0) continue;
        const uint64_t p = *reinterpret_cast<const uint64_t*>(s + 0x8e8 + 8 * j);
        if (!readable(p)) return;
        std::memcpy(d.texture, reinterpret_cast<const void*>(p), 32);
        d.textureSlot = j;
        return;
    }
}

// Guarded: a pointer the engine left stale must not crash the game; the inputs are then unknown
// and the game draws the caster itself.
void readAlphaInputs(uint64_t ctx, uint64_t s, EngineDraw& d) {
    struct Args {
        uint64_t ctx, s;
        EngineDraw* d;
    } a{ctx, s, &d};
    if (!guarded([](void* p) {
            auto* k = static_cast<Args*>(p);
            readAlphaInputsNow(k->ctx, k->s, *k->d);
        }, &a)) {
        d.uvKnown = false;
        d.textureSlot = -1;
    }
}

template <typename T> T at(uint64_t a) {
    T v;
    std::memcpy(&v, reinterpret_cast<const void*>(a), sizeof v);
    return v;
}

// rdi: the Gnm context, whose state block is at +0x320 (render-decomp.md); esi: indices, edx:
// first index, ecx: base vertex.

// LPN_ENGINE_PROBE: for the scene's draw-command-list draws (0xea3f40 tail-calls drawIndex, so
// they come back to 0x3700), which shaders the engine state points at, and through which field:
// candidates from docs/engine/draw-state.md (S+0xf0 = the PS object's +0x58, S+0x100 = the VS
// object's +0x38, G+0xc0, G+0xf8, G+0x100) read as Gnm stage registers (PGM_LO, PGM_HI) and as
// code pointers, named by the shader index. Logged every 10 s.
bool gProbe = false;
std::mutex gProbeMutex;
std::map<std::string, uint64_t> gProbeCounts;
std::map<std::string, std::string> gProbeSample;
int64_t gProbeStart = 0;

// Guarded: a candidate field can hold anything (a fault is caught, as renderer.cpp's readGuest does).
// Inside a guardedAll() (one fault guard around a whole capture): reads go straight to memory. A
// fault leaks what the capture had allocated (longjmp skips destructors): rare, and small.
thread_local bool tDirect = false;
template <typename F> bool guardedAll(F&& f) {
    tDirect = true;
    const bool ok = host::guarded([](void* p) { (*static_cast<std::remove_reference_t<F>*>(p))(); }, &f);
    tDirect = false;
    return ok;
}
bool probeRead(uint64_t a, void* d, size_t n) {
    if (!readable(a) || !readable(a + n)) return false;
    if (tDirect) {
        std::memcpy(d, reinterpret_cast<const void*>(a), n);
        return true;
    }
    struct Copy {
        void* dst;
        uint64_t addr;
        size_t size;
    } c{d, a, n};
    return host::guarded([](void* p) {
        auto& c = *static_cast<Copy*>(p);
        std::memcpy(c.dst, reinterpret_cast<const void*>(c.addr), c.size);
    }, &c);
}

// The names a pointer field can lead to: as stage registers (lo << 8 | (hi & 0xff) << 40) and as
// a pointer to code.
std::string probeNames(uint64_t p) {
    uint32_t w[2];
    if (!probeRead(p, w, 8)) return "-";
    std::string out;
    const uint64_t regs = (uint64_t(w[0]) << 8) | (uint64_t(w[1] & 0xff) << 40);
    if (readable(regs)) out += "regs:" + shaderNameAt(regs, probeRead);
    const uint64_t ptr = uint64_t(w[0]) | uint64_t(w[1]) << 32;
    if (readable(ptr)) out += " ptr:" + shaderNameAt(ptr, probeRead);
    out += " self:" + shaderNameAt(p, probeRead);
    return out;
}

void probeScene(uint64_t g) {
    const uint64_t s = at<uint64_t>(g + 0x320);
    std::string key;
    char b[96];
    const std::pair<const char*, uint64_t> fields[] = {{"S+0xf0", at<uint64_t>(s + 0xf0)}, {"S+0x100", at<uint64_t>(s + 0x100)},
                                                       {"G+0xc0", at<uint64_t>(g + 0xc0)}, {"G+0xf8", at<uint64_t>(g + 0xf8)},
                                                       {"G+0x100", at<uint64_t>(g + 0x100)}};
    for (const auto& [name, p] : fields) key += std::string(name) + " " + probeNames(p) + "; ";
    std::snprintf(b, sizeof b, "masks: cb ps 0x%x vs 0x%x, res ps 0x%llx vs 0x%llx", at<uint32_t>(s + 0x190), at<uint32_t>(s + 0x1b0),
                  (unsigned long long)at<uint64_t>(s + 0x180), (unsigned long long)at<uint64_t>(s + 0x1a0));
    const int64_t now = nowNs();
    std::lock_guard lock(gProbeMutex);
    if (++gProbeCounts[key] == 1) gProbeSample[key] = b;
    if (!gProbeStart) gProbeStart = now;
    if (now - gProbeStart < 10'000'000'000ll) return;
    gProbeStart = now;
    std::vector<std::pair<uint64_t, std::string>> v;
    for (const auto& [k, n] : gProbeCounts) v.push_back({n, k});
    std::sort(v.rbegin(), v.rend());
    std::fprintf(stderr, "[native] engine probe: %zu kinds of list draws in 10 s\n", v.size());
    for (size_t i = 0; i < v.size() && i < 25; ++i)
        std::fprintf(stderr, "[native]   %llu x %s(%s)\n", (unsigned long long)v[i].first, v[i].second.c_str(), gProbeSample[v[i].second].c_str());
    gProbeCounts.clear();
}


// LPN_ENGINE_SCENE_CHECK (engine_capture.h, docs/engine/user-data.md).
bool gSceneCheck = false;
bool gPrepass = false; // LPN_ENGINE_PREPASS
bool gPrepassCheck = false; // LPN_ENGINE_PREPASS_CHECK
std::mutex gPrepassMutex;
std::vector<std::shared_ptr<const EnginePrepass>> gPrepasses(1 << 15);
std::vector<uint32_t> gPrepassIds(1 << 15, ~0u);
uint32_t gNextPrepass = 0;
// Striped by ring slot: the analysis workers read the tables (feedRead) as the game publishes.
std::mutex gSceneMutexes[64];
inline std::mutex& sceneMutex(uint32_t slot) { return gSceneMutexes[slot & 63]; }
std::vector<std::shared_ptr<const EngineSceneDraw>> gScenes(kScenes);
std::vector<uint32_t> gSceneIds(kScenes, ~0u);
std::atomic<uint32_t> gNextSceneAtomic{0};
std::atomic<uint64_t> gFeedCaptureNs{0}; // LPN_PROFILE: the game threads' time in the feed's captures

template <typename T> bool rd(uint64_t a, T& v) { return probeRead(a, &v, sizeof v); }

// Read-only half of e9b590/ec2420. The disassembly takes node for a larger key,
// node+8 for a smaller key; edges are signed 48-bit pointers, object offsets signed 16-bit.
uint64_t fixedObject(uint32_t root, uint32_t keyOffset, uint64_t wanted) {
    uint64_t node = at<uint64_t>(reinterpret_cast<uint64_t>(gBase) + 0x26944c0 + root);
    for (unsigned n = 0; readable(node) && n < 128; ++n) {
        const uint64_t object = node + int16_t(at<uint64_t>(node + 8) >> 48);
        if (!readable(object)) return 0;
        const uint64_t key = at<uint64_t>(object + keyOffset);
        if (key == wanted) return object;
        const uint64_t edge = at<uint64_t>(node + (key > wanted ? 0 : 8));
        node = uint64_t(int64_t(edge << 16) >> 16);
    }
    return 0;
}

uint32_t fixedBlend(uint32_t p) {
    if (!(p & 1)) return 0;
    return (0x60000000 | ((p >> 1) & 31) | (((p >> 11) & 7) << 5) | (((p >> 6) & 31) << 8) |
            (((p >> 14) & 31) << 16) | (((p >> 24) & 7) << 21) | (((p >> 19) & 31) << 24)) & 0xffff1fff;
}

uint32_t fixedFloat(float f) {
    uint32_t v;
    std::memcpy(&v, &f, sizeof v);
    return v;
}

// fa4940/f9f670/f9f9a0 strip layout bits in 3..7: f50c90/f50de0 extract
// two-bit fields, then the callers clear (1 << (field+1))-1 at bit 3 or 4.
// A surviving bit proves acceptance; low bits alone require the full layout calculation.
bool fixedAddress(uint32_t base) { return (base & ~0xf8u) != 0; }

void captureFixed(uint64_t g, uint64_t s, EngineFixed& f) {
    using Word = EngineFixed::Word;
    const uint64_t c = tFixedContext;
    tFixedContext = 0; // one observed commit belongs to the next list draw
    if (!readable(c) || at<uint64_t>(c + 0x18) != g) return;
    for (unsigned i = 0; i < 8; ++i) {
        const uint64_t t = at<uint64_t>(s + 8 * i);
        if (!t) {
            f.color[i][4] = {0, true}; // disabled slots inherit their other words
            continue;
        }
        if (!readable(t)) continue;
        uint32_t w[6];
        std::memcpy(w, reinterpret_cast<const void*>(t), sizeof w);
        bool prepared = true;
        if ((w[4] & 0x2000) && at<uint32_t>(t + 0x1c)) {
            const uint32_t aux = at<uint32_t>(t + 0x24);
            if (!aux) {
                // eaa630's temporary descriptor. fa47d0 changes only +0x24;
                // the additional +0x28 slice transformation does not affect these six words.
                w[4] &= ~0x4000u;
                w[5] = (w[5] & 0xfffffc1f) | ((w[5] & 31) << 5);
                w[1] = (w[1] & 0x800fffff) | ((w[1] << 20) & 0x7ff00000);
            } else if ((w[5] & 0x7000) && !fixedAddress(aux)) {
                // fa4bd0 otherwise returns +0x24 unchanged, or a provably nonzero address.
                prepared = false;
            }
        }
        if (!w[0]) f.color[i][4] = {0, true};
        else if (fixedAddress(w[0])) {
            for (unsigned j = 0; j < 6; ++j)
                if (prepared || j == 0 || j == 2 || j == 3) f.color[i][j] = {w[j], true};
            // fa059f-fa05af copies these too. eaa630/fa47d0 leave +0x1c/+0x2c/+0x30
            // unchanged even in the temporary descriptor; disabled slots write only INFO.
            const uint32_t offsets[] = {0x1c, 0x2c, 0x30};
            for (unsigned j = 0; j < 3; ++j) f.colorAux[i][j] = {at<uint32_t>(t + offsets[j]), true};
        }
    }
    const uint64_t d = at<uint64_t>(s + 0x40);
    if (!d) f.depth[0] = f.depth[1] = Word{0, true};
    else if (readable(d)) {
        const uint32_t z = at<uint32_t>(d + 8), stencil = at<uint32_t>(d + 12);
        if (fixedAddress(z) || fixedAddress(stencil)) {
            for (unsigned i = 0; i < 8; ++i) f.depth[i] = {at<uint32_t>(d + 4 * i), true};
            f.htileBase = {at<uint32_t>(d + 0x24), true};
        } else if (!z && !stencil) f.depth[0] = f.depth[1] = Word{0, true};
    }
    f.depthControl = {at<uint32_t>(s + 0x298c) & 0xc07007ff, true};
    f.stencilControl = {at<uint32_t>(s + 0x2990) & 0x00ffffff, true};
    f.blend[0] = {at<uint32_t>(s + 0x2994) & 0xffff1fff, true};
    const uint64_t e = at<uint64_t>(c + 0xe78);
    if (readable(e)) {
        const uint32_t m = (at<uint32_t>(e + 0x18) & 0x00ffff00) |
                           uint8_t(at<uint32_t>(c + 0xe70)) | 0x01000000;
        f.stencilRefMask = f.stencilRefMaskBf = Word{m, true};
    }
    const uint64_t b = fixedObject(0x38d8, 0x10, at<uint64_t>(c + 0x840));
    const uint64_t a = readable(b) ? at<uint64_t>(b + 0x18) : 0;
    if (readable(a)) {
        const uint32_t count = at<uint32_t>(a + 4);
        if (count >= 1 && count <= 8) {
            uint32_t mask = 0;
            for (unsigned i = 0; i < 8; ++i) {
                if (count != 1 && i >= count) break; // untouched controls remain unknown
                const uint32_t p = at<uint32_t>(a + 0x10 + 4 * (count == 1 ? 0 : i));
                f.blend[i] = {fixedBlend(p), true};
                mask |= ((p >> 27) & 15) << (4 * i);
            }
            f.targetMask = {mask, true};
        }
    }
    const uint64_t raster = fixedObject(0x38d0, 0x28, at<uint64_t>(c + 0x830));
    if (readable(raster)) {
        f.modeCntl = {at<uint32_t>(raster + 0x10) & 0x00393fff, true};
        const uint32_t scale = fixedFloat(16.0f * at<float>(raster + 0x14));
        f.polyOffset[0] = f.polyOffset[2] = Word{scale, true};
        f.polyOffset[1] = f.polyOffset[3] = Word{at<uint32_t>(raster + 0x18), true};
        f.polyOffsetClamp = {at<uint32_t>(raster + 0x1c), true};
    }
    const uint32_t viewports = at<uint32_t>(c + 0x1dc8);
    if (viewports >= 1 && viewports <= 4) {
        const uint32_t left = at<uint32_t>(c + 0x1dcc), top = at<uint32_t>(c + 0x1dd0);
        const float x = float(int32_t(at<uint32_t>(c + 0x1dd4) - left)) * 0.5f;
        const float y = float(int32_t(at<uint32_t>(c + 0x1dd8) - top)) * 0.5f;
        // eaa010 converts origins as zero-extended dwords, differences as signed dwords.
        const float v[] = {x, (float(uint64_t(left)) + x) + at<float>(c + 0x1e0c),
                           -y, (float(uint64_t(top)) + y) + at<float>(c + 0x1e10), 1.0f, 0.0f};
        for (unsigned i = 0; i < 6; ++i) f.viewport[i] = {fixedFloat(v[i]), true};
    }
    f.scissor[0] = {uint32_t(at<uint16_t>(s + 0x2998) & 0x7fff) |
                   (uint32_t(at<uint16_t>(s + 0x299a) & 0x7fff) << 16) | 0x80000000, true};
    f.scissor[1] = {uint32_t(at<uint16_t>(s + 0x299c) & 0x7fff) |
                   (uint32_t(at<uint16_t>(s + 0x299e) & 0x7fff) << 16), true};
    // ea9feb-eaa006 -> fa1dae-fa1dbf: screen scissor uses the attachment dimensions.
    // No source is established for window/generic scissors; leave those alone.
    f.screenScissor[0] = {0, true};
    f.screenScissor[1] = {uint32_t(at<uint16_t>(s + 0x4c)) |
                          (uint32_t(at<uint16_t>(s + 0x4e)) << 16), true};
    // e627d4/e62838 -> fa1859: only these constructor values emit a register word.
    const uint32_t stages = at<uint32_t>(s + 0xd8);
    switch (stages) {
    case 0: case 0x45: case 0xad: case 0xb0: case 0x145: case 0x1ad: case 0x200:
        f.shaderStagesEn = {stages, true};
        break;
    }
    f.primitive = {at<uint32_t>(c + 0xe74) & 0x3f, true};
    // Ordinary pass/list defaults, not a GPU mirror or S's index-address width bit.
    // Utility draws with temporary bindings are outside captureScene's list site.
    f.colorControl = {0x00cc0010, true};
    f.renderControl = {0, true};
    f.indexType = {0, true};
    f.clipCntl = {0x80000, true}; // ea9782-ea979a -> fa1fc8-fa1fdc
    f.vteCntl = {0x43f, true}; // fa2eb0, ea9b5b-ea9b6a -> fa1e25
    f.vtxCntl = {0x2d, true}; // ea9923-ea9935: (5,2,1) -> fa1b84-fa1b96
    f.scModeCntl[1] = {0x06020000, true}; // ea9e7c-ea9e81 supplies 0; fa1eeb ORs in 0x06020000
    // ea9e90 emits 2; eaa601/eab403 override it with 3 for multisampled colour.
    // eaaf90 retains that condition in S+0x4a bit 0 (eab082-eab0a4), cleared for
    // depth-only bindings (eab0a9-eab0e2). This follows the ordinary pass ordering.
    if (at<uint8_t>(s + 0x48) <= 8)
        f.scModeCntl[0] = {2u | (at<uint8_t>(s + 0x4a) & 1u), true};
    for (auto& w : f.blendColor) w = {0, true}; // ea9db6-ea9dc9 -> f9ff2c-f9ff3b
    f.stencilClear = {0, true}; // ea9c82-ea9c97 -> fa0324
    f.depthClear = {0x3f800000, true}; // same setup -> fa0382 (float 1)
    f.numInstances = {1, true}; // ea99b6-ea99be -> fa0dd8; eac4ed restores 1
}

// 0xeac01d-0xeac0a2: the physical binding bank of a logical stage.
uint32_t physicalBank(uint32_t l, uint32_t active) {
    const bool s3 = active & (1u << 3), s5 = active & (1u << 5);
    if (!s5 && s3 && l == 4) return 2;
    if (s5 && l == 6) return 2;
    if (s5 && !s3 && l == 2) return 4;
    return l;
}

// e584d0 / e58680 (Codex's reading): an ordinary resource whose format reads 0x6d is given format
// 0x10 before it is placed (words 1 and 3 change); `d` holds the V# (4 words) or T# (8 words).
void ordinaryResourceFormat(uint32_t* d, bool texture) {
    const uint32_t w1 = d[1], w3 = d[3];
    constexpr uint32_t to = 0x10;
    if (texture) { // fa6d10, fa6cd0
        const uint32_t f = ((w1 >> 6) & 3) | ((w1 >> 28) & 0xC) | ((w3 & 0x04000000) ? 0x10 : 0x60);
        if (f != 0x6D) return;
        d[1] = (w1 & 0x3FFFFF3F) | ((to & 3) << 6) | ((to & 0xFFFFFFFCu) << 28);
        d[3] = (w3 & 0xFBFFFFFF) | ((to & 0x10) << 22);
    } else { // f9e030, f9dcb0
        const uint32_t f = ((w1 >> 14) & 3) | ((w1 >> 7) & 0x60) | ((w3 >> 25) & 0x1C);
        if (f != 0x6D) return;
        d[1] = (w1 & 0xFFFF0FFF) | ((to & 3) << 14) | ((to & 0x60) << 7);
        d[3] = (w3 & 0xC7FFFFFF) | ((to & 0x1C) << 25);
    }
}

// One stage (l: 1 PS, 2 VS) as the engine is about to set it up for this draw.
void decodeStage(uint64_t g, uint64_t s, uint32_t l, uint64_t record, EngineStage& st,
                 const std::vector<std::array<uint32_t, 4>>* attributes = nullptr, bool tableBefore = true) {
    uint64_t code = 0, prog = 0;
    uint32_t variant = 0;
    if (!rd(record, code) || !rd(record + 0x10, prog) || !rd(record + 0x1c, variant)) return;
    st.code = code;
    const uint64_t m = prog + 4 * ((variant >> 4) & 0xFFFF);
    uint16_t n = 0;
    uint64_t staging = 0;
    uint32_t active = 0;
    if (!rd(m, n) || !rd(g + 0x68, staging) || !rd(s + 0xdc, active)) return;
    const uint32_t b = physicalBank(l, active);
    st.table.assign(n, 0);
    st.tableKnown.assign(n, 0);
    // The table's own dwords: only the scene check needs them before drawIndex (the feed takes the
    // whole table after it, fetchInstalled).
    if (n && tableBefore) probeRead(staging + 0x1800 * l, st.table.data(), 4u * n);
    auto place = [&](uint16_t map, const uint32_t* d, uint32_t words) {
        if (map == 0xFFFF) return;
        const uint32_t at = map & 0x3FFF;
        for (uint32_t k = 0; k < words; ++k) {
            if (map & 0x8000) {
                if (at + k < 16) st.sgpr[at + k] = d[k], st.sgprKnown |= uint16_t(1u << (at + k));
            } else if (at + k < n) {
                st.table[at + k] = d[k], st.tableKnown[at + k] = 1;
            }
        }
    };
    auto bits = [](uint64_t mask, auto&& fn) {
        for (uint32_t i = 0; i < 64; ++i)
            if (mask >> i & 1) fn(i);
    };
    uint32_t cbUse = 0, sampUse = 0, extraUse = 0, extraType = 0;
    uint64_t resUse = 0, resType = 0;
    rd(s + 0x170 + 0x20 * l, cbUse), rd(s + 0x160 + 0x20 * l, resUse), rd(s + 0x16c + 0x20 * l, sampUse), rd(s + 0x168 + 0x20 * l, extraUse);
    rd(s + 0x6a8 + 0x220 * b, resType), rd(s + 0x16c8 + 0x110 * b, extraType);
    uint32_t d[8];
    uint16_t map;
    // eabdb0 places the generated vertex attributes before the ordinary bindings.
    if (attributes)
        for (uint32_t i = 0; i < attributes->size(); ++i)
            if (rd(m + 0x104 + 2 * i, map)) place(map, (*attributes)[i].data(), 4);
    bits(cbUse, [&](uint32_t i) {
        if (probeRead(s + 0x1d38 + 0x210 * b + 0x20 * i, d, 16) && rd(m + 0xdc + 2 * i, map)) place(map, d, 4);
    });
    bits(resUse, [&](uint32_t i) {
        uint64_t p = 0;
        const uint32_t words = (resType >> i & 1) ? 8 : 4;
        if (rd(s + 0x6c8 + 0x220 * b + 8 * i, p) && probeRead(p, d, 4 * words) && rd(m + 0x1c + 2 * i, map)) {
            ordinaryResourceFormat(d, words == 8);
            place(map, d, words);
        }
    });
    bits(sampUse, [&](uint32_t i) {
        uint64_t p = 0;
        if (rd(s + 0x1378 + 0x90 * b + 8 * i, p) && probeRead(p, d, 16) && rd(m + 0xbc + 2 * i, map)) place(map, d, 4);
    });
    bits(extraUse, [&](uint32_t i) {
        uint64_t p = 0;
        const uint32_t words = (extraType >> i & 1) ? 4 : 8;
        if (rd(s + 0x16d8 + 0x110 * b + 0x10 * i, p) && probeRead(p, d, 4 * words) && rd(m + 0x9c + 2 * i, map)) place(map, d, words);
    });
    uint16_t special = 0;
    if (rd(prog + 4, special) && special && rd(m + 0xfa, map) && probeRead(m + 0x144, d, 16)) place(map, d, 4);
    // Pointers into the table, and the scalars (e574c0).
    uint8_t hdr[16];
    uint16_t offs[5];
    if (!probeRead(m, hdr, 16) || !probeRead(m + 0x12, offs, 10)) return;
    auto pointer = [&](uint8_t sgpr, uint32_t dword) {
        if (sgpr != 0xFF && st.pointerCount < 8) st.pointers[st.pointerCount++] = {sgpr, dword};
    };
    auto value = [&](uint8_t sgpr, uint64_t v, uint32_t words) {
        if (sgpr == 0xFF) return;
        for (uint32_t k = 0; k < words && sgpr + k < 16; ++k) st.sgpr[sgpr + k] = uint32_t(v >> (32 * k)), st.sgprKnown |= uint16_t(1u << (sgpr + k));
    };
    if (hdr[3] & 2) {
        pointer(hdr[7], offs[0]);   // M+0x12
        pointer(hdr[8], offs[2]);   // M+0x16
        pointer(hdr[9], offs[3]);   // M+0x18
        pointer(hdr[0xa], offs[4]); // M+0x1a
        pointer(hdr[6], 0);
        uint64_t v70 = 0;
        if (rd(g + 0x70, v70)) value(hdr[0xb], v70, 2);
        uint32_t v94 = 0;
        if (rd(g + 0x94 + 0x40 * l, v94)) value(hdr[0xd], v94, 1);
    }
    if (l == 2) {
        if (hdr[3] & 4) {
            pointer(hdr[5], offs[1]); // M+0x14
            // M+4: the fetch shader, G+0x108 as drawIndex installs it (eabfb5 -> eba8c0): filled
            // in after the original drawIndex (fetchInstalled). The fetch metadata's own code
            // pointer (state+0x698) isn't always the one installed (~1.6% of draws).
            if (hdr[4] < 15) st.fetchSgpr = hdr[4];
        }
        uint16_t a = 0, c = 0;
        if (hdr[0xe] != 0xFF && rd(g + 0x2c8, a) && rd(g + 0x2ca, c)) value(hdr[0xe], uint32_t(a) * c, 1);
    }
    st.ok = true;
}

bool generatedAttributes(uint64_t s, uint32_t baseVertex, uint64_t& fetch, std::vector<std::array<uint32_t, 4>>& out);
// LPN_ENGINE_FEED: whether the draw's pixel shader is one the material or character pass draws.
bool feedClaimed(uint64_t g) {
    uint64_t s = 0, ps = 0, code = 0;
    if (!rd(g + 0x320, s) || !rd(s + 0xF0, ps) || !rd(ps, code)) return false;
    thread_local std::unordered_map<uint64_t, bool> claimed;
    if (const auto it = claimed.find(code); it != claimed.end()) return it->second;
    if (!shaderNamesReady()) return false; // not remembered: the names come later
    const Claim c = claim(shaderNameAt(code, probeRead));
    const bool yes = c.pass && (!std::strcmp(c.pass->name(), "material") || !std::strcmp(c.pass->name(), "character"));
    if (claimed.size() < 4096) claimed.emplace(code, yes);
    return yes;
}
// After the original drawIndex, into the scene capture: the fetch shader it installed, and each
// stage's table as it copied it from the staging area (the dwords decodeStage doesn't place are
// whatever the staging area held, which the reconstruction only knows from before the call).
std::atomic<uint64_t> gTableAfter[2]{}; // placed dwords the same after the call, different
// The capture being made on this thread: id + 1, filled in by captureScene, finished and published
// by fetchInstalled once the original drawIndex returns (the renderer reads it much later).
thread_local uint32_t tSceneId = 0;
thread_local EngineSceneDraw tScene;
void fetchInstalled(uint64_t g) {
    const uint32_t id = tSceneId - 1;
    tSceneId = 0;
    uint64_t fetch = 0, staging = 0;
    if ((gSceneCheck || gFeed) && (!rd(g + 0x108, fetch) || !rd(g + 0x68, staging))) return;
    auto e = std::make_shared<EngineSceneDraw>(std::move(tScene));
    tScene = {};
    if (gFixedCheck || gFeed) {
        auto& f = e->fixed;
        auto load = [&](EngineFixed::Word& w, uint64_t addr) {
            uint32_t v = 0;
            if (rd(addr, v)) w = {v, true};
        };
        // e57514/e5751b select G+0xc0/G+0x100; e57589/e575a1 and
        // e57656/e576cd pass header+8 to the set/update imports. These are not
        // decodeStage's S+0xf0/S+0x100 records. Read after lazy emission, including
        // the fetch modifier installed by the original drawIndex.
        uint64_t v = 0, p = 0;
        if (rd(g + 0x100, v) && readable(v)) {
            for (unsigned i = 0; i < 7; ++i) load(f.vs[i], v + 8 + 4 * i);
            uint32_t modifier = 0;
            if (!rd(g + 0x110, modifier)) f.vs[2] = {};
            else if (f.vs[2].known && modifier)
                f.vs[2].value = (f.vs[2].value & 0xFCFFFC00u) | modifier; // applyModifier
        } // a null VS setter emits nothing
        if (rd(g + 0xc0, p)) {
            if (!p) {
                // sceGnmSetPsShader350(nullptr) emits only this subset.
                f.ps[0] = f.ps[1] = f.ps[4] = f.ps[5] = f.shaderMask = {0, true};
            } else if (readable(p)) {
                for (unsigned i = 0; i < 11; ++i) load(f.ps[i], p + 8 + 4 * i);
                load(f.shaderMask, p + 0x34);
                // e57b51/e57bef: P.byte38 is fa0b60's count; e57b9f-e57bdd
                // retains the generated controls at G+0x240. fa0b60 writes only
                // counts 1..32; zero and out-of-range counts establish no words.
                uint8_t n = 0;
                if (rd(p + 0x38, n) && n <= 32)
                    for (unsigned i = 0; i < n; ++i) load(f.psInputCntl[i], g + 0x240 + 4 * i);
            }
        }
    }
    EngineStage& vs = e->vs;
    if (vs.fetchSgpr < 15) {
        vs.sgpr[vs.fetchSgpr] = uint32_t(fetch), vs.sgpr[vs.fetchSgpr + 1] = uint32_t(fetch >> 32);
        vs.sgprKnown |= uint16_t(3u << vs.fetchSgpr);
    }
    auto after = [&](EngineStage& st, uint32_t l) {
        if (!st.ok || st.table.empty()) return;
        if (gSceneCheck) {
            std::vector<uint32_t> t(st.table.size());
            if (!probeRead(staging + 0x1800 * l, t.data(), 4 * t.size())) return;
            uint64_t same = 0, differ = 0;
            for (size_t i = 0; i < t.size(); ++i)
                if (st.tableKnown[i]) ++(t[i] == st.table[i] ? same : differ);
            gTableAfter[0] += same, gTableAfter[1] += differ;
            st.table = std::move(t);
        } else if (!probeRead(staging + 0x1800 * l, st.table.data(), 4 * st.table.size())) {
            st.ok = false;
            return;
        }
        st.tableKnown.assign(st.table.size(), 1);
    };
    after(e->vs, 2);
    after(e->ps, 1);
    std::lock_guard lock(sceneMutex(id % kScenes));
    gScenes[id % kScenes] = std::move(e);
    gSceneIds[id % kScenes] = id;
}
uint32_t captureScene(uint64_t g, uint32_t count, uint32_t first, uint32_t baseVertex) {
    const uint64_t s = at<uint64_t>(g + 0x320);
    EngineSceneDraw& e = tScene;
    e = {};
    uint64_t indexBase = 0;
    uint32_t indexWord = 0;
    if (rd(s + 0x688, indexBase) && rd(s + 0x690, indexWord)) {
        // eac430: first << (1 + bit 31 of +0x690), plus its low bits, in 32 bits, onto +0x688.
        e.count = count;
        e.indexAddr = indexBase + uint32_t((first << ((indexWord >> 31) + 1)) + (indexWord & 0x7FFFFFFF));
    }
    if (gFixedCheck || gFeed) captureFixed(g, s, e.fixed);
    if (gSceneCheck || gFeed) {
        // The vertex attributes drawIndex is about to generate (else the table holds the last draw's).
        uint64_t fetch = 0;
        std::vector<std::array<uint32_t, 4>> attributes;
        // The feed alone takes the table after drawIndex, attributes and all.
        e.attributes = !gSceneCheck || generatedAttributes(s, baseVertex, fetch, attributes);
        decodeStage(g, s, 2, at<uint64_t>(s + 0x100), e.vs, gSceneCheck && e.attributes ? &attributes : nullptr, gSceneCheck);
        decodeStage(g, s, 1, at<uint64_t>(s + 0xf0), e.ps, nullptr, gSceneCheck);
    }
    const uint32_t id = gNextSceneAtomic.fetch_add(1, std::memory_order_relaxed);
    tSceneId = id + 1;
    tEngineCheckId = id + 1;
    if (gFeed && !gSceneCheck && !gFixedCheck && e.count) tEngineFeedDrawId = id + 1;
    return id + 1;
}

// LPN_ENGINE_PREPASS's capture (Codex's draft): the fetch program's inputs, the constants the native
// prepass reads (by its load pcs) and, for _pt, its textures and alpha reference.
uint64_t bufferBase(const uint32_t* v) {
    return uint64_t(v[0]) | (uint64_t(v[1] & 0xFFFF) << 32);
}
bool bufferWords(const uint32_t* v, uint32_t offset, uint32_t* out, uint32_t n) {
    const uint32_t stride = (v[1] >> 16) & 0x3FFF;
    const uint64_t bytes = stride ? uint64_t(stride) * v[2] : v[2];
    if (uint64_t(offset) + 4ull * n > bytes) return false;
    return probeRead(bufferBase(v) + offset, out, 4u * n);
}
// The scalar descriptor state needed by a fetch program and the _pt PS prefix.
// Table pointers stay symbolic: no transient GPU table address is needed.
struct EngineScalars {
    const EngineStage& stage;
    uint32_t v[104] = {};
    bool known[104] = {};
    int32_t table[104];
    const MaterialRead* ordered = nullptr;
    explicit EngineScalars(const EngineStage& s, const MaterialRead* read = nullptr) : stage(s), ordered(read) {
        std::fill(std::begin(table), std::end(table), -1);
        for (uint32_t i = 0; i < 16; ++i) {
            v[i] = s.sgpr[i];
            known[i] = (s.sgprKnown >> i) & 1;
        }
        for (uint32_t i = 0; i < s.pointerCount; ++i) {
            const auto& p = s.pointers[i];
            if (p.sgpr < 103) {
                table[p.sgpr] = int32_t(p.dword);
                known[p.sgpr] = known[p.sgpr + 1] = false;
            }
        }
    }
    bool get(uint32_t at, uint32_t* out, uint32_t n) const {
        if (at + n > 104) return false;
        for (uint32_t i = 0; i < n; ++i)
            if (!known[at + i]) return false;
        std::memcpy(out, v + at, 4u * n);
        return true;
    }
    void put(uint32_t at, const uint32_t* in, uint32_t n) {
        // Invalidate symbolic pointers overlapped by the write.
        for (uint32_t i = at ? at - 1 : 0; i < at + n && i < 104; ++i)
            table[i] = -1;
        for (uint32_t i = 0; i < n; ++i)
            v[at + i] = in[i], known[at + i] = true;
    }
    bool memory(uint32_t pair, uint32_t offset, uint32_t* out, uint32_t n) const {
        if (pair + 1 >= 104 || (offset & 3)) return false;
        if (table[pair] >= 0) {
            const uint64_t at = uint64_t(table[pair]) + offset / 4;
            if (at + n > stage.table.size()) return false;
            for (uint32_t i = 0; i < n; ++i)
                if (!stage.tableKnown[size_t(at) + i]) return false;
            std::memcpy(out, stage.table.data() + at, 4u * n);
            return true;
        }
        uint32_t p[2];
        if (!get(pair, p, 2)) return false;
        const uint64_t at = (uint64_t(p[0]) | (uint64_t(p[1]) << 32)) + offset;
        return ordered ? (*ordered)(at,out,4u*n) : probeRead(at,out,4u*n);
    }
    bool smrd(uint32_t w, std::vector<uint32_t>* value = nullptr) {
        if ((w & 0xF8000000) != 0xC0000000 || !(w & 0x100)) return false;
        const uint32_t op = (w >> 22) & 31;
        if (op > 4 && (op < 8 || op > 12)) return false;
        const uint32_t n = 1u << (op & 7), dst = (w >> 15) & 127;
        const uint32_t base = ((w >> 9) & 63) * 2, offset = (w & 255) * 4;
        if (dst + n > 104) return false;
        uint32_t words[16];
        if (op < 8) {
            if (!memory(base, offset, words, n)) return false;
        } else {
            uint32_t sharp[4];
            if (!get(base, sharp, 4) || !bufferWords(sharp, offset, words, n)) return false;
        }
        put(dst, words, n);
        if (value) value->assign(words, words + n);
        return true;
    }
};
bool generatedAttributes(uint64_t s, uint32_t baseVertex, uint64_t& fetch,
                         std::vector<std::array<uint32_t, 4>>& out) {
    uint64_t f = 0, entries = 0;
    uint32_t n = 0;
    if (!rd(s + 0x698, f) || !rd(f, fetch) || !rd(f + 0x10, entries) ||
        !rd(f + 0x18, n) || !n || n > 32)
        return false;
    out.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t a[2], stream[5];
        if (!probeRead(entries + 8ull * i, a, sizeof a)) return false;
        const uint32_t j = (a[0] >> 8) & 255;
        if (j >= 32 || (a[0] & 0xFF0000)) return false; // instanced input
        if (!probeRead(s + 0x288 + 0x20ull * j, stream, sizeof stream)) return false;
        const uint32_t format = stream[4];
        if (!(format >> 4)) return false; // constant/zero-stride fetch: not this path
        uint64_t base = uint64_t(stream[0]) | (uint64_t(stream[1]) << 32);
        base += uint32_t((a[0] & 255) * 4 + stream[2]);
        base += uint32_t((format >> 4) * baseVertex);
        const uint64_t low = (base & 0xFFFFFFFFFFFull) | (uint64_t(format) << 44);
        out[i] = {uint32_t(low), uint32_t(low >> 32),
                  std::min(stream[3], 0xFFFFFFu), a[1]};
    }
    return true;
}
// Accept the ordinary descriptor-load / formatted-buffer-load fetch program.
// This reads the engine's fetch code, not a translated draw's analysis.
bool prepassFetch(uint64_t code, const EngineStage& stage, bool alpha,
                  std::vector<EnginePrepass::Input>& inputs) {
    EngineScalars q(stage);
    const uint32_t slots = alpha ? 3 : 2;
    bool have[3] = {};
    for (uint32_t pc = 0; pc < 1024;) {
        uint32_t w = 0;
        if (!rd(code + pc, w)) return false;
        if ((w & 0xFF80FF00) == 0xBE802000) { // s_setpc_b64 (op 32 on GCN2): fetch returns
            for (uint32_t i = 0; i < slots; ++i)
                if (!have[i]) return false;
            return true;
        }
        if ((w & 0xF8000000) == 0xC0000000) {
            if (((w >> 22) & 31) > 4 || !q.smrd(w)) return false;
            pc += 4;
            continue;
        }
        if ((w & 0xFFFF0000) == 0xBF8C0000 || // s_waitcnt
            (w & 0xFFFF0000) == 0xBF800000) { // s_nop
            pc += 4;
            continue;
        }
        if ((w & 0xFC000000) != 0xE0000000) return false; // MUBUF
        uint32_t w1 = 0;
        if (!rd(code + pc + 4, w1)) return false;
        const uint32_t op = (w >> 18) & 127;
        const uint32_t dst = (w1 >> 8) & 255;
        // BUFFER_LOAD_FORMAT_{X,XY,XYZ,XYZW}, idxen, no offen/addr64/LDS/TFE.
        if (op > 3 || !(w & 0x2000) || (w & 0x19000) ||
            (w1 & 0x00800000) || (w1 >> 24) != 128 || (w1 & 255) != 0 ||
            dst < 4 || (dst - 4) % 4)
            return false;
        const uint32_t slot = (dst - 4) / 4;
        if (slot >= slots || have[slot]) return false;
        EnginePrepass::Input in;
        in.slot = slot, in.components = op + 1, in.offset = w & 0xFFF;
        if (!q.get(((w1 >> 16) & 31) * 4, in.sharp, 4)) return false;
        inputs.push_back(in);
        have[slot] = true;
        pc += 8;
    }
    return false;
}
bool stageTableDescriptor(const EngineStage& s, uint32_t pair, uint32_t offset, uint32_t* out) {
    EngineScalars q(s);
    return q.memory(pair, offset, out, 4);
}
bool prepassConstants(EnginePrepass& c) {
    const EngineStage& s = c.stages.vs;
    uint32_t off[4], world[4], view[4], flags[4];
    EngineScalars q(s);
    if (!q.get(4, off, 4) || !q.get(8, world, 4) ||
        !stageTableDescriptor(s, 12, 0, view) ||
        !stageTableDescriptor(s, 12, 0x10, flags))
        return false;
    auto load = [&](uint32_t pc, const uint32_t* sharp, uint32_t baseReg,
                    uint32_t offset, uint32_t n) {
        // Check the runtime instruction as well: the _pt listing was not supplied.
        uint32_t w = 0;
        if (!rd(s.code + pc, w) || (w & 0xF8000000) != 0xC0000000 ||
            !(w & 0x100) || ((w >> 22) & 31) < 8 ||
            ((w >> 22) & 31) > 12 ||
            (1u << (((w >> 22) & 31) - 8)) != n ||
            (((w >> 9) & 63) * 2) != baseReg || (w & 255) * 4 != offset)
            return false;
        auto& value = c.vsLoads[pc];
        value.resize(n);
        return bufferWords(sharp, offset, value.data(), n);
    };
    const uint32_t rot = c.alpha ? 0x10C : 0xE0;
    if (!load(0x10, off, 4, 0x170, 4) ||
        !load(0x14, world, 8, 0, 8) ||
        !load(0x18, world, 8, 0x20, 4) ||
        !load(0x20, flags, 0, 0, 1) ||
        !load(rot, view, 36, 0x40, 8) ||
        !load(rot + 4, view, 36, 0, 16) ||
        !load(rot + 8, view, 36, 0x60, 4))
        return false;
    const uint32_t f = c.vsLoads[0x20][0];
    return ((f & 0x80000) && !(f & 0x100000)) ||
           load(0xA0, view, 0, 0x220, 4);
}
// Only the prefix needed by ps_normal_pt's two samples and threshold load.
// Any unexpected scalar computation/control flow leaves the translated draw available.
bool prepassPixel(EnginePrepass& c) {
    EngineScalars q(c.stages.ps);
    for (uint32_t pc = 0; pc < 0x48;) {
        uint32_t w = 0, w1 = 0;
        if (!rd(c.stages.ps.code + pc, w)) return false;
        if ((w & 0xF8000000) == 0xC0000000) {
            std::vector<uint32_t> value;
            if (!q.smrd(w, &value)) return false;
            if (((w >> 22) & 31) >= 8) c.psLoads[pc] = std::move(value);
            pc += 4;
        } else if ((w & 0xFC000000) == 0xF0000000) { // MIMG
            if ((pc != 0x34 && pc != 0x3C) || ((w >> 18) & 127) != 32 ||
                !rd(c.stages.ps.code + pc + 4, w1))
                return false; // plain image_sample only
            EnginePrepass::Image im;
            im.pc = pc;
            if (!q.get(((w1 >> 16) & 31) * 4, im.t, 8) ||
                !q.get(((w1 >> 21) & 31) * 4, im.s, 4))
                return false;
            c.images.push_back(im);
            pc += 8;
        } else if ((w & 0xFF800000) == 0xBE800000) { // SOP1, special-register writes only
            const uint32_t dst = (w >> 16) & 127, op = (w >> 8) & 255;
            if (dst < 104 || op >= 28) return false;
            pc += (w & 255) == 255 ? 8 : 4;
        } else if ((w & 0xFFFF0000) == 0xBF8C0000) { // s_waitcnt
            pc += 4;
        } else if ((w & 0xFC000000) == 0xC8000000) { // VINTRP
            pc += 4;
        } else if (!(w & 0x80000000)) { // VOP1/VOP2/VOPC, including a literal
            const bool literal = (w & 511) == 255;
            const uint32_t op = (w >> 25) & 63;
            const bool madLiteral = (w & 0xFE000000) < 0x7C000000 && (op == 32 || op == 33);
            pc += literal || madLiteral ? 8 : 4;
        } else {
            return false;
        }
    }
    const auto it = c.psLoads.find(0x44);
    return c.images.size() == 2 && it != c.psLoads.end() && it->second.size() == 1;
}
// Why list draws were or weren't captured, printed now and then (a run with no check lines
// otherwise can't tell "nothing captured" from "the mode wasn't on").
std::atomic<uint64_t> gPrepassWhy[9]{};
void prepassTally(int why) {
    static const char* const kWhy[9] = {"captured", "unreadable", "other shaders", "attributes", "stage decode",
                                        "vertex fetch", "constants", "pixel prefix", "indices"};
    const uint64_t n = ++gPrepassWhy[why];
    uint64_t total = 0;
    for (auto& x : gPrepassWhy) total += x.load(std::memory_order_relaxed);
    if (total != 1 && (total & ((1u << 18) - 1))) return;
    std::string line;
    for (int i = 0; i < 9; ++i) {
        const uint64_t v = i == why ? n : gPrepassWhy[i].load(std::memory_order_relaxed);
        if (v) line += std::string(line.empty() ? "" : ", ") + std::to_string(v) + " " + kWhy[i];
    }
    std::fprintf(stderr, "[native] prepass captures: %s\n", line.c_str());
}
void capturePrepass(uint64_t g, uint32_t count, uint32_t first, uint32_t baseVertex) {
    uint64_t s = 0, vs = 0, ps = 0, vcode = 0, pcode = 0;
    if (!rd(g + 0x320, s) || !rd(s + 0x100, vs) || !rd(s + 0xF0, ps) ||
        !rd(vs, vcode) || !rd(ps, pcode))
        return prepassTally(1);
    auto c = std::make_shared<EnginePrepass>();
    c->vsName = shaderNameAt(vcode, probeRead);
    c->psName = shaderNameAt(pcode, probeRead);
    c->alpha = c->vsName == "vs_normal_rigid_pt.vso" && c->psName == "ps_normal_pt.pso";
    if (!c->alpha &&
        !(c->vsName == "vs_normal_rigid.vso" && c->psName == "ps_normal.pso"))
        return prepassTally(2);
    uint64_t fetch = 0;
    std::vector<std::array<uint32_t, 4>> attributes;
    if (!generatedAttributes(s, baseVertex, fetch, attributes)) return prepassTally(3);
    decodeStage(g, s, 2, vs, c->stages.vs, &attributes);
    decodeStage(g, s, 1, ps, c->stages.ps);
    if (!c->stages.vs.ok || !c->stages.ps.ok) return prepassTally(4);
    if (!prepassFetch(fetch, c->stages.vs, c->alpha, c->vertex)) return prepassTally(5);
    if (!prepassConstants(*c)) return prepassTally(6);
    if (c->alpha && !prepassPixel(*c)) return prepassTally(7);
    uint64_t indexBase = 0;
    if (!rd(s + 0x688, indexBase) || !rd(s + 0x690, c->indexWord) ||
        !rd(g + 0x28, c->indexModifier))
        return prepassTally(8);
    prepassTally(0);
    c->count = count, c->first = first, c->baseVertex = baseVertex;
    c->indexAddr = indexBase +
        uint32_t((first << ((c->indexWord >> 31) + 1)) + (c->indexWord & 0x7FFFFFFF));
    std::lock_guard lock(gPrepassMutex);
    const uint32_t id = gNextPrepass++ & 0x7FFFFFFF;
    gPrepasses[id % gPrepasses.size()] = std::move(c);
    gPrepassIds[id % gPrepassIds.size()] = id;
    if (gPrepassCheck) tEngineCheckId = id + 1;
    else tEnginePrepassId = id + 1;
}

// The recipes below are the Load tables for material role 1, with the source descriptor and
// byte offset recovered from the archived programs. No shader instruction execution is involved.
// Lane-dependent branches are both walked by the reference analyser. Only scalar-controlled
// blocks leave zero loads; preserve those zeros, including generic translation's speculative ones.
struct MaterialLoad {
    uint32_t pc, n;
    int32_t table; // -1: entry SGPR pair at 'descriptor'; otherwise table at entry s[12:13]
    uint32_t descriptor, offset;
    uint32_t gate = 0; // 1 camera, 2 lighting offset, 3 vertex fog, 4..7 point lights,
                      // 8 distance fog, 9 normal mask, 10 depth mask, 11 facing mask, 12 final blend
};
constexpr MaterialLoad kMaterialVs[] = {
    {0x1c,4,0x10,0xc,0x170}, {0x20,8,0x20,0x10,0}, {0x24,4,0x20,0x10,0x20},
    {0x28,1,0x40,0x14,0}, {0xb8,4,0x30,0xb0,0x220,1},
    {0xdc,4,0x10,0xd4,0x160,2}, {0x118,16,0x30,0xf4,0x30},
    {0x168,16,-1,4,0x40,3}, {0x16c,4,-1,8,0x80,3},
    {0x2fc,8,0x30,0x244,0}, {0x300,4,0x30,0x244,0x20},
    {0x304,2,0,0x284,0x18}, {0x308,4,0,0x284,0},
};
constexpr MaterialLoad kMaterialPs[] = {
    {0x18,1,-1,0,0}, {0x1c,2,-1,4,0x218}, {0x101c,1,-1,4,0x22c},
    {0x34,4,0x70,0x8,0x40}, {0x19c,4,0x10,0x194,0x90},
    {0x208,4,0x30,0x1fc,0x70}, {0x260,4,0x10,0x258,0xb0},
    {0x2cc,4,0x30,0x2c4,0xa0,4}, {0x334,4,0x30,0x31c,0x20,4},
    {0x384,4,0x30,0x37c,0xb0,5}, {0x3ec,4,0x30,0x3d4,0x30,5},
    {0x43c,4,0x30,0x434,0xc0,6}, {0x4a4,4,0x30,0x48c,0x40,6},
    {0x4f4,4,0x30,0x4ec,0xd0,7}, {0x55c,4,0x30,0x544,0x50,7},
    {0x59c,4,-1,4,0x220}, {0x600,8,0x60,0x5c8,0},
    {0x604,1,0,0x5d0,0x4c}, {0x670,1,0x30,0x62c,0xf0},
    {0xba8,1,0x50,0xb88,0x1c}, {0xbac,1,0x70,0xb8c,0x9c},
    {0x650,8,0x70,0x5c4,0x90}, {0x654,4,0x10,0x5cc,0},
    {0x660,4,0x10,0x5cc,0x100}, {0x68c,8,0x30,0x62c,0x80},
    {0x690,4,0x70,0x5c4,0xb0}, {0x694,2,0x70,0x5c4,0x50},
    {0xbb0,1,0x60,0xb90,0xc}, {0xc48,1,0,0xc18,0xc},
    {0x730,8,0x30,0x62c,0}, {0xb38,8,0x10,0xb20,0x10,8},
    {0xbb4,4,0x10,0xb94,0x30}, {0xc38,1,0,0xc18,0x2c},
    {0xc40,1,0,0xc18,0x3c}, {0xc44,1,0,0xc18,0x2bc},
    {0xdd4,1,0,0xdc0,0x2b8,10}, {0xc3c,4,0,0xc18,0x2d4},
    {0xd74,2,0,0xd5c,0x2c0,9}, {0xdd0,2,0,0xdc0,0x2b0,10},
    {0xea8,4,0,0xe8c,0x2f0,11}, {0xeac,2,0,0xe8c,0x2c8,11},
    {0xeb0,1,0,0xe8c,0x2d0,11}, {0xf6c,1,0,0xf60,0x2ec},
    {0xf68,2,0,0xf60,0x2e4}, {0xfc4,4,-1,4,0x230,12},
};
bool materialEnabled(const char* name) {
    const char* e = std::getenv(name);
    return e && *e && *e != '0';
}
std::mutex gMaterialMutex;
std::vector<std::shared_ptr<const EngineMaterial>> gMaterials; // allocated only with either switch on
std::atomic<uint64_t> gMaterialCounts[kMaterialWhyCount]{}, gMaterialNs{0}, gMaterialDecodeNs{0};
std::atomic<uint64_t> gMaterialHits{0}, gMaterialMisses{0}, gMaterialGuardMisses{0};
std::atomic<uint64_t> gMaterialReads{0}, gMaterialBytes{0};
std::atomic<uint64_t> gMaterialBufferHits{0}, gMaterialBufferMisses{0};
std::atomic<uint64_t> gMaterialImageHits{0}, gMaterialImageMisses{0};
bool materialProfile() {
    static const bool on = std::getenv("LPN_PROFILE") != nullptr;
    return on;
}
// Hash words rather than bytes. Equality below is authoritative, including known masks and
// symbolic table pointers. Never hash struct padding or keep a scene/ring slot pinned here.
uint64_t materialKey(const EngineSceneDraw& scene) {
    uint64_t h = 0xcbf29ce484222325ull;
    auto word = [&](uint64_t w) { h = (h ^ w) * 0x100000001b3ull; };
    auto block = [&](const void* data, size_t bytes) {
        const auto* p = static_cast<const uint8_t*>(data);
        while (bytes >= 8) {
            uint64_t w;
            std::memcpy(&w,p,8);
            word(w);
            p += 8, bytes -= 8;
        }
        while (bytes--) word(*p++);
    };
    for (const auto* s : {&scene.vs,&scene.ps}) {
        word(s->code), word(s->sgprKnown), word(s->fetchSgpr), word(s->pointerCount);
        for (auto w : s->sgpr) word(w);
        for (uint32_t i = 0; i < s->pointerCount; ++i)
            word(s->pointers[i].sgpr), word(s->pointers[i].dword);
        word(s->table.size());
        block(s->table.data(),4*s->table.size());
        block(s->tableKnown.data(),s->tableKnown.size());
    }
    // Aligned buffer addresses differ in high bits too; avalanche before selecting a set.
    h = (h ^ (h >> 33))*0xff51afd7ed558ccdull;
    h = (h ^ (h >> 33))*0xc4ceb9fe1a85ec53ull;
    return h ^ (h >> 33);
}
bool materialStageEqual(const EngineStage& a, const EngineStage& b) {
    if (a.code != b.code || a.sgprKnown != b.sgprKnown || a.fetchSgpr != b.fetchSgpr ||
        a.pointerCount != b.pointerCount || a.ok != b.ok ||
        !std::equal(std::begin(a.sgpr),std::end(a.sgpr),std::begin(b.sgpr)) ||
        a.table != b.table || a.tableKnown != b.tableKnown) return false;
    for (uint32_t i = 0; i < a.pointerCount; ++i)
        if (a.pointers[i].sgpr != b.pointers[i].sgpr || a.pointers[i].dword != b.pointers[i].dword) return false;
    return true;
}
struct MaterialCopy {
    bool ps = false;
    uint32_t pc = 0, data = 0, words = 0;
    size_t index = 0, memory = 0, bytes = 0;
    uint64_t address = 0;
};
struct MaterialTrace {
    std::vector<MaterialCopy> copies;
    std::vector<EngineMaterialRecord::Range> guards;
    MaterialCopy* current = nullptr; // only recipe values vary without invalidating the plan
};
struct MaterialPlan {
    uint64_t key = 0;
    EngineStage vs, ps;
    EngineMaterialRecord record;
    std::vector<MaterialCopy> copies;
    std::vector<EngineMaterialRecord::Range> guards;
};

// Match the analyser's V# address mask, bounded read and zero padding, rather than treating a
// partially out-of-range scalar read as guest memory. Descriptor tables already passed through
// ordinaryResourceFormat in decodeStage; do not apply that conversion a second time.
bool materialWords(const uint32_t* v, uint32_t offset, uint32_t* out, uint32_t n, const MaterialRead& read) {
    const uint64_t base = uint64_t(v[0]) | (uint64_t(v[1] & 0xFFF) << 32);
    const uint32_t stride = (v[1] >> 16) & 0x3FFF;
    const uint64_t limit = std::min<uint64_t>(stride ? uint64_t(stride) * v[2] : v[2], UINT32_MAX);
    const uint32_t inside = offset >= limit ? 0 : uint32_t(std::min<uint64_t>(n, (limit - offset) / 4));
    std::fill(out, out + n, 0);
    return !inside || read(base + offset, out, 4u * inside);
}
bool materialGate(uint32_t gate, uint32_t vf, uint32_t pf, uint32_t mf) {
    switch (gate) {
    case 0: return true;
    case 1: return !(vf & 0x80000) || (vf & 0x100000);
    case 2: return vf & 0x80000;
    case 3: return vf & 0x20000;
    case 4: case 5: case 6: case 7: return pf & (0x10000u << (gate - 4));
    case 8: return (pf & 0x400000) && !(pf & 4);
    case 9: return mf & 4;
    case 10: return mf & 8;
    case 11: return mf & 2;
    case 12: return pf & 0x800000;
    default: return false;
    }
}
bool materialFetch(uint64_t code, const EngineStage& stage, std::vector<EnginePrepass::Input>& inputs,
                   const MaterialRead& read) {
    EngineScalars q(stage,&read);
    bool have[7] = {};
    for (uint32_t pc = 0; pc < 1024;) {
        uint32_t w = 0, w1 = 0;
        if (!read(code + pc, &w, sizeof w)) return false;
        if ((w & 0xFF80FF00) == 0xBE802000) {
            for (bool b : have) if (!b) return false;
            std::sort(inputs.begin(), inputs.end(), [](const auto& a, const auto& b) { return a.slot < b.slot; });
            return true;
        }
        if ((w & 0xF8000000) == 0xC0000000) {
            if (((w >> 22) & 31) > 4 || !q.smrd(w)) return false;
            pc += 4;
        } else if ((w & 0xFFFF0000) == 0xBF8C0000 || (w & 0xFFFF0000) == 0xBF800000) {
            pc += 4;
        } else {
            if ((w & 0xFC000000) != 0xE0000000 || !read(code + pc + 4, &w1, sizeof w1)) return false;
            const uint32_t op = (w >> 18) & 127, dst = (w1 >> 8) & 255;
            if (op > 3 || !(w & 0x2000) || (w & 0x19000) || (w1 & 0x00800000) ||
                (w1 >> 24) != 128 || (w1 & 255) || dst < 4 || (dst - 4) % 4) return false;
            const uint32_t slot = (dst - 4) / 4;
            if (slot >= 7 || have[slot]) return false;
            EnginePrepass::Input in;
            in.slot = slot, in.components = op + 1, in.offset = w & 0xFFF;
            if (!q.get(((w1 >> 16) & 31) * 4, in.sharp, 4)) return false;
            inputs.push_back(in);
            have[slot] = true;
            pc += 8;
        }
    }
    return false;
}
template<class Record> bool materialDecode(Record& c, const MaterialRead& read, MaterialTrace* trace = nullptr) {
    const auto& vs = c.scene->vs;
    const auto& ps = c.scene->ps;
    if (!vs.ok || !ps.ok || !c.scene->attributes) return false;
    EngineScalars v(vs,&read), p(ps,&read);
    uint32_t flags[4], sharp[4], vf = 0, pf = 0, mf = 0;
    if (!v.memory(12,0x40,sharp,4) || !materialWords(sharp,0,&vf,1,read) ||
        !p.get(0,flags,4) || !materialWords(flags,0,&pf,1,read) ||
        !p.memory(12,0,sharp,4) || !materialWords(sharp,0xc,&mf,1,read)) return false;
    auto loads = [&](const auto& specs, const EngineStage& stage, auto& values, auto& descriptors,
                     auto& data, auto& offsets, bool psStage) {
        EngineScalars q(stage,&read);
        for (const MaterialLoad& l : specs) {
            const bool active = materialGate(l.gate,vf,pf,mf);
            uint32_t d[4] = {};
            if (active && !(l.table < 0 ? q.get(l.descriptor,d,4) : q.memory(12,uint32_t(l.table),d,4))) return false;
            if (l.table >= 0) descriptors[l.descriptor].assign(d,d+4);
            auto& value = values[l.pc];
            value.resize(l.n);
            std::fill(value.begin(),value.end(),0);
            if (trace) {
                trace->copies.push_back({psStage,l.pc,uint32_t(data.size()),l.n});
                trace->current = &trace->copies.back();
            }
            const bool ok = !active || materialWords(d,l.offset,value.data(),l.n,read);
            if (trace) trace->current = nullptr;
            if (!ok) return false;
            offsets[l.pc] = uint32_t(data.size());
            data.insert(data.end(),value.begin(),value.end());
        }
        return true;
    };
    if (!loads(kMaterialVs,vs,c.vsLoads,c.vsDescriptors,c.vsData,c.vsOffsets,false) ||
        !loads(kMaterialPs,ps,c.psLoads,c.psDescriptors,c.psData,c.psOffsets,true)) return false;
    // Every MIMG, including repeated offset samples. The scalar-controlled depth-edge block
    // has unresolved (zero) descriptors when it is only visited speculatively.
    struct Sample { uint32_t pc,t,s,tp,sp; bool depth = false; };
    constexpr Sample samples[] = {
        {0x54,0xa0,0x50,0x10,0xc}, {0x184,0x1a0,0xd0,0x17c,0x178},
        {0x5f0,0x20,0x10,0x5b4,0x5b0}, {0x640,0x1c0,0xe0,0x5a4,0x5a0},
        {0x684,0,0,0x5ac,0x5a8}, {0x8c0,0x60,0x30,0x624,0x620},
        {0x91c,0x80,0x40,0x610,0x60c}, {0xc28,0x100,0x80,0xc0c,0xc08},
        {0xc30,0x1e0,0xf0,0xc14,0xc10}, {0xce0,0x1e0,0xf0,0xc14,0xc10},
        {0xcf8,0x1e0,0xf0,0xc14,0xc10}, {0xdf8,0x100,0x80,0xdc8,0xdc4,true},
        {0xe10,0x100,0x80,0xdc8,0xdc4,true},
    };
    for (const auto& x : samples) {
        EnginePrepass::Image im;
        im.pc = x.pc;
        if ((!x.depth || (mf & 8)) && (!p.memory(8,x.t,im.t,8) || !p.memory(10,x.s,im.s,4))) return false;
        c.psDescriptors[x.tp].assign(im.t,im.t+8);
        c.psDescriptors[x.sp].assign(im.s,im.s+4);
        c.images.push_back(im);
    }
    c.failure = MaterialWhy::fetch;
    uint32_t fetch[2];
    if (vs.fetchSgpr >= 15 || !v.get(vs.fetchSgpr,fetch,2) ||
        !materialFetch(uint64_t(fetch[0]) | (uint64_t(fetch[1]) << 32),vs,c.vertex,read)) return false;
    return true;
}
// Called outside guardedAll: shader-name locks and ring locks must never be jumped over by a
// guest-memory fault. probeRead guards each read here. Capture constants before returning to the
// engine, and publish only a finished immutable record (or an explicit failure for CHECK).
void captureMaterial(uint32_t id) {
    {
        std::lock_guard lock(gMaterialMutex);
        if (!gMaterials.empty()) gMaterials[id % kScenes].reset();
    }
    const auto scene = engineScene(id);
    if (!scene) return;
    const std::string& ps = shaderNameAt(scene->ps.code,probeRead);
    if (ps != "r_o1dst_m(vr)2ds.fxo" && ps.rfind("r_o1dst_m(vr)2ds.fxo +",0) != 0) return;
    auto c = std::make_shared<EngineMaterial>();
    c->id = id, c->scene = scene, c->psName = ps;
    c->decodeKey = materialKey(*scene);
    const auto claimed = claim(ps);
    c->pass = claimed.pass, c->role = claimed.role;
    c->vsName = shaderNameAt(scene->vs.code,probeRead);
    c->count = scene->count, c->indexAddr = scene->indexAddr;
    c->failure = MaterialWhy::shaders;
    if (c->vsName == "r_b1dst_a(vr)2d.fxo" || c->vsName.rfind("r_b1dst_a(vr)2d.fxo +",0) == 0) {
        c->failure = MaterialWhy::stages;
        if (scene->vs.ok && scene->ps.ok && scene->attributes) {
            c->failure = MaterialWhy::constants;
            if (!engineMaterialCheckOn() || materialDecode(*c,probeRead))
                c->failure = MaterialWhy::direct;
        }
    }
    std::lock_guard lock(gMaterialMutex);
    if (gMaterials.empty()) gMaterials.resize(kScenes);
    gMaterials[id % kScenes] = std::move(c);
}

uint64_t drawIndex(uint64_t ctx, uint64_t count, uint64_t first, uint64_t baseVertex, uint64_t r8, uint64_t r9) {
    const auto* frame = static_cast<const uint64_t*>(LPN_GUEST_FRAME());
    const uint64_t base = reinterpret_cast<uint64_t>(gBase);
    auto text = [&](uint64_t a) { return a >= base && a < base + kTextSize ? uint32_t(a - base) : 0u; };
    const uint32_t site = text(frame[1]);
    // The draw's origin as the wrapper would have seen it had eac430 run as the game's code (it
    // tail-calls the wrapper; called from here, the wrapper's return address is ours).
    Origin o;
    o.at[0] = site;
    const uint64_t* fp = reinterpret_cast<const uint64_t*>(frame[0]);
    for (int i = 1; i < 3 && fp && o.at[i - 1]; ++i) {
        const uint64_t f = reinterpret_cast<uint64_t>(fp), lo = reinterpret_cast<uint64_t>(frame);
        if (f <= lo || f - lo > (1u << 20) || (f & 7)) break;
        o.at[i] = text(fp[1]);
        fp = reinterpret_cast<const uint64_t*>(fp[0]);
    }
    tForcedOrigin = o;
    if (gProbe && site == 0x3700) probeScene(ctx);
    uint32_t scene = 0;
    static const bool prof = std::getenv("LPN_PROFILE") != nullptr;
    const auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // One fault guard for the whole capture, not one per read (the feed's captures cost the game's
    // threads ~3 us a draw read by read).
    // (feedClaimed outside it: the shader names take locks, which a fault must not skip.)
    if ((gSceneCheck || gFixedCheck || (gFeed && feedClaimed(ctx))) && site == 0x3700 &&
        !guardedAll([&] { scene = captureScene(ctx, uint32_t(count), uint32_t(first), uint32_t(baseVertex)); }))
        scene = 0, tSceneId = 0, tEngineCheckId = 0, tEngineFeedDrawId = 0;
    if (prof && scene) gFeedCaptureNs += uint64_t((std::chrono::steady_clock::now() - t0).count());
    if (gPrepass && site == 0x3700 && (displaySettingsNative() || gPrepassCheck)) capturePrepass(ctx, uint32_t(count), uint32_t(first), uint32_t(baseVertex));
    if (engineSite(site)) {
        const uint64_t s = at<uint64_t>(ctx + 0x320);
        EngineDraw d;
        d.site = site;
        d.stride = (at<uint32_t>(s + 0x298) >> 4) & 0xFFFF;
        d.vertexBase = at<uint64_t>(s + 0x288) + uint64_t(uint32_t(baseVertex)) * d.stride;
        // eac430: first << (1 + bit 31 of +0x690), plus its low bits and +0x688.
        const uint32_t ib = at<uint32_t>(s + 0x690);
        // In 32 bits, as eac475-eac477 compute it, then added to the 64-bit base.
        d.indexAddr = at<uint64_t>(s + 0x688) + uint32_t((uint32_t(first) << ((ib >> 31) + 1)) + (ib & 0x7FFFFFFF));
        d.count = uint32_t(count);
        for (int i = 0; i < 4; ++i) d.constants[i] = at<uint64_t>(s + 0x6c8 + 8 * i);
        d.view = at<uint64_t>(s + 0x20c8);
        d.vertexFormat = at<uint32_t>(s + 0x298);
        readAlphaInputs(ctx, s, d);
        // Three of each class (the alpha-tested class's textures are looked for too).
        static std::atomic<int> copies[2]{};
        const bool alphaClass = site == 0xa51b79 || site == 0xa51d37;
        if (copies[alphaClass].fetch_add(1) < 3) {
            d.context = std::make_shared<std::vector<uint8_t>>(0x400);
            d.state = std::make_shared<std::vector<uint8_t>>(0x4000);
            std::memcpy(d.context->data(), reinterpret_cast<const void*>(ctx), 0x400);
            std::memcpy(d.state->data(), reinterpret_cast<const void*>(s), 0x4000);
            if (const uint64_t t = at<uint64_t>(ctx + 0x68); t > 0x100000000ull && t < (1ull << 40)) {
                d.table = std::make_shared<std::vector<uint8_t>>(0x3000);
                struct Copy {
                    void* dst;
                    uint64_t src;
                } cp{d.table->data(), t};
                // Guarded: a table shorter than this at the end of a mapping must not crash the game.
                if (!guarded([](void* c) {
                        auto* k = static_cast<Copy*>(c);
                        std::memcpy(k->dst, reinterpret_cast<const void*>(k->src), 0x3000);
                    }, &cp))
                    d.table.reset();
            }
        }
        const bool opaqueClass = site == 0xa5177a || site == 0xa518fe;
        // The alpha-tested class needs the coordinates and texture as well; without them the
        // game's draw stays.
        const bool alpha = site == 0xa51b79 || site == 0xa51d37;
        if (gShadows && (opaqueClass || (alpha && d.uvKnown && d.textureSlot >= 0)) && displaySettingsNative()) {
            EngineCaster c;
            c.draw = d;
            c.vertices = at<uint32_t>(s + 0x294);
            c.index32 = (ib >> 31) != 0;
            c.alpha = alpha;
            const uint64_t view = d.view & 0xFFFFFFFFFFull;
            if (readGuestFloats(view, c.projection, 16) && readGuestFloats(view + 0x40, c.rotation, 12) &&
                readGuestFloats(view + 0x220, c.camera, 4)) {
                std::lock_guard lock(gCasterMutex);
                const uint32_t id = gNextCaster++;
                gCasters[id % kCasters] = c;
                gCasterIds[id % kCasters] = id;
                tEngineDrawId = id + 1;
            }
        } else if (gOn) {
            std::lock_guard lock(gMutex);
            if (gQueue.size() < kMaxQueued) gQueue.push_back(d);
        }
    }
    const bool timed = gTiming && engineSite(site);
    const bool captured = tEngineDrawId != 0;
    const int64_t t = timed ? nowNs() : 0;
    const uint64_t r = gDrawIndex(ctx, count, first, baseVertex, r8, r9);
    if (scene) {
        const auto t1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!guardedAll([&] { fetchInstalled(ctx); })) tSceneId = 0;
        if (engineMaterialOn() || engineMaterialCheckOn()) captureMaterial(scene - 1);
        if (prof) gFeedCaptureNs += uint64_t((std::chrono::steady_clock::now() - t1).count());
    }
    if (timed) {
        gDrawNs += uint64_t(nowNs() - t);
        ++(captured ? gDrawsCaptured : gDrawsGame);
    }
    tForcedOrigin = {}; // not left for another draw when this one wrote none
    tEngineDrawId = 0, tEnginePrepassId = 0, tEngineCheckId = 0, tEngineFeedDrawId = 0;
    return r;
}

} // namespace

std::atomic<bool> gMaterialAllowed{false};
void setEngineMaterialAllowed(bool on) { gMaterialAllowed.store(on,std::memory_order_relaxed); }
bool engineMaterialAllowed() { return gMaterialAllowed.load(std::memory_order_relaxed); }
bool engineMaterialCheckOn() {
    static const bool on = materialEnabled("LPN_ENGINE_MATERIAL_CHECK");
    return on;
}
bool engineMaterialOn() {
    static const bool on = materialEnabled("LPN_ENGINE_MATERIAL");
    return on && !engineMaterialCheckOn();
}
std::shared_ptr<const EngineMaterial> engineMaterial(uint32_t id) {
    std::lock_guard lock(gMaterialMutex);
    if (gMaterials.empty()) return nullptr;
    const auto& c = gMaterials[id % kScenes];
    return c && c->id == id ? c : nullptr;
}
bool EngineMaterialRecord::read(uint64_t address, void* out, size_t size) const {
    // The analyser may combine adjacent/overlapping loads. Copy only bytes captured at
    // this draw, and fail closed on a hole instead of consulting later guest constants.
    auto* dst = static_cast<uint8_t*>(out);
    while (size) {
        const Range* found = nullptr;
        for (const auto& r : ranges)
            if (address >= r.address && address-r.address < r.size) { found = &r; break; }
        if (!found) return false;
        const size_t at = size_t(address-found->address);
        const size_t n = std::min(size,found->size-at);
        std::memcpy(dst,memory.data()+found->offset+at,n);
        address += n, dst += n, size -= n;
    }
    return true;
}
bool engineMaterialOrdered(const EngineMaterial& source, const MaterialRead& read, EngineMaterialRecord& c) {
    // Analysis-walker owned. Four ways keep neighbouring objects from evicting each other;
    // records own their metadata, so eviction never invalidates queued recorder work.
    struct Cache {
        std::array<MaterialPlan,2048> plans;
        std::array<uint64_t,2048> ages{};
        uint64_t serial = 0, clock = 0;
    };
    static thread_local auto cache = std::make_unique<Cache>();
    auto& plans = cache->plans;
    auto& ages = cache->ages;
    const size_t set = (source.decodeKey & (plans.size()/4-1))*4;
    size_t slot = set;
    bool hit = false;
    for (size_t i = set; i < set+4; ++i) {
        if (plans[i].record.planId && plans[i].key == source.decodeKey &&
            materialStageEqual(plans[i].vs,source.scene->vs) &&
            materialStageEqual(plans[i].ps,source.scene->ps)) {
            slot = i, hit = true;
            break;
        }
        if (ages[i] < ages[slot]) slot = i;
    }
    auto& plan = plans[slot];
    const bool prof = materialProfile();
    uint64_t calls = 0, bytesRead = 0;
    struct ReadCounts {
        bool on; uint64_t& calls; uint64_t& bytes;
        ~ReadCounts() { if (on) { gMaterialReads += calls; gMaterialBytes += bytes; } }
    } counts{prof,calls,bytesRead};
    auto orderedRead = [&](uint64_t at, void* out, size_t bytes) {
        if (prof) ++calls, bytesRead += bytes;
        return read(at,out,bytes);
    };
    auto identify = [&] {
        c.source = &source, c.scene = source.scene.get();
        c.count = source.count, c.indexAddr = source.indexAddr;
    };
    identify();
    if (source.failure != MaterialWhy::direct) {
        c.planId = 0;
        c.failure = source.failure;
        return false;
    }
    if (hit) {
        if (c.planId != plan.record.planId) c = plan.record;
        identify();
        c.failure = MaterialWhy::constants;
        for (const auto& range : c.ranges)
            if (!orderedRead(range.address,c.memory.data()+range.offset,range.size)) {
                hit = false;
                if (prof) ++gMaterialGuardMisses;
                break; // a changed external descriptor may now point elsewhere; rebuild
            }
        // These are flags, external descriptor loads and every instruction/SMRD read of the
        // fetch program. A pointer staying equal does not make its contents invariant.
        for (const auto& guard : plan.guards)
            if (hit && std::memcmp(c.memory.data()+guard.offset,
                            plan.record.memory.data()+guard.offset,guard.size)) {
                hit = false;
                if (prof) ++gMaterialGuardMisses;
                break;
            }
        if (hit) {
            for (const auto& copy : plan.copies) {
                auto& data = copy.ps ? c.psData : c.vsData;
                auto& value = (copy.ps ? c.psLoads : c.vsLoads).value(copy.index);
                std::fill(value.begin(),value.end(),0);
                if (copy.bytes) std::memcpy(value.data(),c.memory.data()+copy.memory,copy.bytes);
                std::memcpy(data.data()+copy.data,value.data(),4u*copy.words);
            }
            c.failure = MaterialWhy::direct;
            ages[slot] = ++cache->clock;
            if (prof) ++gMaterialHits;
            return true;
        }
    }
    if (prof) ++gMaterialMisses;
    c.planId = 0;
    c.vsLoads.clear(), c.psLoads.clear();
    c.vsDescriptors.clear(), c.psDescriptors.clear();
    c.vsData.clear(), c.psData.clear();
    c.vsOffsets.clear(), c.psOffsets.clear();
    c.vertex.clear(), c.images.clear();
    c.ranges.clear(), c.memory.clear();
    c.failure = MaterialWhy::constants;
    // Keep miss scratch as well: a moving flag or a table miss must not allocate a trace.
    static thread_local MaterialTrace trace;
    trace.copies.clear(), trace.guards.clear(), trace.current = nullptr;
    const MaterialRead snapshot = [&](uint64_t at, void* out, size_t bytes) {
        if (bytes > UINT64_MAX-at || !orderedRead(at,out,bytes)) return false;
        c.ranges.push_back({at,c.memory.size(),bytes});
        if (trace.current) trace.current->address = at, trace.current->bytes = bytes;
        else trace.guards.push_back(c.ranges.back());
        const auto* p = static_cast<const uint8_t*>(out);
        c.memory.insert(c.memory.end(),p,p+bytes);
        return true;
    };
    if (!materialDecode(c,snapshot,&trace)) return false;
    c.vsLoads.seal(), c.psLoads.seal();
    c.vsDescriptors.seal(), c.psDescriptors.seal();
    c.vsOffsets.seal(), c.psOffsets.seal();
    // Union exactly the bytes the successful decode used. No rounding to pages, bridging
    // holes or reading whole buffers: out-of-bounds padding and fallbacks keep their meaning.
    static thread_local std::vector<EngineMaterialRecord::Range> ranges;
    static thread_local std::vector<uint8_t> memory;
    ranges.assign(c.ranges.begin(),c.ranges.end());
    std::sort(ranges.begin(),ranges.end(),[](const auto& a, const auto& b) { return a.address < b.address; });
    size_t n = 0;
    for (auto range : ranges) {
        if (n && range.address <= ranges[n-1].address+ranges[n-1].size) {
            auto& prev = ranges[n-1];
            prev.size = size_t(std::max(prev.address+prev.size,range.address+range.size)-prev.address);
        } else ranges[n++] = range;
    }
    ranges.resize(n);
    size_t total = 0;
    for (auto& range : ranges) {
        range.offset = total;
        total += range.size;
    }
    memory.resize(total);
    for (const auto& range : ranges)
        if (!c.read(range.address,memory.data()+range.offset,range.size)) return false;
    auto offset = [&](uint64_t address) {
        for (const auto& range : ranges)
            if (address >= range.address && address-range.address < range.size)
                return range.offset+size_t(address-range.address);
        return size_t(0); // all nonempty reads above are members of the union
    };
    for (auto& copy : trace.copies) {
        const auto& values = copy.ps ? c.psLoads : c.vsLoads;
        copy.index = size_t(values.find(copy.pc)-values.begin());
        if (copy.bytes) copy.memory = offset(copy.address);
    }
    for (auto& guard : trace.guards) guard.offset = offset(guard.address);
    std::sort(trace.guards.begin(),trace.guards.end(),[](const auto& a, const auto& b) { return a.offset < b.offset; });
    n = 0;
    for (auto guard : trace.guards) {
        if (n && guard.offset <= trace.guards[n-1].offset+trace.guards[n-1].size) {
            auto& prev = trace.guards[n-1];
            prev.size = std::max(prev.offset+prev.size,guard.offset+guard.size)-prev.offset;
        } else trace.guards[n++] = guard;
    }
    trace.guards.resize(n);
    c.ranges.swap(ranges), c.memory.swap(memory);
    c.planId = ++cache->serial;
    c.failure = MaterialWhy::direct;
    plan.key = source.decodeKey;
    plan.vs = source.scene->vs, plan.ps = source.scene->ps;
    plan.copies = trace.copies, plan.guards = trace.guards;
    plan.record = c;
    plan.record.source = nullptr, plan.record.scene = nullptr;
    ages[slot] = ++cache->clock;
    return true;
}
void engineMaterialNote(MaterialWhy why) { ++gMaterialCounts[size_t(why)]; }
void engineMaterialBuildTime(uint64_t ns) { gMaterialNs += ns; }
void engineMaterialDecodeTime(uint64_t ns) { gMaterialDecodeNs += ns; }
void engineMaterialResolveCounts(uint64_t bh, uint64_t bm, uint64_t ih, uint64_t im) {
    if (!materialProfile()) return;
    gMaterialBufferHits += bh, gMaterialBufferMisses += bm;
    gMaterialImageHits += ih, gMaterialImageMisses += im;
}
EngineMaterialProfile takeEngineMaterialProfile() {
    EngineMaterialProfile p;
    for (size_t i = 0; i < kMaterialWhyCount; ++i) p.draws[i] = gMaterialCounts[i].exchange(0);
    p.buildNs = gMaterialNs.exchange(0);
    p.decodeNs = gMaterialDecodeNs.exchange(0);
    p.decodeHits = gMaterialHits.exchange(0), p.decodeMisses = gMaterialMisses.exchange(0);
    p.guardMisses = gMaterialGuardMisses.exchange(0);
    p.readCalls = gMaterialReads.exchange(0), p.readBytes = gMaterialBytes.exchange(0);
    p.bufferHits = gMaterialBufferHits.exchange(0), p.bufferMisses = gMaterialBufferMisses.exchange(0);
    p.imageHits = gMaterialImageHits.exchange(0), p.imageMisses = gMaterialImageMisses.exchange(0);
    return p;
}

bool engineSite(uint32_t origin) {
    for (uint32_t s : kSites)
        if (origin == s) return true;
    return false;
}

bool takeEngineDraw(EngineDraw& out) {
    std::lock_guard lock(gMutex);
    if (gQueue.empty()) return false;
    out = gQueue.front();
    gQueue.pop_front();
    return true;
}

bool engineCheckOn() { return gOn && !gShadows; }
bool engineSceneCheckOn() { return gSceneCheck; }
bool engineFixedCheckOn() { return gFixedCheck; }
bool enginePrepassOn() { return gPrepass; }
bool enginePrepassCheckOn() { return gPrepassCheck; }
std::atomic<bool> gPrepassAllowed{false};
void setEnginePrepassAllowed(bool on) { gPrepassAllowed.store(on, std::memory_order_relaxed); }
bool enginePrepassUsable(uint32_t id, uint32_t count, uint64_t indexAddr) {
    if (!gPrepassAllowed.load(std::memory_order_relaxed)) return false;
    const auto c = enginePrepass(id);
    return c && c->count == count && c->indexAddr == indexAddr;
}
std::shared_ptr<const EnginePrepass> enginePrepass(uint32_t id) {
    std::lock_guard lock(gPrepassMutex);
    return gPrepassIds[id % gPrepassIds.size()] == id ? gPrepasses[id % gPrepasses.size()] : nullptr;
}
bool engineFeedOn() { return gFeed; }
void engineFeedDrawSeen(bool agreed) {
    static std::atomic<uint64_t> seen{0}, differ{0};
    const uint64_t n = ++seen, d = agreed ? differ.load() : ++differ;
    if ((n & (n - 1)) == 0 && n >= 1024)
        std::fprintf(stderr, "[native] engine feed: %llu draws made from the captures, %llu disagreed with the game's arguments\n",
                     (unsigned long long)n, (unsigned long long)d);
}
uint64_t engineFeedCaptureNs() { return gFeedCaptureNs.load(std::memory_order_relaxed); }
void engineTableAfter(uint64_t out[2]) { out[0] = gTableAfter[0], out[1] = gTableAfter[1]; }
bool feedRead(uint64_t addr, void* dst, size_t size) {
    const uint64_t off = addr - kFeedBase;
    const uint32_t generation = uint32_t(off >> kFeedGenerationShift);
    const uint64_t in = off & ((1ull << kFeedGenerationShift) - 1);
    const uint32_t slot = uint32_t(in / kFeedCaptureBytes);
    const uint32_t stage = uint32_t(in / kFeedStageBytes) & 1;
    const uint64_t at = in % kFeedStageBytes;
    if (slot >= kScenes || generation > 0xFF) return false;
    std::shared_ptr<const EngineSceneDraw> e;
    {
        std::lock_guard lock(sceneMutex(slot));
        if (((gSceneIds[slot] / kScenes) & 0xFF) != generation) return false;
        e = gScenes[slot];
    }
    if (!e) return false;
    const std::vector<uint32_t>& t = stage ? e->ps.table : e->vs.table;
    if (at + size > 4ull * t.size()) return false;
    std::memcpy(dst, reinterpret_cast<const uint8_t*>(t.data()) + at, size);
    return true;
}
std::shared_ptr<const EngineSceneDraw> engineScene(uint32_t id) {
    std::lock_guard lock(sceneMutex(id % kScenes));
    return gSceneIds[id % kScenes] == id ? gScenes[id % kScenes] : nullptr;
}
bool engineShadowsOn() { return gShadows; }

bool engineCaster(uint32_t id, EngineCaster& out) {
    std::lock_guard lock(gCasterMutex);
    if (gCasterIds[id % kCasters] != id) return false;
    out = gCasters[id % kCasters];
    return true;
}

bool installEngineCapture(Module& eboot) {
    auto on = [](const char* name) {
        const char* e = std::getenv(name);
        return e && *e && *e != '0';
    };
    // On by default (with Native Renderer on, checked at each draw); LPN_ENGINE_SHADOWS=0 turns it off.
    // LPN_ENGINE_CHECK alone checks the game's draws instead, which then still run.
    const char* es = std::getenv("LPN_ENGINE_SHADOWS");
    const bool check = on("LPN_ENGINE_CHECK");
    gShadows = es ? *es && *es != '0' : !check;
    gProbe = on("LPN_ENGINE_PROBE");
    gSceneCheck = on("LPN_ENGINE_SCENE_CHECK");
    gFixedCheck = on("LPN_ENGINE_FIXED_CHECK");
    // On by default too (checked 1.34M draws, 0 differ); LPN_ENGINE_PREPASS=0 turns it off.
    const char* ep = std::getenv("LPN_ENGINE_PREPASS");
    gPrepass = ep ? *ep && *ep != '0' : !check;
    gPrepassCheck = on("LPN_ENGINE_PREPASS_CHECK");
    gPrepass = gPrepass || gPrepassCheck;
    // On by default too (fps as without it once its tables were served from the captures);
    // LPN_ENGINE_FEED=0 turns it off.
    const char* ef = std::getenv("LPN_ENGINE_FEED");
    gFeed = ef ? *ef && *ef != '0' : !check;
    if (gFixedCheck) gPrepass = gPrepassCheck = false; // retain game draws and scene capture ids
    if (gPrepassCheck) gSceneCheck = gFeed = false; // its NOP carries the prepass capture's id
    if (!check && !gShadows && !gProbe && !gSceneCheck && !gFixedCheck && !gPrepass && !gFeed) return false;
    // push rbp; mov rbp, rsp; push r15; push r14; push rbx; push rax; mov eax, ecx
    gTiming = on("LPN_ENGINE_TIMING");
    std::vector<Hook> hooks = {
        {kDrawIndex, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x89, 0xc8}, guestHook<&drawIndex>(),
         reinterpret_cast<void**>(&gDrawIndex)},
    };
    // Share the commit trampoline: installing the same PC twice loses the original.
    if (gFixedCheck || gFeed || gTiming)
        hooks.push_back({0xe61ae0,
                         {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53},
                         guestHook<&commit>(), reinterpret_cast<void**>(&gCommit)});
    if (gTiming)
        hooks.push_back({0xa51d90,
                         {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53},
                         guestHook<&casterLoop>(), reinterpret_cast<void**>(&gCasterLoop)});
    gBase = eboot.base();
    if (!installHooks(gBase, hooks.data(), hooks.size(), "engine")) {
        gFixedCheck = gTiming = false;
        return false;
    }
    gOn = true;
    if (gTiming) std::fprintf(stderr, "[native] engine timing: the stage caster loop is timed (LPN_ENGINE_TIMING)\n");
    if (gFixedCheck) std::fprintf(stderr, "[native] engine capture: list fixed state is checked against the game's draws (LPN_ENGINE_FIXED_CHECK)\n");
    if (gShadows) std::fprintf(stderr, "[native] engine capture: the stage's opaque shadow casters are drawn from the engine (LPN_ENGINE_SHADOWS)\n");
    if (gFeed) std::fprintf(stderr, "[native] engine capture: the material and character draws are analysed from the engine's user data (LPN_ENGINE_FEED)\n");
    if (gPrepassCheck) std::fprintf(stderr, "[native] engine capture: the prepass captures are checked against the game's draws (LPN_ENGINE_PREPASS_CHECK)\n");
    else if (gPrepass) std::fprintf(stderr, "[native] engine capture: the prepass is drawn from the engine (LPN_ENGINE_PREPASS)\n");
    else std::fprintf(stderr, "[native] engine capture: checking the stage shadow casters against their draws (LPN_ENGINE_CHECK)\n");
    return true;
}

} // namespace host::native
