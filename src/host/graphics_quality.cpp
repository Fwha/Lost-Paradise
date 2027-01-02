#include "host/graphics_quality.h"

#include "formats/par.h"
#include "gcn/decoder.h"
#include "host/display_settings.h"
#include "host/guest_abi.h"
#include "host/hooks.h"
#include "host/kernel.h"
#include "host/module.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <vector>

namespace host {

namespace fs = std::filesystem;

namespace {

// The render target table (0x23a31e0, entries of 0x60 bytes, the name 0x20 bytes in) is filled in
// at boot by 0x98cd60, one `movw $imm16, disp32(%rbx)` per width and height. The shadow maps are
// entries 102-117: eRT_INDEX_DEPTH_1024x1024_0S..7S and their colour maps
// eRT_INDEX_COLOR_1024x1024_0S..7S, set at 0x98d48c-0x98d5a3 (9 bytes an instruction, width then
// height, the immediate 7 bytes in).
constexpr uint32_t kShadowSizeCode = 0x98d48c;
constexpr int kShadowStores = 32;
constexpr uint32_t kFirstShadowEntry = 102;

// The shadow code's own idea of the map size, picked by the shadow manager's index at +0x29d0
// (0: 1024, 1: 2048, a mode the game has but leaves off): the cascade viewport rects at
// 0x1fd70c0 and 0x1fd70a0 (x, y, w, h per index), the size the receivers' texel step is taken
// from at 0x1fd71e4, and the 2x2 atlas of 512x512 tiles in a 1024 map at 0x1fd7210 (character
// maps). Index 0's entries are rewritten to the new size.
struct ShadowTable {
    uint32_t at;
    int count;
    int32_t was[16];
};
const ShadowTable kShadowTables[] = {
    {0x1fd70a0, 4, {0, 0, 1024, 1024}},
    {0x1fd70c0, 4, {0, 0, 1024, 1024}},
    {0x1fd71e4, 2, {1024, 2048}},
    {0x1fd7210, 16, {0, 0, 512, 512, 512, 0, 1024, 512, 0, 512, 512, 1024, 512, 512, 1024, 1024}},
};

} // namespace

bool patchShadowMaps(Module& eboot, int size) {
    if (size == 1024 || size <= 0) return true;
    uint8_t* text = eboot.base();
    bool ok = true;
    for (int i = 0; i < kShadowStores; ++i) {
        const uint8_t* p = text + kShadowSizeCode + i * 9;
        const uint32_t disp = (kFirstShadowEntry + i / 2) * 0x60 + (i % 2) * 2;
        uint32_t d;
        std::memcpy(&d, p + 3, 4);
        ok = ok && p[0] == 0x66 && p[1] == 0xC7 && p[2] == 0x83 && d == disp && p[7] == 0x00 && p[8] == 0x04;
    }
    for (const ShadowTable& t : kShadowTables)
        ok = ok && std::memcmp(text + t.at, t.was, size_t(t.count) * 4) == 0;
    if (!ok) {
        std::fprintf(stderr, "[graphics] unexpected eboot shadow code or tables: shadow maps left at 1024\n");
        return false;
    }
    for (int i = 0; i < kShadowStores; ++i) {
        uint8_t* p = text + kShadowSizeCode + i * 9;
        p[7] = uint8_t(size), p[8] = uint8_t(size >> 8);
    }
    for (const ShadowTable& t : kShadowTables) {
        // Index 0 (the first rect, or the first size) only; the atlas is scaled whole.
        const int n = t.at == 0x1fd7210 ? 16 : t.at == 0x1fd71e4 ? 1 : 4;
        for (int k = 0; k < n; ++k) {
            const int32_t v = t.was[k] * size / 1024;
            std::memcpy(text + t.at + k * 4, &v, 4);
        }
    }
    std::fprintf(stderr, "[graphics] shadow maps %dx%d (the game's: 1024x1024)\n", size, size);
    return true;
}

bool patchDrawDistance(Module& eboot, int choice) {
    if (choice == 1) return true;
    // mov %rax,0x10(%rsp); call 0xa4ce20; cmp $0x2,%eax; mov 0x20(%rsp),%r9; mov 0x10(%rsp),%rax;
    // mov %ebx,%r10d; ja +7
    constexpr uint32_t kAt = 0xa4c230;
    static const uint8_t kWas[] = {0xe8, 0xeb, 0x0b, 0x00, 0x00, 0x83, 0xf8, 0x02, 0x4c, 0x8b, 0x4c, 0x24, 0x20,
                                   0x48, 0x8b, 0x44, 0x24, 0x10, 0x41, 0x89, 0xda, 0x77, 0x07};
    uint8_t* p = eboot.base() + kAt;
    if (std::memcmp(p, kWas, sizeof kWas) != 0) {
        std::fprintf(stderr, "[graphics] unexpected eboot area streaming code: draw distance left as it is\n");
        return false;
    }
    p[7] = choice == 0 ? 1 : 4; // the last ring the game streams in full detail (5: not listed)
    std::fprintf(stderr, "[graphics] draw distance: full-detail areas to ring %d (the game's: 2)\n", p[7]);
    return true;
}

namespace {

// 0x4889c0 makes the instance (0xa596a0, into +0x18) of an area's animated model once its
// resource (+0x10) has loaded (byte 0xa == 1). The resource (vtable 0x2308038) makes its model
// (+0x148) in steps kept at +0x35f. Step 6 is "could not be made", but its ready check (0x474c60)
// answers yes there too, so that the area does not wait forever, and the instance then reads the
// missing model: the crash at 0xa59708 in issue #215. All else that uses the instance checks for
// none, as after a failed file read, so none is made here. An area goes through this once: the
// model stays out until the area is loaded again.
constexpr uint32_t kMakeAreaModel = 0x4889c0;
void (LPN_GUEST* gMakeAreaModel)(uint8_t*) = nullptr;
std::atomic<int> gSkipsLogged{0};

uint8_t* pointerAt(const uint8_t* p) {
    uint8_t* v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

void makeAreaModel(uint8_t* self) {
    const uint8_t* res = pointerAt(self + 0x10);
    if (res && res[0xa] == 1 && !pointerAt(self + 0x18)) {
        const uint8_t* model = pointerAt(res + 0x148);
        if (!model || !pointerAt(model + 8)) {
            if (gSkipsLogged.fetch_add(1) < 16)
                std::fprintf(stderr, "[graphics] area model \"%.259s\" could not be made (step %d, %s): left out\n",
                             reinterpret_cast<const char*>(res + 0x154), res[0x35f], model ? "no mesh" : "no model");
            return;
        }
    }
    gMakeAreaModel(self);
}

} // namespace

bool guardAreaModels(Module& eboot) {
    // push %rbp; mov %rsp,%rbp; push %r15; push %r14; push %rbx; sub $0x28,%rsp
    const Hook hook{kMakeAreaModel, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x48, 0x83, 0xec, 0x28},
                    guestHook<&makeAreaModel>(), reinterpret_cast<void**>(&gMakeAreaModel)};
    return installHooks(eboot.base(), &hook, 1, "graphics");
}

bool patchCrowdSize(Module& eboot, int size) {
    if (size >= 255 || size <= 0) return true;
    // movl $0xff,0x5484(%r15); mov $0x7f,%eax
    constexpr uint32_t kAt = 0xcf98f4;
    static const uint8_t kWas[] = {0x41, 0xc7, 0x87, 0x84, 0x54, 0x00, 0x00, 0xff, 0x00,
                                   0x00, 0x00, 0xb8, 0x7f, 0x00, 0x00, 0x00};
    uint8_t* p = eboot.base() + kAt;
    if (std::memcmp(p, kWas, sizeof kWas) != 0) {
        std::fprintf(stderr, "[graphics] unexpected eboot wanderer code: crowd size left as it is\n");
        return false;
    }
    const int32_t full = size, half = size / 2;
    std::memcpy(p + 7, &full, 4);
    std::memcpy(p + 12, &half, 4);
    std::fprintf(stderr, "[graphics] crowd: at most %d passers-by (the game's: 255)\n", size);
    return true;
}

bool patchCrowdLod(Module& eboot, double scale) {
    if (scale == 1.0 || scale <= 0) return true;
    constexpr uint32_t kAt = 0x2008580;
    const float was[8] = {225, 225, 225, 225, 2500, 2500, 2500, 2500};
    uint8_t* p = eboot.base() + kAt;
    if (std::memcmp(p, was, sizeof was) != 0) {
        std::fprintf(stderr, "[graphics] unexpected eboot crowd LoD distances: left as they are\n");
        return false;
    }
    float now[8];
    for (int i = 0; i < 8; ++i) now[i] = float(was[i] * scale * scale);
    std::memcpy(p, now, sizeof now);
    std::fprintf(stderr, "[graphics] crowd LoD: full detail to %.0f m, reduced to %.0f m (the game's: 15, 50)\n",
                 15 * scale, 50 * scale);
    return true;
}

namespace {

constexpr uint8_t kProgramStart[4] = {0xff, 0x03, 0xeb, 0xbe}; // s_mov_b32 vcc_hi, <literal>

// Rewrites the pixel shader programs of one SSAO entry (ssaoEntry) to export 1.0 (no
// occlusion) in every channel, in the format of their own export. Returns how many it changed.
int whiteOut(std::vector<uint8_t>& d) {
    int changed = 0;
    for (size_t o = 0; o + 16 <= d.size(); o += 4) {
        if (std::memcmp(&d[o], kProgramStart, 4) != 0) continue;
        const size_t avail = (d.size() - o) / 4;
        std::vector<uint32_t> code(avail);
        std::memcpy(code.data(), &d[o], avail * 4);
        // The program's colour exports (mrt0-7) up to its s_endpgm, and where that ends.
        size_t pc = 0, end = 0;
        std::vector<gcn::Instruction> exports;
        while (pc < avail) {
            const gcn::Instruction in = gcn::decode(&code[pc], avail - pc);
            if (in.format == gcn::Format::Unknown) break;
            if (in.format == gcn::Format::EXP && ((in.words[0] >> 4) & 0x3F) < 8) exports.push_back(in);
            pc += in.size / 4;
            if (gcn::isEndProgram(in)) {
                end = pc;
                break;
            }
        }
        if (exports.empty() || !end) continue; // a vertex shader
        // One colour target, exported the same way everywhere.
        bool same = true;
        for (const gcn::Instruction& e : exports) same = same && e.words[0] == exports[0].words[0];
        const uint32_t exp0 = exports[0].words[0];
        if (!same || ((exp0 >> 4) & 0x3F) != 0 || end < 7) continue;
        const bool compressed = (exp0 >> 10) & 1;
        // s_mov_b32 vcc_hi, <literal> stays; then
        //   v_mov_b32 v0, 1.0 (or the literal 0x3c003c00, two halves of 1.0, for a packed export)
        //   exp mrt0 v0 v0 v0 v0 (its own target mask, compr, done and vm bits)
        //   s_endpgm
        std::vector<uint32_t> now = {code[0], code[1]};
        if (compressed) now.insert(now.end(), {0x7E0002FFu, 0x3C003C00u});
        else now.push_back(0x7E0002F2u);
        now.insert(now.end(), {exp0, 0u, 0xBF810000u});
        if (now.size() > end) continue;
        std::memcpy(&d[o], now.data(), now.size() * 4);
        ++changed;
        o += end * 4 - 4;
    }
    return changed;
}

bool endsWith(const std::string& s, const char* tail) {
    const size_t n = std::strlen(tail);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if (std::tolower(static_cast<unsigned char>(s[s.size() - n + i])) != tail[i]) return false;
    return true;
}

// Bump when whiteOut changes, so older copies are made again.
constexpr int kVersion = 2;

// The SSAO term's programs, and the passes that only carry it on (blurred, upsampled, blended
// with the frames before): all export "no occlusion" with SSAO off, so they cost next to nothing.
bool ssaoEntry(const std::string& name) {
    return name.rfind("fx_ssao_test", 0) == 0 || name == "ps_ssao_blur.pso" || name == "ps_ssao_upsampling.pso" ||
           name == "fx_ssao_temporal_filter.fxo";
}

} // namespace

std::string graphicsFile(const std::string& path) {
    if (!endsWith(path, "data/shader/sh_devil_ps4.par")) return path;
    // Decided once, at boot, like the rest of the game's shader setup.
    static const bool ssao = displaySettings().ssao;
    if (ssao) return path;
    static std::mutex m;
    std::lock_guard lock(m);
    static std::string done, result;
    if (done == path) return result;
    done = path, result = path;

    std::error_code ec;
    const fs::path dir = fs::path(process().dataDir) / "graphics";
    char name[64];
    std::snprintf(name, sizeof name, "no-ssao-v%d-%016llx.par", kVersion,
                  (unsigned long long)std::hash<std::string>{}(path));
    const fs::path copy = dir / name;
    const auto srcTime = fs::last_write_time(path, ec);
    if (!ec && fs::exists(copy, ec) && fs::last_write_time(copy, ec) >= srcTime && !ec) return result = copy.string();

    std::ifstream in(path, std::ios::binary);
    const std::vector<uint8_t> par(std::istreambuf_iterator<char>(in), {});
    std::string err;
    auto ar = formats::ParArchive::parse(par, &err);
    if (!ar) {
        std::fprintf(stderr, "[graphics] cannot read %s: %s (SSAO stays on)\n", path.c_str(), err.c_str());
        return result;
    }
    std::vector<std::pair<size_t, std::vector<uint8_t>>> changed;
    int programs = 0;
    for (size_t k = 0; k < ar->files().size(); ++k) {
        const formats::ParFile& f = ar->files()[k];
        if (!ssaoEntry(f.name)) continue;
        std::vector<uint8_t> data;
        if (!ar->read(f, data, &err)) continue;
        if (const int n = whiteOut(data)) programs += n, changed.emplace_back(k, std::move(data));
    }
    if (changed.empty()) {
        std::fprintf(stderr, "[graphics] no SSAO programs found in %s (SSAO stays on)\n", path.c_str());
        return result;
    }
    const std::vector<uint8_t> out = formats::replaceParFiles(par, changed);
    fs::create_directories(dir, ec);
    const fs::path tmp = copy.string() + ".tmp";
    {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
        if (!o) {
            std::fprintf(stderr, "[graphics] cannot write %s (SSAO stays on)\n", tmp.string().c_str());
            return result;
        }
    }
    fs::rename(tmp, copy, ec);
    if (ec) {
        std::fprintf(stderr, "[graphics] cannot write %s: %s (SSAO stays on)\n", copy.string().c_str(), ec.message().c_str());
        return result;
    }
    std::fprintf(stderr, "[graphics] SSAO off: %d programs in %zu entries of %s\n", programs, changed.size(), path.c_str());
    return result = copy.string();
}

} // namespace host
