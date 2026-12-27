// The sceGnm* packet helpers: each writes PM4 into the caller's buffer as (cmd, numDwords, ...)
// and pads whatever it doesn't use with a NOP so the buffer keeps the exact size the game
// reserved. Formats follow what the PS4 driver emits for the same calls.
#include "host/gpu/registers.h"
#include "host/hle.h"
#include "host/memory.h"
#include "host/mman.h"
#include "host/kernel.h"
#include "host/pm4.h"
#include "host/native/draw_origin.h"
#include "host/native/engine_capture.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace host {

namespace {

using namespace gpu;

class Writer {
public:
    Writer(uint32_t* cmd, uint32_t size) : p_(cmd), end_(cmd ? cmd + size : nullptr) {}

    bool packet(uint32_t op, std::initializer_list<uint32_t> body, bool compute = false) {
        const uint32_t n = uint32_t(body.size());
        if (!p_ || p_ + n + 1 > end_) return ok_ = false;
        *p_++ = (3u << 30) | ((n - 1) << 16) | (op << 8) | (compute ? 2u : 0u);
        for (uint32_t v : body) *p_++ = v;
        return true;
    }
    template <typename... V> void ctx(uint32_t reg, V... v) { packet(kOpSetContextReg, {reg, uint32_t(v)...}); }
    template <typename... V> void sh(uint32_t reg, V... v) { packet(kOpSetShReg, {reg, uint32_t(v)...}); }
    template <typename... V> void shCompute(uint32_t reg, V... v) { packet(kOpSetShReg, {reg, uint32_t(v)...}, true); }

    // A draw's origin (native/draw_origin.h) as a NOP ahead of it, when its wrapper's hook left one
    // and the space reserved holds `need` more dwords after it.
    void origin(uint32_t need) {
        native::Origin& o = native::tPendingOrigin;
        if (!o.at[0]) return;
        if (p_ && p_ + 4 + need <= end_) {
            *p_++ = (3u << 30) | (2u << 16) | (kOpNop << 8);
            for (uint32_t a : o.at) *p_++ = native::kOriginTag | (a & ~native::kOriginMask);
        }
        o = {};
    }

    // Pad the rest of the reserved space. Returns 0 (s_ok) like the driver, or -1 on overflow.
    int32_t finish(const char* fn) {
        if (!ok_) {
            std::fprintf(stderr, "[gnm] %s: reserved space too small\n", fn);
            return -1;
        }
        if (p_ && end_ > p_) writePm4Nop(p_, uint32_t(end_ - p_));
        return 0;
    }

private:
    uint32_t* p_;
    uint32_t* end_;
    bool ok_ = true;
};

// Draw initiator: SOURCE_SELECT (bits 1:0) = 0 DMA (indexed), 2 auto-index; USE_OPAQUE bit 3.
constexpr uint32_t kSourceDma = 0, kSourceAuto = 2, kUseOpaque = 0x8;

int32_t sceGnmDrawIndex(uint32_t* cmd, uint32_t size, uint32_t count, uint64_t indexAddr, uint32_t, uint32_t) {
    Writer w(cmd, size);
    if (const uint32_t id = native::tEngineDrawId) { // the renderer draws the engine's capture here
        native::tEngineDrawId = 0;
        native::tPendingOrigin = {};
        w.packet(kOpNop, {native::kEngineTag, id - 1});
        return w.finish(__func__);
    }
    if (const uint32_t id = native::tEnginePrepassId) { // LPN_ENGINE_PREPASS: the renderer draws the capture here
        native::tEnginePrepassId = 0, native::tEngineCheckId = 0;
        native::tPendingOrigin = {};
        // With the draw's own arguments, for drawing it as it was when the capture cannot be.
        w.packet(kOpNop, {native::kEnginePrepassTag, id - 1, count, uint32_t(indexAddr), uint32_t(indexAddr >> 32)});
        return w.finish(__func__);
    }
    if (const uint32_t id = native::tEngineFeedDrawId) { // LPN_ENGINE_FEED: the draw made from the capture
        native::tEngineFeedDrawId = 0, native::tEngineCheckId = 0;
        native::tPendingOrigin = {};
        w.packet(kOpNop, {native::kEngineFeedDrawTag, id - 1, count, uint32_t(indexAddr), uint32_t(indexAddr >> 32)});
        return w.finish(__func__);
    }
    if (const uint32_t id = native::tEngineCheckId) { // LPN_ENGINE_SCENE_CHECK: the engine's description ahead of the draw
        native::tEngineCheckId = 0;
        native::tPendingOrigin = {};
        w.packet(kOpNop, {native::kEngineCheckTag, id - 1});
    }
    w.origin(6);
    w.packet(kOpDrawIndex2, {0x7FFFFFFF, uint32_t(indexAddr), uint32_t(indexAddr >> 32), count, kSourceDma});
    return w.finish(__func__);
}
int32_t sceGnmDrawIndexAuto(uint32_t* cmd, uint32_t size, uint32_t count, uint32_t) {
    Writer w(cmd, size);
    w.origin(3);
    w.packet(kOpDrawIndexAuto, {count, kSourceAuto});
    return w.finish(__func__);
}
int32_t sceGnmDrawIndexOffset(uint32_t* cmd, uint32_t size, uint32_t offset, uint32_t count, uint32_t) {
    Writer w(cmd, size);
    w.packet(kOpDrawIndexOffset2, {0x7FFFFFFF, offset, count, kSourceDma});
    return w.finish(__func__);
}
int32_t sceGnmDrawOpaqueAuto(uint32_t* cmd, uint32_t size, uint32_t) {
    Writer w(cmd, size);
    w.packet(kOpDrawIndexAuto, {0, kSourceAuto | kUseOpaque});
    return w.finish(__func__);
}
// Indirect draws read their arguments from a buffer bound with SET_BASE; the user-data
// slots receive the base vertex / instance. Body: offset, base-vertex reg, instance reg, initiator.
int32_t sceGnmDrawIndexIndirect(uint32_t* cmd, uint32_t size, uint32_t dataOffset, uint32_t stage,
                                uint32_t vertexSgpr, uint32_t instanceSgpr, uint32_t) {
    (void)stage; // the game only draws with a plain VS pipeline (no LS/ES), whose user data is VS
    const uint32_t userData = sh::kSpiShaderUserDataVs;
    Writer w(cmd, size);
    w.packet(kOpDrawIndexIndirect, {dataOffset, userData + vertexSgpr, userData + instanceSgpr, kSourceDma});
    return w.finish(__func__);
}
int32_t sceGnmDrawIndirect(uint32_t* cmd, uint32_t size, uint32_t dataOffset, uint32_t stage, uint32_t vertexSgpr,
                           uint32_t instanceSgpr, uint32_t) {
    (void)stage; // the game only draws with a plain VS pipeline (no LS/ES), whose user data is VS
    const uint32_t userData = sh::kSpiShaderUserDataVs;
    Writer w(cmd, size);
    w.packet(kOpDrawIndirect, {dataOffset, userData + vertexSgpr, userData + instanceSgpr, kSourceAuto});
    return w.finish(__func__);
}

int32_t sceGnmDispatchDirect(uint32_t* cmd, uint32_t size, uint32_t x, uint32_t y, uint32_t z, uint32_t mode) {
    Writer w(cmd, size);
    w.packet(kOpDispatchDirect, {x, y, z, mode | 1 /*COMPUTE_SHADER_EN*/}, true);
    return w.finish(__func__);
}
int32_t sceGnmDispatchIndirect(uint32_t* cmd, uint32_t size, uint32_t dataOffset, uint32_t mode) {
    Writer w(cmd, size);
    w.packet(kOpDispatchIndirect, {dataOffset, mode | 1}, true);
    return w.finish(__func__);
}

// --- shader stages ----------------------------------------------------------------------

struct VsStageRegisters {
    uint32_t pgmLo, pgmHi, rsrc1, rsrc2, vsOutConfig, posFormat, clVsOutCntl;
};
struct PsStageRegisters {
    uint32_t pgmLo, pgmHi, rsrc1, rsrc2, zFormat, colFormat, inputEna, inputAddr, inControl, barycCntl,
        dbShaderControl, cbShaderMask;
};
struct CsStageRegisters {
    uint32_t pgmLo, pgmHi, rsrc1, rsrc2, numThreadX, numThreadY, numThreadZ;
};
struct EsStageRegisters {
    uint32_t pgmLo, pgmHi, rsrc1, rsrc2;
};
struct GsStageRegisters {
    uint32_t pgmLo, pgmHi, rsrc1, rsrc2, strmoutConfig, outPrimType, instanceCnt;
};

// A fetch-shader modifier replaces the VGPR/SGPR counts in RSRC1.
uint32_t applyModifier(uint32_t rsrc1, uint32_t modifier) {
    return modifier ? (rsrc1 & 0xFCFFFC00u) | modifier : rsrc1;
}

int32_t sceGnmSetVsShader(uint32_t* cmd, uint32_t size, const VsStageRegisters* vs, uint32_t modifier) {
    Writer w(cmd, size);
    if (vs) {
        w.sh(sh::kSpiShaderPgmLoVs, vs->pgmLo, vs->pgmHi);
        w.sh(sh::kSpiShaderPgmRsrc1Vs, applyModifier(vs->rsrc1, modifier), vs->rsrc2);
        w.ctx(ctx::kSpiVsOutConfig, vs->vsOutConfig);
        w.ctx(ctx::kSpiShaderPosFormat, vs->posFormat);
        w.ctx(ctx::kPaClVsOutCntl, vs->clVsOutCntl);
    }
    return w.finish(__func__);
}
int32_t sceGnmUpdateVsShader(uint32_t* cmd, uint32_t size, const VsStageRegisters* vs, uint32_t modifier) {
    return sceGnmSetVsShader(cmd, size, vs, modifier);
}

// The export shader (ES) of a geometry shader pipeline: a vertex shader writing the ES-GS ring.
int32_t sceGnmSetEsShader(uint32_t* cmd, uint32_t size, const EsStageRegisters* es, uint32_t modifier) {
    Writer w(cmd, size);
    if (es) {
        w.sh(sh::kSpiShaderPgmLoEs, es->pgmLo, es->pgmHi);
        w.sh(sh::kSpiShaderPgmLoEs + 2, applyModifier(es->rsrc1, modifier), es->rsrc2);
    }
    return w.finish(__func__);
}
// The geometry shader (GS): reads the ES-GS ring, writes the GS-VS ring that the copy shader (a
// VS, set with sceGnmSetVsShader) turns into vertices.
int32_t sceGnmSetGsShader(uint32_t* cmd, uint32_t size, const GsStageRegisters* gs) {
    Writer w(cmd, size);
    if (gs) {
        w.sh(sh::kSpiShaderPgmLoGs, gs->pgmLo, gs->pgmHi);
        w.sh(sh::kSpiShaderPgmLoGs + 2, gs->rsrc1, gs->rsrc2);
        w.ctx(ctx::kVgtStrmoutConfig, gs->strmoutConfig);
        w.ctx(ctx::kVgtGsOutPrimType, gs->outPrimType);
        w.ctx(ctx::kVgtGsInstanceCnt, gs->instanceCnt);
    }
    return w.finish(__func__);
}
int32_t sceGnmUpdateGsShader(uint32_t* cmd, uint32_t size, const GsStageRegisters* gs) {
    return sceGnmSetGsShader(cmd, size, gs);
}

int32_t sceGnmSetPsShader350(uint32_t* cmd, uint32_t size, const PsStageRegisters* ps) {
    Writer w(cmd, size);
    if (!ps) { // pixel shader disabled
        w.sh(sh::kSpiShaderPgmLoPs, 0u, 0u);
        w.ctx(ctx::kSpiShaderZFormat, 0u, 0u);
        w.ctx(ctx::kCbShaderMask, 0u);
    } else {
        w.sh(sh::kSpiShaderPgmLoPs, ps->pgmLo, ps->pgmHi);
        w.sh(sh::kSpiShaderPgmRsrc1Ps, ps->rsrc1, ps->rsrc2);
        w.ctx(ctx::kSpiShaderZFormat, ps->zFormat, ps->colFormat);
        w.ctx(ctx::kSpiPsInputEna, ps->inputEna, ps->inputAddr);
        w.ctx(ctx::kSpiPsInControl, ps->inControl);
        w.ctx(ctx::kSpiBarycCntl, ps->barycCntl);
        w.ctx(ctx::kDbShaderControl, ps->dbShaderControl);
        w.ctx(ctx::kCbShaderMask, ps->cbShaderMask);
    }
    return w.finish(__func__);
}
int32_t sceGnmUpdatePsShader350(uint32_t* cmd, uint32_t size, const PsStageRegisters* ps) {
    return sceGnmSetPsShader350(cmd, size, ps);
}

// The driver's built-in shaders (the SEGA AGES minigames draw with them, #207): a vertex shader
// that turns vertex ids 0-2 into a rect list covering the target, and pixel shaders that write
// zero. Their code goes in guest memory once: shader addresses are 40-bit.
constexpr uint32_t kEmbeddedVs[] = {
    0x36020081, // v_and_b32 v1, 1, v0
    0x34020281, // v_lshlrev_b32 v1, 1, v1
    0x360000c2, // v_and_b32 v0, -2, v0
    0x4a0202c1, // v_add_i32 v1, -1, v1
    0x4a0000c1, // v_add_i32 v0, -1, v0
    0x7e020b01, // v_cvt_f32_i32 v1, v1
    0x7e000b00, // v_cvt_f32_i32 v0, v0
    0x7e040280, // v_mov_b32 v2, 0
    0x7e0602f2, // v_mov_b32 v3, 1.0
    0xf80008cf, 0x03020001, // exp pos0 v1 v0 v2 v3 done
    0xf800020f, 0x03030303, // exp param0 v3 v3 v3 v3
    0xbf810000, // s_endpgm
};
constexpr uint32_t kEmbeddedPs0[] = {
    0x7e000280,             // v_mov_b32 v0, 0
    0x5e000100,             // v_cvt_pkrtz_f16_f32 v0, v0, v0
    0xf8001c0f, 0x00000000, // exp mrt0 v0 v0 v0 v0 compr done vm
    0xbf810000,             // s_endpgm
};
constexpr uint32_t kEmbeddedPs1[] = { // for 32-bit two-channel targets (G32R32)
    0x7e000280,             // v_mov_b32 v0, 0
    0xf8001803, 0x00000000, // exp mrt0 v0 v0 done vm
    0xbf810000,             // s_endpgm
};
struct EmbeddedShaders {
    uint64_t vs = 0, ps0 = 0, ps1 = 0;
};
const EmbeddedShaders& embeddedShaders() {
    static const EmbeddedShaders e = [] {
        EmbeddedShaders r;
        void* p = guestMap(nullptr, 0x10000, 0x10000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::fprintf(stderr, "[gnm] cannot place the embedded shaders in guest memory\n");
            return r;
        }
        auto* base = static_cast<uint8_t*>(p);
        std::memcpy(base, kEmbeddedVs, sizeof kEmbeddedVs);
        std::memcpy(base + 0x100, kEmbeddedPs0, sizeof kEmbeddedPs0);
        std::memcpy(base + 0x200, kEmbeddedPs1, sizeof kEmbeddedPs1);
        const uint64_t a = reinterpret_cast<uint64_t>(base);
        r.vs = a, r.ps0 = a + 0x100, r.ps1 = a + 0x200;
        return r;
    }();
    return e;
}

int32_t sceGnmSetEmbeddedVsShader(uint32_t* cmd, uint32_t size, uint32_t id, uint32_t modifier) {
    Writer w(cmd, size);
    const uint64_t vs = embeddedShaders().vs;
    if (id != 0 || !vs) {
        std::fprintf(stderr, "[gnm] embedded vertex shader %u unknown\n", id);
        return w.finish(__func__);
    }
    w.sh(sh::kSpiShaderPgmLoVs, uint32_t(vs >> 8), uint32_t(vs >> 40));
    w.sh(sh::kSpiShaderPgmRsrc1Vs, applyModifier(0x000c0000u, modifier), 0u); // 4 VGPRs, vertex id only
    w.ctx(ctx::kSpiVsOutConfig, 0u);     // one parameter
    w.ctx(ctx::kSpiShaderPosFormat, 4u); // position: 4 components
    w.ctx(ctx::kPaClVsOutCntl, 0u);
    return w.finish(__func__);
}
int32_t sceGnmSetEmbeddedPsShader(uint32_t* cmd, uint32_t size, uint32_t id, uint32_t) {
    Writer w(cmd, size);
    const EmbeddedShaders& e = embeddedShaders();
    const uint64_t ps = id == 0 ? e.ps0 : id == 1 ? e.ps1 : 0;
    if (!ps) {
        std::fprintf(stderr, "[gnm] embedded pixel shader %u unknown\n", id);
        return w.finish(__func__);
    }
    w.sh(sh::kSpiShaderPgmLoPs, uint32_t(ps >> 8), uint32_t(ps >> 40));
    w.sh(sh::kSpiShaderPgmRsrc1Ps, 0x000c0000u, 0u);
    w.ctx(ctx::kSpiShaderZFormat, 0u, id == 0 ? 4u : 2u); // colour: FP16 ABGR, or 32-bit GR
    w.ctx(ctx::kSpiPsInputEna, 2u, 2u);                   // perspective centre (one must be on)
    w.ctx(ctx::kSpiPsInControl, 0u);                      // no interpolants
    w.ctx(ctx::kSpiBarycCntl, 0u);
    w.ctx(ctx::kDbShaderControl, 0u);
    w.ctx(ctx::kCbShaderMask, id == 0 ? 0xfu : 0x3u);
    return w.finish(__func__);
}

int32_t sceGnmSetCsShaderWithModifier(uint32_t* cmd, uint32_t size, const CsStageRegisters* cs, uint32_t modifier) {
    Writer w(cmd, size);
    if (cs) {
        w.shCompute(sh::kComputePgmLo, cs->pgmLo, cs->pgmHi);
        w.shCompute(sh::kComputePgmRsrc1, applyModifier(cs->rsrc1, modifier), cs->rsrc2);
        w.shCompute(sh::kComputeNumThreadX, cs->numThreadX, cs->numThreadY, cs->numThreadZ);
    }
    return w.finish(__func__);
}

int32_t sceGnmSetVgtControl(uint32_t* cmd, uint32_t size, uint32_t primGroupSizeMinusOne, uint32_t partialVsWave,
                            uint32_t wdSwitchOnlyOnEop) {
    Writer w(cmd, size);
    w.ctx(ctx::kIaMultiVgtParam,
          (primGroupSizeMinusOne & 0xFFFF) | ((partialVsWave & 1) << 16) | ((wdSwitchOnlyOnEop & 1) << 20));
    return w.finish(__func__);
}
int32_t sceGnmResetVgtControl(uint32_t* cmd, uint32_t size) {
    Writer w(cmd, size);
    w.ctx(ctx::kIaMultiVgtParam, 0xFFu);
    return w.finish(__func__);
}

} // namespace

void registerGnmPacketHle() {
    const char* g = "libSceGnmDriver";
    HLE(g, sceGnmDrawIndex);
    HLE(g, sceGnmSetEmbeddedVsShader);
    HLE(g, sceGnmSetEmbeddedPsShader);
    HLE(g, sceGnmDrawIndexAuto);
    HLE(g, sceGnmDrawIndexOffset);
    HLE(g, sceGnmDrawOpaqueAuto);
    HLE(g, sceGnmDrawIndexIndirect);
    HLE(g, sceGnmDrawIndirect);
    HLE(g, sceGnmDispatchDirect);
    HLE(g, sceGnmDispatchIndirect);
    HLE(g, sceGnmSetVsShader);
    HLE(g, sceGnmUpdateVsShader);
    HLE(g, sceGnmSetEsShader);
    HLE(g, sceGnmSetGsShader);
    HLE(g, sceGnmUpdateGsShader);
    HLE(g, sceGnmSetPsShader350);
    HLE(g, sceGnmUpdatePsShader350);
    HLE(g, sceGnmSetCsShaderWithModifier);
    HLE(g, sceGnmSetVgtControl);
    HLE(g, sceGnmResetVgtControl);
}

} // namespace host
