// The native renderer: passes of the game's frame drawn by our own Vulkan code and handwritten
// GLSL instead of the game's recompiled shaders (docs/native-renderer.md). For now a native pass
// takes the place of the game's draws of one pass, found by the names of their pixel shaders
// (shader_names.h), and draws into the same render targets, so the passes around it, still drawn
// by the translated renderer, see no difference. It knows nothing of PM4, GCN or the renderer's
// caches: the renderer hands it a Draw and a Gpu, and the same passes will later take the scene
// captured from the engine instead.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace host::native {

// A texture the game's draw samples, as the renderer bound it.
struct Texture {
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    // Multiplies normalized coordinates: the image can be larger than the texture the game
    // describes (a render target padded to 8 pixels, sampled as a texture of its picture's size).
    float scale[2] = {1, 1};
    uint64_t address = 0; // in guest memory
    uint32_t width = 0, height = 0; // as the game describes it
    uint32_t pc = 0; // the sample instruction it was found at, as an offset from the shader's start
};

// A render target the draw writes.
struct Target {
    VkImageView view = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0; // of the image
    uint64_t address = 0;
    // CB_COLOR_INFO.COMP_SWAP and the format's components: the shader's outputs go to memory in
    // the order swizzle() gives.
    uint8_t swap = 0, comps = 4;
};

// Where each of the target's channels comes from among the shader's outputs (x, y, z, w = 0..3),
// as the GCN colour export orders them.
void swizzle(const Target& t, int32_t out[4]);

// A buffer of guest memory as a storage buffer: `offset` is aligned for binding, the data starts
// `byteOffset` bytes into it.
struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, range = 0;
    uint32_t byteOffset = 0;
};
// A vertex buffer the vertex shader fetches from (a V#), in the order the shader declares them.
struct VertexBuffer {
    Buffer data;
    uint32_t stride = 0, records = 0;
    uint32_t dfmt = 0, nfmt = 0; // the V#'s data and number formats
    uint32_t dstSel = 0;          // its DST_SEL_X/Y/Z/W (0xFAC: x, y, z, w as stored)
    // A vertex fetch slot (the analysis parses the fetch shader): it loads `components` into
    // v[4 + 4 * slot] from element `index VGPR` (0: the vertex index) at `offset` bytes in.
    // slot < 0: a buffer the shader reads otherwise.
    int32_t slot = -1;
    uint32_t components = 0, indexVgpr = 0, offset = 0;
    uint32_t pc = 0; // the load that reads it (slot < 0), as an offset from the shader's start
};

// One of the game's draws that a native pass claimed.
struct Draw {
    uint32_t psInputCntl[4] = {}; // SPI_PS_INPUT_CNTL_0..3: which VS export each PS input reads, or its default
    // Match entry-point instructions through s_endpgm for shaders without archive names.
    std::function<bool(std::span<const uint32_t>)> vsCodeMatches;
    const std::string* vsName = nullptr;
    const std::string* psName = nullptr;
    Target color[8];
    uint32_t colorCount = 0;     // targets 0..colorCount-1 (unwritten ones have no view)
    uint32_t writeMask = 0;      // 4 bits per target
    bool blend = false;          // any target blends
    // Each target's blend state as the translated pipeline has it, and the blend constants.
    VkPipelineColorBlendAttachmentState blendState[8]{};
    float blendConstants[4] = {};
    bool depthTest = false, depthWrite = false, stencil = false;
    // The depth/stencil buffer bound (no view: none) and its state as the translated pipeline
    // would have it; the masks and reference per face (front, back) are dynamic.
    Target depth;
    bool hasStencil = false; // the depth format has a stencil aspect
    VkPipelineDepthStencilStateCreateInfo depthStencil{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    uint32_t stencilRef[2] = {}, stencilCompare[2] = {}, stencilWrite[2] = {};
    float viewport[4] = {};      // x, y, width, height
    int32_t scissor[4] = {};     // x, y, width, height
    uint32_t primitive = 0;      // the game's primitive type (17: a rectangle list)
    uint32_t count = 0;          // vertices or indices
    uint32_t instances = 1;
    // Indexed draws: the index buffer and its type, and the first index drawn (the buffer is bound
    // as the translated draw binds it, so both read the same copy of it).
    bool indexed = false;
    Buffer index;
    uint32_t firstIndex = 0;
    VkIndexType indexType = VK_INDEX_TYPE_UINT16;
    VkViewport vkViewport{};     // as the translated draw sets it (depth range included)
    // The translated vertex shader's position adjustments: clip z from [-w, w] to [0, w]
    // (PA_CL_CLIP_CNTL bit 19 clear), and positions in pixels (PA_CL_VTE_CNTL scaling off) mapped
    // to clip space. A pass that writes depth other passes test must do the same, or decline.
    bool clipZHalf = false, pixelPositions = false;
    // An upscaler is on: scene draws are jittered and the camera is read from them.
    bool upscaler = false;
    // LPN_NATIVE_COMPARE: drawn into copies of the targets to be compared, not the frame. A pass's
    // unmatched roles draw only then (anything else would show an unchecked port on screen).
    bool compareCopy = false;
    bool depthBias = false; // polygon offset on (PA_SU_SC_MODE_CNTL)
    VkCullModeFlags cull = VK_CULL_MODE_NONE;
    VkFrontFace frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    std::vector<VertexBuffer> vertex;
    // The vertex shader's scalar loads, as `load` is the pixel shader's.
    std::function<bool(uint32_t pc, uint32_t* out, uint32_t n)> vsLoad;
    // The pixel shader's sampled images, in the order the shader declares them.
    std::vector<Texture> textures;
    // The vertex shader's sampled images, likewise (pc: from the vertex shader's start).
    std::vector<Texture> vsTextures;
    // `n` dwords of the scalar load at `pc` (an offset from the pixel shader's start), as the
    // shader read them for this draw. False when the shader has no such load.
    std::function<bool(uint32_t pc, uint32_t* out, uint32_t n)> load;
    // The same, for a pass reading many loads a draw: the shaders' data and where a load's result
    // is in it (-1: no such load), the same for every draw of one shader pair (vsId, psId), so a
    // pass can resolve the offsets once and read the data directly after that. Null ids: the
    // offsets may differ from draw to draw (resolve them each time).
    const void* vsId = nullptr;
    const void* psId = nullptr;
    const uint32_t* vsData = nullptr;
    const uint32_t* psData = nullptr;
    size_t vsSize = 0, psSize = 0;
    std::function<int64_t(uint32_t pc)> vsOffset, psOffset;
};

// What the renderer gives a native pass to draw with.
class Gpu {
public:
    virtual ~Gpu() = default;
    virtual VkDevice device() const = 0;
    virtual PFN_vkCmdPushDescriptorSetKHR pushDescriptorSet() const = 0;
    // The device's maxPushConstantsSize (at least 128).
    virtual uint32_t maxPushConstants() const = 0;
    // `bytes` of data copied into this frame's upload ring, for a draw recorded now (a storage
    // buffer; `byteOffset` 0). False when there is no room.
    virtual bool upload(const void* data, uint32_t bytes, Buffer& out) = 0;
    // A shader module from GLSL (compiled once, kept in the SPIR-V cache); null on an error.
    enum class Stage { Vertex, Fragment, Compute, Geometry };
    virtual VkShaderModule shader(const std::string& glsl, Stage stage) = 0;
    // Starts rendering into these attachments (loaded and stored), or carries on in the native
    // pass already open on the same ones: consecutive native draws share one render pass, as the
    // translated ones do. Call it before recording draws; a pass that declines a draw must not.
    // Depth is attached when `depth.view` is set, as stencil too with `stencil`.
    virtual void beginRendering(const Target* color, uint32_t colorCount, const Target& depth, bool stencil) = 0;
    // Queues Vulkan commands, in order with the translated draws around them, inside the render
    // pass beginRendering opened. `fn` runs later, on another thread: it must hold copies of
    // everything it needs.
    virtual void record(std::function<void(VkCommandBuffer)> fn) = 0;
};

// The draws a pass leaves to the translated renderer. Each role's reasons are logged once as they
// first come up, and counted: logFallbacks() tells the few that matter from the many that do not.
class Declines {
public:
    // `shader` names a role's shader; at most `perRole` reasons are logged for each.
    Declines(const char* pass, const char* (*shader)(int role), size_t perRole = 16);
    bool note(int role, const char* why); // false, for a pass's draw() to return

private:
    friend void logFallbacks();
    struct Role {
        std::map<std::string, uint64_t, std::less<>> reasons; // -> draws since the last logFallbacks()
    };
    const char* const pass_;
    const char* (*const shader_)(int);
    const size_t perRole_;
    std::mutex m_;
    std::map<int, Role> roles_;
};
void countNativeDraw(); // any thread
void countFrame();
// A line with the draws a frame drawn natively and left to the translated renderer since the last
// call, and the most frequent reasons. Nothing without native draws.
void logFallbacks();

class Pass {
public:
    virtual ~Pass() = default;
    virtual const char* name() const = 0;
    // The role this pass gives the game's pixel shader `psName` (an archive entry name, such as
    // "ps_aa_filter2.pso"), or 0 when the pass does not draw it. Asked once per shader.
    virtual int claims(const std::string& psName) const = 0;
    // Draws d in the game's place. False when this draw is not one the pass rebuilds (another
    // state, an input it does not know): nothing is recorded and the translated renderer draws it.
    virtual bool draw(int role, const Draw& d, Gpu& gpu) = 0;
    // Each frame's end (temporal state, statistics).
    virtual void frameEnd() {}
    // Compare mode (LPN_NATIVE_COMPARE): what the last draw on this thread used, for its log.
    virtual std::string lastDrawInfo() const { return {}; }
};

// Every native pass, in no particular order.
std::span<Pass* const> passes();

// The pass and role for a pixel shader (see Pass::claims): {nullptr, 0} when none claims it.
struct Claim {
    Pass* pass = nullptr;
    int role = 0;
};
Claim claim(const std::string& psName);

// A stage shadow caster drawn from the engine's capture (engine_capture.h), with `d` holding
// the depth target and state from the registers and the capture's buffers (shadow.cpp).
struct EngineCaster;
bool drawStageCaster(const EngineCaster& c, const Draw& d, Gpu& gpu);

// A fullscreen-triangle vertex shader (no inputs) that native passes share.
extern const char* const kFullscreenVs;

} // namespace host::native
