// Particle billboards. The five archive VSs share this GLSL implementation.
// Vertex-texture animation and the atlas lane-mask path deliberately fall back.
// native.cpp: declare Pass* particlePass(); and add particlePass() to passes.
// CMake: add host/native/particle.cpp.
#include "host/native/native.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace host::native {
namespace {

// Original constant-buffer images, in vec4s. Different descriptor slots and
// shader stages never alias. The LV shader changes the meaning of V30..V70.
enum : uint32_t {
    cV10 = 0,
    cV20 = 4,
    cV30 = 96,
    cV40 = 120,
    cV50 = 144,
    cV60 = 152,
    cV70 = 160,
    cP0 = 164,
    cP10 = 172,
    cP20 = 176,
    cP30 = 212,
    cOut = 213,
    cTexScale = 214,
    cFetch = 215,       // eleven input descriptions
    cPalette = 226,     // four independent instruction descriptions
    cVsTexScale = 230, // ten independent sample coordinate scales
    kConstants = 240,
    cRbfTexScale = kConstants, // normal-map and scene sample coordinate scales
    kRbfConstants = cRbfTexScale + 2,
    kVsTextures = 10,
    kFetches = 11,
    kPalettes = 4,
};

struct Load {
    bool vs;
    uint32_t pc, n, index, at;
};

#define V(pc, n, b, o) {true, pc, n, b + (o) / 16, ((o) / 4) & 3}
#define P(pc, n, b, o) {false, pc, n, b + (o) / 16, ((o) / 4) & 3}

constexpr Load kVsXX[] = {
    V(0x054,4,cV30,0xa0),
    V(0x0b4,1,cV60,0x00),
    V(0x0e4,1,cV30,0x00),
    V(0x0e8,2,cV30,0x90),
    V(0x1d0,8,cV30,0x40),
    V(0x224,2,cV30,0x90),
    V(0x2a4,1,cV30,0x80),
    V(0x3d0,2,cV30,0x90),
    V(0x4ec,4,cV30,0x60),
    V(0x51c,1,cV30,0x04),
    V(0x520,1,cV30,0x78),
    V(0x6c4,8,cV40,0x00),
    V(0x6c8,4,cV40,0x20),
    V(0x73c,1,cV30,0xfc),
    V(0x740,8,cV30,0xb0),
    V(0x744,16,cV50,0x40),
    V(0x748,1,cV30,0x4c),
    V(0x74c,16,cV50,0x00),
    V(0x894,16,cV30,0x00),
    V(0x898,2,cV30,0x70),
    V(0xca4,2,cV30,0x90),
    V(0xd34,4,cV30,0x120),
    V(0xd6c,1,cV30,0xec),
    V(0xd70,4,cV20,0x590),
    V(0xd9c,2,cV10,0x28),
    V(0xdb8,1,cV30,0x11c),
};
constexpr Load kVsXN[] = {
    V(0x054,4,cV30,0xa0),
    V(0x0b4,1,cV60,0x00),
    V(0x0e4,1,cV30,0x00),
    V(0x0e8,2,cV30,0x90),
    V(0x1d0,8,cV30,0x40),
    V(0x224,2,cV30,0x90),
    V(0x2a4,1,cV30,0x80),
    V(0x3d0,2,cV30,0x90),
    V(0x4ec,4,cV30,0x60),
    V(0x51c,1,cV30,0x04),
    V(0x520,1,cV30,0x78),
    V(0x6cc,8,cV40,0x00),
    V(0x6d0,4,cV40,0x20),
    V(0x744,1,cV30,0xfc),
    V(0x748,8,cV30,0xb0),
    V(0x74c,16,cV50,0x40),
    V(0x750,1,cV30,0x4c),
    V(0x754,16,cV50,0x00),
    V(0x89c,16,cV30,0x00),
    V(0x8a0,2,cV30,0x70),
    V(0xcac,2,cV30,0x90),
    V(0xd3c,4,cV30,0x120),
    V(0xd78,4,cV30,0x110),
    V(0xd7c,8,cV30,0xd0),
    V(0xd80,4,cV20,0x590),
    V(0xdd8,2,cV10,0x28),
};
constexpr Load kVsFN[] = {
    V(0x054,4,cV30,0xa0),
    V(0x0b4,1,cV60,0x00),
    V(0x0e4,1,cV30,0x00),
    V(0x0e8,2,cV30,0x90),
    V(0x1dc,8,cV30,0x40),
    V(0x230,2,cV30,0x90),
    V(0x2b0,1,cV30,0x80),
    V(0x4a0,2,cV30,0x90),
    V(0x5bc,4,cV30,0x60),
    V(0x5ec,1,cV30,0x04),
    V(0x5f0,1,cV30,0x78),
    V(0x824,8,cV40,0x00),
    V(0x828,4,cV40,0x20),
    V(0x8c4,8,cV30,0xb0),
    V(0x8c8,16,cV50,0x40),
    V(0x8cc,1,cV30,0xfc),
    V(0x8d0,1,cV30,0x4c),
    V(0x8d4,16,cV50,0x00),
    V(0xaf0,16,cV30,0x00),
    V(0xaf4,2,cV30,0x70),
    V(0xf00,2,cV30,0x90),
    V(0xf90,4,cV30,0x120),
    V(0xfcc,4,cV30,0x110),
    V(0xfd0,8,cV30,0xd0),
    V(0xfd4,4,cV20,0x590),
    V(0x102c,2,cV10,0x28),
};
constexpr Load kVsFX[] = {
    V(0x054,4,cV30,0xa0),
    V(0x0b4,1,cV60,0x00),
    V(0x0e4,1,cV30,0x00),
    V(0x0e8,2,cV30,0x90),
    V(0x1dc,8,cV30,0x40),
    V(0x230,2,cV30,0x90),
    V(0x2b0,1,cV30,0x80),
    V(0x4a0,2,cV30,0x90),
    V(0x5bc,4,cV30,0x60),
    V(0x5ec,1,cV30,0x04),
    V(0x5f0,1,cV30,0x78),
    V(0x824,8,cV40,0x00),
    V(0x828,4,cV40,0x20),
    V(0x8bc,8,cV30,0xb0),
    V(0x8c0,16,cV50,0x40),
    V(0x8c4,1,cV30,0xfc),
    V(0x8c8,1,cV30,0x4c),
    V(0x8cc,16,cV50,0x00),
    V(0xae0,16,cV30,0x00),
    V(0xae4,2,cV30,0x70),
    V(0xef0,2,cV30,0x90),
    V(0xf80,4,cV30,0x120),
    V(0xfb8,1,cV30,0xec),
    V(0xfbc,4,cV20,0x590),
    V(0xfe8,2,cV10,0x28),
    V(0x1004,1,cV30,0x11c),
};
constexpr Load kVsLV[] = {
    V(0x054,4,cV40,0xa0),
    V(0x0b4,1,cV70,0x00),
    V(0x0e4,1,cV40,0x00),
    V(0x0e8,2,cV40,0x90),
    V(0x1dc,8,cV40,0x40),
    V(0x230,2,cV40,0x90),
    V(0x2b0,1,cV40,0x80),
    V(0x3f8,2,cV40,0x90),
    V(0x514,4,cV40,0x60),
    V(0x544,1,cV40,0x04),
    V(0x548,1,cV40,0x78),
    V(0x724,8,cV50,0x00),
    V(0x728,4,cV50,0x20),
    V(0x7cc,1,cV40,0xfc),
    V(0x7d0,8,cV40,0xb0),
    V(0x7d4,16,cV60,0x40),
    V(0x7d8,1,cV40,0x4c),
    V(0x7dc,16,cV60,0x00),
    V(0x934,16,cV40,0x00),
    V(0x938,2,cV40,0x70),
    V(0xd44,2,cV40,0x90),
    V(0xdd4,4,cV40,0x120),
    V(0xe50,8,cV40,0x100),
    V(0xe54,4,cV30,0x80),
    V(0xe58,8,cV20,0x580),
    V(0xe60,8,cV40,0xd0),
    V(0xe64,1,cV40,0x7c),
    V(0xf48,2,cV10,0x28),
};
constexpr Load kPs[] = {
    P(0x058,1,cP30,0x00),
    P(0x09c,4,cP20,0x230),
    P(0x120,4,cP10,0x10),
    P(0x170,1,cP0,0x5c),
};

constexpr Load kVsMNX[] = {
    V(0x05c,4,cV30,0xa0),
    V(0x0bc,1,cV60,0x00),
    V(0x0ec,1,cV30,0x00),
    V(0x0f0,2,cV30,0x90),
    V(0x1d8,8,cV30,0x40),
    V(0x22c,2,cV30,0x90),
    V(0x2ac,1,cV30,0x80),
    V(0x3dc,2,cV30,0x90),
    V(0x4f8,4,cV30,0x60),
    V(0x528,1,cV30,0x04),
    V(0x52c,1,cV30,0x78),
    V(0x6d0,8,cV40,0x00),
    V(0x6d4,4,cV40,0x20),
    V(0x748,1,cV30,0xfc),
    V(0x74c,8,cV30,0xb0),
    V(0x750,16,cV50,0x40),
    V(0x754,1,cV30,0x4c),
    V(0x758,16,cV50,0x00),
    V(0x8b8,16,cV30,0x00),
    V(0x8bc,2,cV30,0x70),
    V(0xcc4,2,cV30,0x90),
    V(0xd54,4,cV30,0x120),
    V(0xd8c,1,cV30,0xec),
    V(0xd90,4,cV20,0x590),
    V(0xdbc,2,cV10,0x28),
    V(0xdd8,1,cV30,0x11c),
};
constexpr Load kVsMNN[] = {
    V(0x05c,4,cV30,0xa0),
    V(0x0bc,1,cV60,0x00),
    V(0x0ec,1,cV30,0x00),
    V(0x0f0,2,cV30,0x90),
    V(0x1d8,8,cV30,0x40),
    V(0x22c,2,cV30,0x90),
    V(0x2ac,1,cV30,0x80),
    V(0x3dc,2,cV30,0x90),
    V(0x4f8,4,cV30,0x60),
    V(0x528,1,cV30,0x04),
    V(0x52c,1,cV30,0x78),
    V(0x6d8,8,cV40,0x00),
    V(0x6dc,4,cV40,0x20),
    V(0x750,1,cV30,0xfc),
    V(0x754,8,cV30,0xb0),
    V(0x758,16,cV50,0x40),
    V(0x75c,1,cV30,0x4c),
    V(0x760,16,cV50,0x00),
    V(0x8c0,16,cV30,0x00),
    V(0x8c4,2,cV30,0x70),
    V(0xcd0,2,cV30,0x90),
    V(0xd60,4,cV30,0x120),
    V(0xd9c,4,cV30,0x110),
    V(0xda0,8,cV30,0xd0),
    V(0xda4,4,cV20,0x590),
    V(0xdfc,2,cV10,0x28),
};
constexpr Load kPsRbf[] = {
    P(0x088,1,cP10,0x00),
    P(0x0b8,1,cP30,0x00),
    P(0x15c,4,cP20,0x230),
    P(0x1fc,1,cP0,0x5c),
};

#undef V
#undef P

struct Variant {
    const char* vs;
    const char* defines;
    std::span<const Load> loads;
    std::array<uint32_t, kPalettes> palettePc;
    uint32_t material, flags;
    std::array<uint32_t, kVsTextures> texturePc;
};

constexpr Variant kVariants[] = {
    {"vs_ptc_bill_xx_xx_x_x_x_x.vso", "#define PTC_XX\n",
     kVsXX, {0x56c,0x574,0x57c,0x58c}, cV30,cV60, {0x128,0x130,0x140,0x150,0x24c,0x254,0x3f8,0x400,0xccc,0xcd4}},
    {"vs_ptc_bill_xx_xx_x_x_x_n.vso", "#define PTC_XN\n#define DISTANCE_ALPHA\n",
     kVsXN, {0x56c,0x574,0x57c,0x58c}, cV30,cV60, {0x128,0x130,0x140,0x150,0x24c,0x254,0x3f8,0x400,0xcd4,0xcdc}},
    {"vs_ptc_bill_xx_xx_f_x_x_n.vso",
     "#define PTC_FN\n#define VELOCITY_ALIGNED\n#define DISTANCE_ALPHA\n",
     kVsFN, {0x63c,0x644,0x64c,0x65c}, cV30,cV60, {0x128,0x130,0x140,0x150,0x258,0x260,0x4c8,0x4d0,0xf28,0xf30}},
    {"vs_ptc_bill_xx_xx_f_x_x_x.vso", "#define PTC_FX\n#define VELOCITY_ALIGNED\n",
     kVsFX, {0x63c,0x644,0x64c,0x65c}, cV30,cV60, {0x128,0x130,0x140,0x150,0x258,0x260,0x4c8,0x4d0,0xf18,0xf20}},
    {"vs_ptc_bill_xx_lv_x_x_x_n.vso",
     "#define PTC_LV\n#define VERTEX_LIGHTING\n#define DISTANCE_ALPHA\n",
     kVsLV, {0x594,0x59c,0x5a4,0x5b4}, cV40,cV70, {0x128,0x130,0x140,0x150,0x258,0x260,0x420,0x428,0xd6c,0xd74}},
    {"vs_ptc_bill_mn_xx_x_x_k_x.vso", "#define PTC_MN\n",
     kVsMNX, {0x578,0x580,0x588,0x598}, cV30,cV60, {0x130,0x138,0x150,0x158,0x254,0x25c,0x404,0x40c,0xcec,0xcf4}},
    {"vs_ptc_bill_mn_xx_x_x_k_n.vso", "#define PTC_MN\n#define MN_DISTANCE\n",
     kVsMNN, {0x578,0x580,0x588,0x598}, cV30,cV60, {0x130,0x138,0x150,0x158,0x254,0x25c,0x404,0x40c,0xcf8,0xd00}},
};

constexpr const char* kHeader = R"(#version 450
layout(set=0,binding=2,std430) readonly buffer Constants { uvec4 c[]; } cb;
uint U(int b,int o) { return cb.c[b+o/16][(o/4)&3]; }
float F(int b,int o) { return uintBitsToFloat(U(b,o)); }
vec3 F3(int b,int o) { return vec3(F(b,o),F(b,o+4),F(b,o+8)); }
vec4 F4(int b,int o) { return vec4(F(b,o),F(b,o+4),F(b,o+8),F(b,o+12)); }
float B(uint u) { return uintBitsToFloat(u); }
bool has(uint f,uint m) { return (f&m)!=0u; }

#define ARITH(T) \
T add(T a,T b) { precise T r=a+b; return r; } \
T sub(T a,T b) { precise T r=a-b; return r; } \
T mul(T a,T b) { precise T r=a*b; return r; } \
T mac(T a,T b,T c) { precise T r=a*b+c; return r; } \
T sat(T a) { return clamp(a,T(0.0),T(1.0)); }
ARITH(float)
ARITH(vec2)
ARITH(vec3)
ARITH(vec4)
#undef ARITH
#define MIXED(T) \
T mul(T a,float b) { precise T r=a*b; return r; } \
T mul(float a,T b) { precise T r=a*b; return r; } \
T mac(T a,float b,T c) { precise T r=a*b+c; return r; } \
T mac(float a,T b,T c) { precise T r=a*b+c; return r; }
MIXED(vec2)
MIXED(vec3)
MIXED(vec4)
#undef MIXED
float D3(vec3 a,vec3 b) {
    float r=mul(a.x,b.x);
    r=mac(a.y,b.y,r);
    return mac(a.z,b.z,r);
}
float D4(vec4 a,vec4 b) {
    float r=mul(a.x,b.x);
    r=mac(a.y,b.y,r);
    r=mac(a.z,b.z,r);
    return mac(a.w,b.w,r);
}
)";

constexpr const char* kVs = R"(
layout(set=0,binding=0,std430) readonly buffer FetchBuffer {
    uint w[];
} vertexData[11];
layout(set=0,binding=1,std430) readonly buffer PaletteBuffer {
    uint w[];
} paletteData[4];
layout(set=0,binding=4) uniform sampler2D animationImage[10];

layout(location=0) out vec4 p0;
layout(location=1) out vec4 p1;
layout(location=2) out vec4 p2;
layout(location=3) out vec4 p3;

#ifdef VERTEX_LIGHTING
const int M=120, T=144, Camera=152, Flags=160;
#else
const int M=96, T=120, Camera=144, Flags=152;
#endif
const int V10=0, V20=4, Light=96;

uint word(uint b,uint i) {
    switch (b) {
    case 0u: return vertexData[0].w[i];
    case 1u: return vertexData[1].w[i];
    case 2u: return vertexData[2].w[i];
    case 3u: return vertexData[3].w[i];
    case 4u: return vertexData[4].w[i];
    case 5u: return vertexData[5].w[i];
    case 6u: return vertexData[6].w[i];
    case 7u: return vertexData[7].w[i];
    case 8u: return vertexData[8].w[i];
    case 9u: return vertexData[9].w[i];
    default: return vertexData[10].w[i];
    }
}
uint paletteWord(uint b,uint i) {
    switch (b) {
    case 0u: return paletteData[0].w[i];
    case 1u: return paletteData[1].w[i];
    case 2u: return paletteData[2].w[i];
    default: return paletteData[3].w[i];
    }
}
uint conv(uint raw,uint bits,uint nfmt) {
    int sx=bitfieldExtract(int(raw),0,int(bits));
    if (nfmt==7u)
        return floatBitsToUint(unpackHalf2x16(raw).x);
    if (nfmt==0u)
        return floatBitsToUint(float(raw)/float((1u<<bits)-1u));
    return floatBitsToUint(max(float(sx)/float((1u<<(bits-1u))-1u),-1.0));
}
vec4 fetch(uint b) {
    uvec4 s=cb.c[215+int(b)];
    // A slot the fetch shader indexes by v1-v3 reads the instance (as the translator sets them).
    uint index=(s.z&0x100u)!=0u?uint(gl_InstanceIndex):uint(gl_VertexIndex);
    if (index>=s.w) return vec4(0.0);
    uint i=s.x+index*s.y;
    uint dfmt=s.z&15u, nfmt=(s.z>>4)&7u;
    uvec4 e=uvec4(0u,0u,0u,floatBitsToUint(1.0));
    if (dfmt==4u || dfmt==11u || dfmt==13u || dfmt==14u) {
        uint n=dfmt==4u?1u:dfmt==11u?2u:dfmt==13u?3u:4u;
        for (uint c=0u;c<n;++c) e[c]=word(b,i+c);
    } else if (dfmt==2u || dfmt==5u || dfmt==12u) {
        uint n=dfmt==2u?1u:dfmt==5u?2u:4u;
        for (uint c=0u;c<n;++c)
            e[c]=conv((word(b,i+c/2u)>>(16u*(c&1u)))&0xffffu,16u,nfmt);
    } else {
        uint n=dfmt==1u?1u:dfmt==3u?2u:4u;
        uint x=word(b,i);
        for (uint c=0u;c<n;++c)
            e[c]=conv((x>>(8u*c))&0xffu,8u,nfmt);
    }
    return uintBitsToFloat(e);
}
vec4 palette(uint b,uint index) {
    uvec4 s=cb.c[226+int(b)];
    if (index>=s.z) return vec4(0.0);
    uint i=s.x+index*s.y;
    return uintBitsToFloat(uvec4(paletteWord(b,i),paletteWord(b,i+1u),
                                paletteWord(b,i+2u),paletteWord(b,i+3u)));
}

// Each image_sample_lz has its own PC, sampler and normalized-coordinate scale.
vec4 animationSample(uint i,vec2 coordinate) {
    vec2 scale=uintBitsToFloat(cb.c[230+int(i)].xy);
    coordinate=mul(coordinate,scale);
    switch (i) {
    case 0u: return textureLod(animationImage[0],coordinate,0.0);
    case 1u: return textureLod(animationImage[1],coordinate,0.0);
    case 2u: return textureLod(animationImage[2],coordinate,0.0);
    case 3u: return textureLod(animationImage[3],coordinate,0.0);
    case 4u: return textureLod(animationImage[4],coordinate,0.0);
    case 5u: return textureLod(animationImage[5],coordinate,0.0);
    case 6u: return textureLod(animationImage[6],coordinate,0.0);
    case 7u: return textureLod(animationImage[7],coordinate,0.0);
    case 8u: return textureLod(animationImage[8],coordinate,0.0);
    default: return textureLod(animationImage[9],coordinate,0.0);
    }
}
void animationFrame(float phase,out float next,out float previous,out float blend) {
    float frames=F(M,0x94);
    float frame=floor(mul(frames,phase));
    float inverseWidth=1.0/F(M,0x90);
    next=mul(inverseWidth,add(1.5,frame));
    previous=mul(inverseWidth,add(0.5,frame));
    blend=mac(frames,phase,-frame);
}
uint atlasUint(float x) {
    if (isnan(x) || x<=0.0) return 0u;
    if (x>=4294967296.0) return 0xffffffffu;
    return uint(x);
}
uint atlasInt(float x) {
    if (isnan(x)) return 0u;
    if (x>=2147483648.0) return 0x7fffffffu;
    if (x<=-2147483648.0) return 0x80000000u;
    return uint(int(x));
}
// The reciprocal/mul-hi/carry sequences implement unsigned div/rem.
// Compare masks are consumed in the same lane; no cross-lane data is read.
// The zero-divisor quotient is all ones, and subtraction leaves the dividend.
uint atlasDivide(uint a,uint b) {
    if (b==0u) return 0xffffffffu;
    return a/b;
}
uint atlasRemainder(uint a,uint b) {
    return a-atlasDivide(a,b)*b;
}
vec4 atlasCoordinates(vec4 atlas,vec2 uv,uint age,float t) {
    uint x=atlasUint(atlas.x);
    uint y=atlasUint(atlas.y);
    uint z=atlasUint(atlas.z);
    uint w=atlasUint(atlas.w);
    x+=atlasDivide(age,atlasInt(F(M,0x08)))*atlasInt(F(M,0x70));
    x=atlasRemainder(x,atlasInt(F(M,0x10)));
    y+=x;
    uint q0=atlasDivide(y,atlasInt(F(M,0x18)));
    uint r0=y-q0*atlasInt(F(M,0x18));
    z+=atlasDivide(age,atlasInt(F(M,0x0c)))*atlasInt(F(M,0x74));
    z=atlasRemainder(z,atlasInt(F(M,0x14)));
    w+=z;
    uint q1=atlasDivide(w,atlasInt(F(M,0x1c)));
    uint r1=w-q1*atlasInt(F(M,0x1c));
    vec4 base=vec4(add(uv.x,fract(atlas.x)),add(fract(atlas.y),uv.y),
                   add(uv.x,fract(atlas.z)),add(fract(atlas.w),uv.y));
    base.x=mac(F(M,0x30),t,base.x);
    base.y=mac(t,F(M,0x34),base.y);
    base.z=mac(F(M,0x38),t,base.z);
    base.w=mac(F(M,0x3c),t,base.w);
    return vec4(mac(F(M,0x20),float(r0),base.x),
                mac(F(M,0x24),float(q0),base.y),
                mac(float(r1),F(M,0x28),base.z),
                mac(float(q1),F(M,0x2c),base.w));
}

// q*p*conjugate(q), retaining the instruction boundaries and accumulation
// order. The input quaternion is not implicitly normalized.
vec3 rotatePoint(vec4 q,vec3 p,vec3 origin) {
    float x=mul(q.w,p.x);
    float y=mac(q.w,p.y,mul(q.z,p.x));
    float z=mul(-q.y,p.x);
    float w=mul(q.x,p.x);
    x=mac(p.y,-q.z,x);
    z=mac(p.y,q.x,z);
    x=mac(p.z,q.y,x);
    w=mac(p.y,q.y,w);
    z=mac(p.z,q.w,z);
    y=mac(p.z,-q.x,y);
    w=mac(q.z,p.z,w);
    vec3 r;
    r.x=mac(x,q.w,origin.x);
    r.y=mac(y,q.w,origin.y);
    r.z=mac(z,q.w,origin.z);
    r.x=mac(w,q.x,r.x);
    r.y=mac(q.x,-z,r.y);
    r.z=mac(y,q.x,r.z);
    r.x=mac(z,q.y,r.x);
    r.y=mac(w,q.y,r.y);
    r.z=mac(q.y,-x,r.z);
    r.x=mac(q.z,-y,r.x);
    r.y=mac(x,q.z,r.y);
    r.z=mac(w,q.z,r.z);
    return r;
}
vec3 rotateAnimation(vec4 q,vec3 p) {
    float x=mul(p.x,q.w);
    float z=mul(-q.y,p.x);
    float y=mac(-q.z,p.y,x);
    float w=mul(p.x,q.z);
    float scalar=mul(p.x,q.x);
    z=mac(q.x,p.y,z);
    w=mac(q.w,p.y,w);
    y=mac(q.y,p.z,y);
    scalar=mac(q.y,p.y,scalar);
    z=mac(q.w,p.z,z);
    w=mac(p.z,-q.x,w);
    float rx=mul(q.w,y);
    float ry=mul(q.w,w);
    float rz=mul(q.w,z);
    scalar=mac(q.z,p.z,scalar);
    rx=mac(q.x,scalar,rx);
    ry=mac(q.x,-z,ry);
    rz=mac(w,q.x,rz);
    rx=mac(z,q.y,rx);
    ry=mac(scalar,q.y,ry);
    rz=mac(q.y,-y,rz);
    return vec3(mac(-w,q.z,rx),mac(q.z,y,ry),mac(q.z,scalar,rz));
}
vec3 rotateVector(vec4 q,vec3 p) {
    float x=mul(q.w,p.x);
    float y=mac(-q.z,p.y,mul(q.w,p.x));
    // Use distinct temporaries: y above is the first quaternion component.
    x=y;
    y=mac(q.x,p.y,mul(-q.y,p.x));
    float z=mac(q.w,p.y,mul(q.z,p.x));
    float w=mac(q.y,p.y,mul(q.x,p.x));
    x=mac(p.z,q.y,x);
    z=mac(p.z,-q.x,z);
    y=mac(p.z,q.w,y);
    w=mac(p.z,q.z,w);
    vec3 r;
    r.x=mul(q.w,x);
    r.y=mul(q.w,z);
    r.z=mul(q.w,y);
    r.x=mac(q.x,w,r.x);
    r.y=mac(q.x,-y,r.y);
    r.z=mac(z,q.x,r.z);
    r.x=mac(y,q.y,r.x);
    r.y=mac(w,q.y,r.y);
    r.z=mac(-x,q.y,r.z);
    r.x=mac(-z,q.z,r.x);
    r.y=mac(x,q.z,r.y);
    r.z=mac(w,q.z,r.z);
    return r;
}
float pointRow(vec4 row,vec3 p) {
    float r=mac(row.x,p.x,row.w);
    r=mac(row.y,p.y,r);
    return mac(row.z,p.z,r);
}
float vectorRow(vec4 row,vec3 p) {
    float r=mul(row.x,p.x);
    r=mac(row.y,p.y,r);
    return mac(row.z,p.z,r);
}
vec3 pointRows(vec4 a,vec4 b,vec4 c,vec3 p) {
    return vec3(pointRow(a,p),pointRow(b,p),pointRow(c,p));
}
vec3 vectorRows(vec4 a,vec4 b,vec4 c,vec3 p) {
    return vec3(vectorRow(a,p),vectorRow(b,p),vectorRow(c,p));
}

// The LV palette path explicitly constructs these three affine rows.
// They are also retained for its lighting-position calculation.
void quaternionRows(vec4 q,vec3 p,out vec4 a,out vec4 b,out vec4 c) {
    float yy=mul(q.y,q.y);
    float yz=mac(q.z,q.z,yy);
    float zw=mul(q.z,q.w);
    float yw=mul(q.y,q.w);
    float xx=mul(q.x,q.x);
    float xz=mac(q.z,q.z,xx);
    float xw=mul(q.x,q.w);
    float yx=mac(q.x,q.x,yy);
    a.x=mac(-2.0,yz,1.0);
    b.x=mul(mac(q.x,q.y,zw),2.0);
    c.x=mul(mac(-1.0,yw,mul(q.x,q.z)),2.0);
    a.y=mul(mac(q.x,q.y,-zw),2.0);
    b.y=mac(-2.0,xz,1.0);
    c.y=mul(mac(q.y,q.z,xw),2.0);
    a.z=mul(mac(q.x,q.z,yw),2.0);
    b.z=mul(mac(q.y,q.z,-xw),2.0);
    c.z=mac(-2.0,yx,1.0);
    a.w=p.x; b.w=p.y; c.w=p.z;
}

void main() {
    vec4 corner=fetch(0u);
    vec4 uv=fetch(1u);
    vec4 start=fetch(2u);
    vec3 velocity=fetch(3u).xyz;
    vec4 colour=fetch(4u);
    vec4 accelerationLife=fetch(5u);
    float initialSpeed=fetch(6u).w;
    float finalSpeed=fetch(7u).w;
    vec4 sizeAngle=fetch(9u);
    vec3 variation=fetch(10u).xyz;

    vec4 atlas=fetch(8u);

    // The atlas input at slot 8 is unused in the accepted flag configuration.
    // Keep the fetch contract identical across all five variants.
    p0=p1=p2=p3=vec4(0.0);
    gl_Position=vec4(0.0);

    int born=int(start.w);
    int life=int(accelerationLife.w);
    int now=int(F(M,0xa8));
    uint wrap=uint(int(F(M,0xac)))*uint(now<born?1:0);
    int age=int(uint(now)-uint(born)+wrap);
    if (!(age>=0 && age<life)) return;

    uint flags=U(Flags,0);
    float t=float(age);
    float normalizedAge=mul(t,1.0/float(life));
    vec3 animationVariation=vec3(0.0);
    float halfTime=mul(mac(t,t,t),0.5);
    int ramp=int(F(M,0x80));
    float rampF=float(ramp);
    float inverseRamp=1.0/rampF;
    float k=mul(initialSpeed,inverseRamp);
    float correction=mul(-rampF,k);
    correction=mul(correction,add(1.0,rampF));
    float after=mul(rampF,finalSpeed);
    after=mac(0.5,correction,after);
    float speedDifference=sub(finalSpeed,initialSpeed);
    float early=mul(t,finalSpeed);
    early=mac(k,-halfTime,early);
    float lateAge=float(int(uint(age)-uint(ramp)));
    after=mac(lateAge,speedDifference,after);
    float earlyMask=age<ramp?1.0:0.0;
    float lateMask=age<ramp?0.0:1.0;
    float travel=mul(early,earlyMask);
    travel=mac(after,lateMask,travel);

    vec3 local=mac(velocity,travel,start.xyz);
    vec3 sourceOrigin=F3(M,0x40);
    vec4 sourceRotation=F4(M,0x50);
    if (has(flags,0x20u)) {
        float phase=float(int(uint(int(F(M,0xa4)))-uint(age)));
        phase=mac(phase,1.0/float(int(F(M,0x00))),B(0x461c4000u));
        phase=fract(phase);
        float next,previous,blend;
        animationFrame(phase,next,previous,blend);
        vec4 qa=animationSample(0u,vec2(next,0.25));
        vec4 qb=animationSample(1u,vec2(previous,0.25));
        vec3 pa=animationSample(2u,vec2(next,B(0x3daaaaabu))).xyz;
        vec3 pb=animationSample(3u,vec2(previous,B(0x3daaaaabu))).xyz;
        sourceRotation=mac(sub(qa,qb),blend,qb);
        sourceRotation=mul(inversesqrt(D4(sourceRotation,sourceRotation)),sourceRotation);
        sourceOrigin=mac(sub(pa,pb),blend,pb);
    }
    if (has(flags,0x40u)) {
        float next,previous,blend;
        animationFrame(normalizedAge,next,previous,blend);
        vec3 a=animationSample(4u,vec2(next,B(0x3ed55555u))).xyz;
        vec3 b=animationSample(5u,vec2(previous,B(0x3ed55555u))).xyz;
        animationVariation=mac(blend,sub(a,b),b);
    }
    vec3 moved=rotatePoint(sourceRotation,local,sourceOrigin);
    moved=mac(halfTime,accelerationLife.xyz,moved);

#ifdef VELOCITY_ALIGNED
    float rate=mac(-t,k,finalSpeed);
    rate=mul(rate,earlyMask);
    rate=mac(lateMask,speedDifference,rate);
    vec3 derivative=rotateVector(sourceRotation,mul(velocity,rate));
    derivative=mac(t,accelerationLife.xyz,derivative);
#endif

    if (has(flags,0x200u)) {
        float next,previous,blend;
        animationFrame(normalizedAge,next,previous,blend);
        vec4 a=animationSample(6u,vec2(next,B(0x3f6aaaabu)));
        vec4 b=animationSample(7u,vec2(previous,B(0x3f6aaaabu)));
        vec4 q=mac(sub(a,b),blend,b);
        q=mul(inversesqrt(D4(q,q)),q);
        moved=rotateAnimation(q,moved);
    }

    vec3 scale=F3(M,0x60);
    vec3 scaled=mul(scale,moved);
    vec4 row0=F4(T,0x00), row1=F4(T,0x10), row2=F4(T,0x20);
    vec3 world;
#ifdef VELOCITY_ALIGNED
    vec3 worldDerivative;
#endif

    if (has(flags,16u)) {
        float phase=mac(F(M,0x78),t,float(born));
        phase=mul(1.0/float(int(F(M,0x04))),phase);
        phase=fract(phase);
        float f=mul(B(0x41f80000u),phase);
        float negativeFrame=floor(-f);
        uint frame=uint(int(-negativeFrame));
        uint twice=frame<<1u;
        vec4 qa=palette(0u,twice-1u);
        vec4 qb=palette(1u,twice+1u);
        vec3 pa=palette(2u,twice).xyz;
        vec3 pb=palette(3u,twice-2u).xyz;
        float blend=mac(B(0x41f80000u),-phase,-negativeFrame);
        float hemisphere=D4(qa,qb);
        if (0.0>hemisphere) qb=-qb;
        vec4 q=mac(sub(qa,qb),blend,qb);
        q=mul(inversesqrt(D4(q,q)),q);
        vec3 position=mac(sub(pb,pa),blend,pa);
#ifdef VERTEX_LIGHTING
        quaternionRows(q,position,row0,row1,row2);
        world=pointRows(row0,row1,row2,scaled);
#else
        world=rotatePoint(q,scaled,position);
#endif
#ifdef VELOCITY_ALIGNED
        worldDerivative=rotateVector(q,derivative);
#endif
    } else {
        world=pointRows(row0,row1,row2,scaled);
#ifdef VELOCITY_ALIGNED
        worldDerivative=vectorRows(row0,row1,row2,derivative);
#endif
    }

    // Animation-texture variations are zero in the accepted configuration.

    sizeAngle.x=mac(animationVariation.x,variation.x,sizeAngle.x);
    sizeAngle.y=mac(animationVariation.y,variation.y,sizeAngle.y);
    float cornerX=mul(corner.x,sizeAngle.x);
    float cornerY=mul(corner.y,sizeAngle.y);

    vec3 emitterMotion=mul(F3(M,0xb0),halfTime);
    emitterMotion=mac(F3(M,0xc0),t,emitterMotion);
    world=mac(scale,emitterMotion,world);

    vec4 view0=F4(Camera,0x40);
    vec4 view1=F4(Camera,0x50);
    vec4 view2=F4(Camera,0x60);
    vec4 view3=F4(Camera,0x70);

    float angle=add(F(M,0xfc),sizeAngle.z);
#ifdef PTC_XX
    angle=mac(animationVariation.z,variation.z,angle);
#else
    angle=mac(variation.z,animationVariation.z,angle);
#endif
    angle=mac(sizeAngle.w,t,angle);
    angle=mul(B(0x3e22f983u),angle);
    angle=fract(angle);
    float sn=sin(mul(angle,6.28318530717958647692));
    float cs=cos(mul(angle,6.28318530717958647692));

    vec4 view;
    view.x=pointRow(view0,world);
    view.y=pointRow(view1,world);
    view.z=pointRow(view2,world);
    view.w=pointRow(view3,world);
    float offsetX,offsetY;

#ifdef VELOCITY_ALIGNED
    vec3 heading=add(F3(M,0xc0),worldDerivative);
    heading=mac(F3(M,0xb0),t,heading);
    vec3 ahead=mac(heading,B(0x447a0000u),world);
    float aheadX=add(vectorRow(view0,ahead),view0.w);
    float aheadY=add(vectorRow(view1,ahead),view1.w);
    float aheadZ=pointRow(view2,ahead);
    float inverseZ=1.0/view.z;
    float inverseAheadZ=1.0/aheadZ;
    float dx=mul(inverseZ,view.x);
    dx=mac(aheadX,-inverseAheadZ,dx);
    float dy=mul(inverseZ,view.y);
    dy=mac(aheadY,-inverseAheadZ,dy);
    float dx2=mul(dx,dx);
    float length2=mac(dy,dy,dx2);
    dy=add(length2==0.0?1.0:0.0,dy);
    float inverseLength=inversesqrt(mac(dy,dy,dx2));
    dx=mul(inverseLength,dx);
    dy=mul(inverseLength,dy);
    float alignedSin=mul(sn,dx);
    alignedSin=mac(dy,cs,alignedSin);
    float alignedCos=mul(cs,dx);
    alignedCos=mac(dy,-sn,alignedCos);
    offsetX=mul(cornerX,alignedSin);
    offsetX=mac(alignedCos,cornerY,offsetX);
    offsetY=mul(-cornerX,alignedCos);
    offsetY=mac(alignedSin,cornerY,offsetY);
#else
    offsetX=mul(cs,cornerX);
    offsetX=mac(cornerY,-sn,offsetX);
    offsetY=mul(sn,cornerX);
    offsetY=mac(cornerY,cs,offsetY);
#endif
    view.x=mac(F(M,0x4c),offsetX,view.x);
    view.y=mac(F(M,0x6c),offsetY,view.y);
    view.z=add(view.z,corner.z);

    vec4 clip;
    for (int i=0;i<4;++i) {
        vec4 row=F4(Camera,16*i);
        float v=mul(row.x,view.x);
        v=mac(row.y,view.y,v);
        v=mac(row.z,view.z,v);
        clip[i]=mac(row.w,view.w,v);
    }

    vec4 atlasUv=vec4(uv.xy,uv.xy);
    if (has(flags,0x100u))
        atlasUv=atlasCoordinates(atlas,uv.xy,uint(age),t);

    if (has(flags,0x80u)) {
        float next,previous,blend;
        animationFrame(normalizedAge,next,previous,blend);
        vec4 a=animationSample(8u,vec2(next,B(0x3f400000u)));
        vec4 b=animationSample(9u,vec2(previous,B(0x3f400000u)));
        colour=mac(blend,sub(a,b),add(b,colour));
    }

    vec4 overrideColour=F4(M,0x120);
    if (overrideColour.w>0.0) colour.rgb=overrideColour.rgb;

    vec3 rgb;
    float alpha;
#ifdef VERTEX_LIGHTING
    vec3 offsetWorld;
    offsetWorld.x=mac(row0.x,F(M,0x4c)*offsetX,world.x);
    offsetWorld.x=mac(row0.y,F(M,0x6c)*offsetY,offsetWorld.x);
    offsetWorld.x=mac(row0.z,corner.z,offsetWorld.x);
    offsetWorld.y=mac(row1.x,F(M,0x4c)*offsetX,world.y);
    offsetWorld.y=mac(row1.y,F(M,0x6c)*offsetY,offsetWorld.y);
    offsetWorld.y=mac(row1.z,corner.z,offsetWorld.y);
    offsetWorld.z=mac(row2.x,F(M,0x4c)*offsetX,world.z);
    offsetWorld.z=mac(row2.y,F(M,0x6c)*offsetY,offsetWorld.z);
    offsetWorld.z=mac(row2.z,corner.z,offsetWorld.z);
    vec3 source=add(F3(M,0x100),sourceOrigin);
    vec3 originWorld=pointRows(row0,row1,row2,source);
    vec3 lightingDelta=sub(offsetWorld,originWorld);
    float direction=mul(F(Light,0x80),lightingDelta.x);
    direction=mac(F(Light,0x84),lightingDelta.y,direction);
    direction=mac(F(Light,0x88),lightingDelta.z,direction);
    float facing=mul(-inversesqrt(D3(lightingDelta,lightingDelta)),direction);
    float lighting=mac(F(M,0x7c),facing,1.0);
    float red=mul(F(V20,0x590),F(V20,0x580));
    red=mul(red,colour.r);
    float green=mul(F(V20,0x584),colour.g);
    green=mul(F(V20,0x594),green);
    float blue=mul(F(V20,0x588),colour.b);
    blue=mul(F(V20,0x598),blue);
    rgb=vec3(mul(red,lighting),mul(green,lighting),mul(blue,lighting));
    alpha=mul(F(M,0xec),colour.a);
    alpha=mul(F(V20,0x58c),alpha);
    alpha=mul(F(V20,0x59c),alpha);
#else
    rgb=mul(F3(V20,0x590),colour.rgb);
    alpha=mul(F(M,0xec),colour.a);
    alpha=mul(F(V20,0x59c),alpha);
#endif
#ifdef DISTANCE_ALPHA
    // s0 retains the initial 0xa0.x load while atlas mode is disabled.
    float inverseDistanceRange=1.0/F(M,0xa0);
    vec3 distanceDelta=sub(world,F3(M,0x110));
    float distanceToCamera=sqrt(D3(distanceDelta,distanceDelta));
    float fade=mul(distanceToCamera,inverseDistanceRange);
    fade=sat(mac(-F(M,0xdc),inverseDistanceRange,fade));
    alpha=mul(alpha,fade);
#endif

    float fog=0.0;
    if (has(flags,0x40000u))
        fog=sat(mac(F(V10,0x28),clip.w,F(V10,0x2c)));
    float biasedZ=mac(F(M,0x11c),clip.w,clip.z);
    gl_Position=vec4(clip.xy,biasedZ,clip.w);
    if (cb.c[213].z!=0u)
        gl_Position.z=mul(add(gl_Position.z,gl_Position.w),0.5);
    p0=vec4(rgb,alpha);
    p1=atlasUv;
    p2=vec4(0.0,0.0,clip.z,clip.w);
    p3=vec4(fog,0.0,0.0,0.0);
}
)";

// The translated pipeline's rectangle expansion (renderer.cpp expandShader for outputs 0-3), word
// for word: the corner whose edges are perpendicular, then the parallelogram's fourth vertex.
constexpr const char* kRectGs = R"(#version 450
layout(triangles) in;
layout(triangle_strip, max_vertices = 4) out;
in gl_PerVertex { vec4 gl_Position; } gl_in[];
out gl_PerVertex { vec4 gl_Position; };
layout(location = 0) in vec4 iP0[];
layout(location = 0) out vec4 oP0;
layout(location = 1) in vec4 iP1[];
layout(location = 1) out vec4 oP1;
layout(location = 2) in vec4 iP2[];
layout(location = 2) out vec4 oP2;
layout(location = 3) in vec4 iP3[];
layout(location = 3) out vec4 oP3;
void emit(int i) {
    gl_Position = gl_in[i].gl_Position;
    oP0 = iP0[i];
    oP1 = iP1[i];
    oP2 = iP2[i];
    oP3 = iP3[i];
    EmitVertex();
}
void main() {
    vec2 p0 = gl_in[0].gl_Position.xy / gl_in[0].gl_Position.w;
    vec2 p1 = gl_in[1].gl_Position.xy / gl_in[1].gl_Position.w;
    vec2 p2 = gl_in[2].gl_Position.xy / gl_in[2].gl_Position.w;
    float d0 = abs(dot(p1 - p0, p2 - p0)), d1 = abs(dot(p0 - p1, p2 - p1)), d2 = abs(dot(p0 - p2, p1 - p2));
    int c = (d0 <= d1 && d0 <= d2) ? 0 : (d1 <= d2 ? 1 : 2);
    int a = (c + 1) % 3, b = (c + 2) % 3;
    emit(c); emit(a); emit(b);
    gl_Position = gl_in[a].gl_Position + gl_in[b].gl_Position - gl_in[c].gl_Position;
    oP0 = iP0[a] + iP0[b] - iP0[c];
    oP1 = iP1[a] + iP1[b] - iP1[c];
    oP2 = iP2[a] + iP2[b] - iP2[c];
    oP3 = iP3[a] + iP3[b] - iP3[c];
    EmitVertex();
    EndPrimitive();
}
)";

// The translated pipeline's quad expansion (expandShader with quads): corners 0, 1, 3, 2 as a strip.
constexpr const char* kQuadGs = R"(#version 450
layout(lines_adjacency) in;
layout(triangle_strip, max_vertices = 4) out;
in gl_PerVertex { vec4 gl_Position; } gl_in[];
out gl_PerVertex { vec4 gl_Position; };
layout(location = 0) in vec4 iP0[];
layout(location = 0) out vec4 oP0;
layout(location = 1) in vec4 iP1[];
layout(location = 1) out vec4 oP1;
layout(location = 2) in vec4 iP2[];
layout(location = 2) out vec4 oP2;
layout(location = 3) in vec4 iP3[];
layout(location = 3) out vec4 oP3;
void emit(int i) {
    gl_Position = gl_in[i].gl_Position;
    oP0 = iP0[i];
    oP1 = iP1[i];
    oP2 = iP2[i];
    oP3 = iP3[i];
    EmitVertex();
}
void main() {
    emit(0); emit(1); emit(3); emit(2);
    EndPrimitive();
}
)";

constexpr const char* kFs = R"(
layout(set=0,binding=3) uniform sampler2D image0;
layout(location=0) in vec4 a0;
layout(location=1) in vec4 a1;
// The PS's third interpolator consumes the VS's fog semantic, param3.
layout(location=3) in vec4 fogInput;
layout(location=0) out vec4 o0;
layout(location=1) out vec4 o1;

vec4 swz(vec4 v,uint s) {
    return vec4(v[s&3u],v[(s>>2)&3u],v[(s>>4)&3u],v[(s>>6)&3u]);
}
float halfRTZ(float x) {
    uint h=packHalf2x16(vec2(x,0.0))&0xffffu;
    float y=unpackHalf2x16(h).x;
    if (!isnan(x) && abs(y)>abs(x)) h-=1u;
    return unpackHalf2x16(h).x;
}
vec4 half4(vec4 v) {
    return vec4(halfRTZ(v.x),halfRTZ(v.y),halfRTZ(v.z),halfRTZ(v.w));
}
void main() {
    vec2 coordinate=mul(a1.xy,uintBitsToFloat(cb.c[214].xy));
    vec4 texel=texture(image0,coordinate);
    float test=mac(a0.w,texel.w,B(0xbb808081u));
    if (0.0>test) demote;

    uint flags=U(212,0);
    vec3 rgb=vec3(mul(texel.r,a0.r),mul(a0.g,texel.g),mul(a0.b,texel.b));
    float alpha=mul(a0.a,texel.a);
    if (has(flags,0x800000u)) {
        vec4 tint=F4(176,0x230);
        rgb=mac(tint.w,rgb,tint.rgb);
        rgb=mac(-tint.rgb,tint.w,rgb);
        alpha=mul(tint.w,alpha);
    }
    vec3 result=rgb;
    if (has(flags,0x400000u)) {
        float f=fogInput.x;
        float remaining=sub(1.0,f);
        result=mul(remaining,rgb);
        if (!has(flags,0x1000000u)) {
            vec3 fog=F3(172,0x10);
            result=vec3(mac(fog.r,f,rgb.r),
                        mac(f,fog.g,rgb.g),
                        mac(f,fog.b,rgb.b));
            result=mac(rgb,-f,result);
        }
    }
    float luminance=mul(B(0x3e991687u),result.r);
    luminance=mac(result.g,B(0x3f1645a2u),luminance);
    luminance=mac(result.b,B(0x3de978d5u),luminance);
    float coverage=mul(F(164,0x5c),alpha);
    coverage=mul(coverage,luminance);
    coverage=min(1.0,coverage);
    o0=swz(half4(vec4(result,alpha)),cb.c[213].x);
    o1=swz(half4(vec4(0.0,0.0,0.0,coverage)),cb.c[213].y);
}
)";


constexpr const char* kRbfHeader = R"(#version 450
layout(set=0,binding=2,std430) readonly buffer Constants { uvec4 c[]; } cb;
uint U(int b,int o) { return cb.c[b+o/16][(o/4)&3]; }
float F(int b,int o) { return uintBitsToFloat(U(b,o)); }
vec4 F4(int b,int o) { return vec4(F(b,o),F(b,o+4),F(b,o+8),F(b,o+12)); }
float F(uint x) { return uintBitsToFloat(x); }
uint U(float x) { return floatBitsToUint(x); }
)";

// T#/sampler pairs are resolved by sample PC, including the texture supplied in
// the PS user registers. All three translated images are sampler2D.
constexpr const char* kRbfFs = R"(
layout(set=0,binding=3) uniform sampler2D image0;
layout(set=0,binding=5) uniform sampler2D rbfImage[2];
layout(location=0) in vec4 a0;
layout(location=1) in vec4 a1;
layout(location=2) in vec4 a2;
layout(location=3) in vec4 a3;
layout(location=0) out vec4 o0;
layout(location=1) out vec4 o1;
vec4 rbfSwizzle(vec4 v,uint s) {
    return vec4(v[s&3u],v[(s>>2)&3u],v[(s>>4)&3u],v[(s>>6)&3u]);
}
vec4 rbfHalf(vec4 v) {
    return vec4(unpackHalf2x16(packHalf2x16(v.xy)),
                unpackHalf2x16(packHalf2x16(v.zw)));
}
void main() {
    // PC 0x24: initial user T#/sampler. Execute before the alpha test (WQM).
    vec2 uv=a1.xy;
    uv*=uintBitsToFloat(cb.c[214].xy);
    vec4 texel=texture(image0,uv);
    float test=a0.w*texel.w+F(0xbb808081u);
    if (0.0>test) discard;

    // PC 0x6c: material T# at 0x00, sampler at 0x40.
    uv=a1.zw;
    uv*=uintBitsToFloat(cb.c[240].xy);
    vec4 normal=texture(rbfImage[0],uv);
    float inverseW=1.0/a2.w;
    vec3 rgb=vec3(texel.x*a0.x,a0.y*texel.y,a0.z*texel.z);
    float alpha=a0.w*texel.w;
    float nx=2.0*normal.x+-1.0;
    float ny=2.0*normal.y+-1.0;
    float sx=(-F(172,0))*nx+a2.x;
    float sy=(-F(172,0))*ny+a2.y;
    uv=vec2(sx*inverseW,sy*inverseW);
    // PC 0x110: material T# at 0x20, sampler at 0x50.
    uv*=uintBitsToFloat(cb.c[241].xy);
    vec3 scene=texture(rbfImage[1],uv).rgb;
    float remaining=1.0-normal.w;
    vec3 modulation=vec3(remaining+scene.x,remaining+scene.y,remaining+scene.z);
    modulation=scene*(-remaining)+modulation;
    rgb=rgb*modulation;

    uint flags=U(212,0);
    if ((flags&0x800000u)!=0u) {
        vec4 tint=F4(176,0x230);
        rgb=tint.w*rgb+tint.rgb;
        rgb=(-tint.rgb)*tint.w+rgb;
        alpha=tint.w*alpha;
    }
    if ((flags&0x400000u)!=0u) {
        remaining=1.0-a3.x;
        vec3 faded=remaining*rgb;
        float fadedAlpha=remaining*alpha;
        if ((flags&0x1000000u)!=0u) rgb=faded;
        else alpha=fadedAlpha;
    }
    float luminance=F(0x3e991687u)*rgb.x;
    luminance=rgb.y*F(0x3f1645a2u)+luminance;
    luminance=rgb.z*F(0x3de978d5u)+luminance;
    float coverage=F(164,0x5c)*alpha;
    coverage=coverage*luminance;
    coverage=min(1.0,coverage);
    // The reference translates v_cvt_pkrtz with packHalf2x16, without an RTZ fixup.
    o0=rbfSwizzle(rbfHalf(vec4(rgb,alpha)),cb.c[213].x);
    o1=rbfSwizzle(rbfHalf(vec4(0.0,0.0,0.0,coverage)),cb.c[213].y);
}
)";

// MN instruction order is kept separately from the verified XX shaders.
// E retains the translated execution mask; A permits driver contraction.
// The two MN programs differ in register allocation as well as distance alpha.
constexpr const char* kMnVs = R"(
#define E if ((exec_lo & 1u)!=0u)
#define A(dst,expression) E dst=U(expression)
void main() {
uint exec_hi=0u,exec_lo=0u,s0=0u,s1=0u,s10=0u,s11=0u,s12=0u,s13=0u,s14=0u,s15=0u;
uint s16=0u,s17=0u,s18=0u,s19=0u,s2=0u,s20=0u,s21=0u,s22=0u,s23=0u,s24=0u;
uint s25=0u,s26=0u,s27=0u,s28=0u,s29=0u,s3=0u,s30=0u,s31=0u,s32=0u,s33=0u;
uint s34=0u,s35=0u,s36=0u,s37=0u,s38=0u,s39=0u,s4=0u,s40=0u,s41=0u,s42=0u;
uint s43=0u,s44=0u,s45=0u,s46=0u,s47=0u,s48=0u,s49=0u,s5=0u,s50=0u,s51=0u;
#ifdef MN_DISTANCE
uint s52=0u,s53=0u,s54=0u,s55=0u,s56=0u,s57=0u,s58=0u,s59=0u,s6=0u,s60=0u;
uint s7=0u,s8=0u,s9=0u,v0=0u,v1=0u,v10=0u,v106=0u,v11=0u,v12=0u,v13=0u;
uint v14=0u,v15=0u,v16=0u,v17=0u,v18=0u,v19=0u,v2=0u,v20=0u,v21=0u,v22=0u;
uint v23=0u,v24=0u,v25=0u,v26=0u,v27=0u,v28=0u,v29=0u,v3=0u,v30=0u,v31=0u;
uint v32=0u,v33=0u,v34=0u,v35=0u,v36=0u,v37=0u,v38=0u,v39=0u,v4=0u,v40=0u;
uint v41=0u,v42=0u,v43=0u,v44=0u,v45=0u,v46=0u,v47=0u,v48=0u,v49=0u,v5=0u;
uint v50=0u,v51=0u,v52=0u,v53=0u,v6=0u,v7=0u,v8=0u,v9=0u,vcc_hi=0u,vcc_lo=0u;
#else
uint s52=0u,s53=0u,s54=0u,s55=0u,s56=0u,s57=0u,s58=0u,s6=0u,s7=0u,s8=0u;
uint s9=0u,v0=0u,v1=0u,v10=0u,v106=0u,v11=0u,v12=0u,v13=0u,v14=0u,v15=0u;
uint v16=0u,v17=0u,v18=0u,v19=0u,v2=0u,v20=0u,v21=0u,v22=0u,v23=0u,v24=0u;
uint v25=0u,v26=0u,v27=0u,v28=0u,v29=0u,v3=0u,v30=0u,v31=0u,v32=0u,v33=0u;
uint v34=0u,v35=0u,v36=0u,v37=0u,v38=0u,v39=0u,v4=0u,v40=0u,v41=0u,v42=0u;
uint v43=0u,v44=0u,v45=0u,v46=0u,v47=0u,v48=0u,v49=0u,v5=0u,v50=0u,v51=0u;
uint v52=0u,v53=0u,v6=0u,v7=0u,v8=0u,v9=0u,vcc_hi=0u,vcc_lo=0u;
#endif
bool scc = false;
uint pc=0u;
exec_lo = 1u;
v0 = uint(gl_VertexIndex);
v1 = uint(gl_InstanceIndex);
v2 = uint(gl_InstanceIndex);
v3 = uint(gl_InstanceIndex);
for (uint guard = 0u; guard < 100000u; ++guard) {
switch (pc) {
case 0u:
#ifdef MN_DISTANCE
vcc_hi = 0x000001d7u;
#else
vcc_hi = 0x000001d1u;
#endif
{ uvec4 f = floatBitsToUint(fetch(0u)); v4=f.x; v5=f.y; v6=f.z; v7=f.w; }
{ uvec4 f = floatBitsToUint(fetch(1u)); v8=f.x; v9=f.y; v10=f.z; v11=f.w; }
{ uvec4 f = floatBitsToUint(fetch(2u)); v12=f.x; v13=f.y; v14=f.z; v15=f.w; }
{ uvec4 f = floatBitsToUint(fetch(3u)); v16=f.x; v17=f.y; v18=f.z; v19=f.w; }
{ uvec4 f = floatBitsToUint(fetch(4u)); v20=f.x; v21=f.y; v22=f.z; v23=f.w; }
{ uvec4 f = floatBitsToUint(fetch(5u)); v24=f.x; v25=f.y; v26=f.z; v27=f.w; }
{ uvec4 f = floatBitsToUint(fetch(6u)); v28=f.x; v29=f.y; v30=f.z; v31=f.w; }
{ uvec4 f = floatBitsToUint(fetch(7u)); v32=f.x; v33=f.y; v34=f.z; v35=f.w; }
{ uvec4 f = floatBitsToUint(fetch(8u)); v36=f.x; v37=f.y; v38=f.z; v39=f.w; }
{ uvec4 f = floatBitsToUint(fetch(9u)); v40=f.x; v41=f.y; v42=f.z; v43=f.w; }
{ uvec4 f = floatBitsToUint(fetch(10u)); v44=f.x; v45=f.y; v46=f.z; v47=f.w; }
case 1u:
E v51 = uint(int(clamp(F(v15), -2147483648.0, 2147483520.0)));
E v49 = uint(int(clamp(F(v27), -2147483648.0, 2147483520.0)));
E v0 = (0u);
E v1 = (0u);
E v2 = (0u);
E v3 = (0u);
E v19 = (0u);
E v48 = (0u);
E v33 = (0u);
E v34 = (0u);
E v47 = (0u);
E v29 = (0u);
E v30 = (0u);
E v32 = (0u);
E v28 = (0u);
E v15 = (0u);
E v27 = (0u);
E v50 = (0u);
s0 = U(96,0xa0);
s1 = U(96,0xa4);
s2 = U(96,0xa8);
s3 = U(96,0xac);
E v7 = uint(int(clamp(F(s2), -2147483648.0, 2147483520.0)));
vcc_lo = ((exec_lo & 1u) != 0u && (int(v7) < int(v51))) ? 1u : 0u; vcc_hi = 0u;
E v52 = (vcc_lo & 1u) != 0u ? 1u : 0u;
E v53 = uint(int(clamp(F(s3), -2147483648.0, 2147483520.0)));
E v52 = v53 * v52;
{ uint a_ = v7; uint b_ = v51; E v7 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
E v7 = (max(v7, 0u) - min(v7, 0u)) + v52;
vcc_lo = ((exec_lo & 1u) != 0u && (int(v7) < int(v49))) ? 1u : 0u; vcc_hi = 0u;
s2 = ((exec_lo & 1u) != 0u && (int(0u) <= int(v7))) ? 1u : 0u; s3 = 0u;
{ uint lo_ = s2 & vcc_lo; uint hi_ = s3 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
scc = (vcc_lo | vcc_hi) != 0u;
{ uint lo_ = vcc_lo; uint hi_ = vcc_hi; s14 = exec_lo; s15 = exec_hi; exec_lo = lo_ & exec_lo; exec_hi = hi_ & exec_hi; scc = (exec_lo & 1u) != 0u; }
if ((exec_lo & 1u) == 0u) { pc = 21u; break; }
case 2u:
A(v0,float(int(v49)));
A(v0,1.0 / F(v0));
A(v50,float(int(v7)));
A(v19,F(v50) * F(v0));
#ifdef MN_DISTANCE
s60 = U(152,0x0);
vcc_lo = s60 & 32u;
#else
s56 = U(152,0x0);
vcc_lo = s56 & 32u;
#endif
scc = vcc_lo != 0u;
if (!scc) { pc = 4u; break; }
case 3u:
E v0 = uint(int(clamp(F(s1), -2147483648.0, 2147483520.0)));
{ uint a_ = v0; uint b_ = v7; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
A(v0,float(int(v0)));
A(v48,float(bitfieldExtract(int(4u), 0, 4)) * 0.0625);
A(v33,float(bitfieldExtract(int(4u), 0, 4)) * 0.0625);
#ifdef MN_DISTANCE
s1 = U(96,0x0);
s2 = U(96,0x90);
s3 = U(96,0x94);
E v1 = uint(int(clamp(F(s1), -2147483648.0, 2147483520.0)));
#else
s2 = U(96,0x0);
s0 = U(96,0x90);
s1 = U(96,0x94);
E v1 = uint(int(clamp(F(s2), -2147483648.0, 2147483520.0)));
#endif
A(v1,float(int(v1)));
A(v1,1.0 / F(v1));
A(v0,F(v0) * F(v1) + F(0x461c4000u));
A(v15,fract(F(v0)));
#ifdef MN_DISTANCE
A(v0,F(s3) * F(v15));
#else
A(v0,F(s1) * F(v15));
#endif
A(v52,floor(F(v0)));
A(v2,F(0x3fc00000u) + F(v52));
#ifdef MN_DISTANCE
A(v0,1.0 / F(s2));
#else
A(v0,1.0 / F(s0));
#endif
A(v1,0.5 + F(v52));
A(v47,F(v0) * F(v2));
A(v32,F(v0) * F(v1));
{
vec2 uv_ = vec2(F(v47), F(v48));
uv_.xy *= uintBitsToFloat(cb.c[230].xy);
{ vec4 t_ = vec4(textureLod(animationImage[0], uv_, 0.0));
E v27 = U(t_[0]);
E v28 = U(t_[1]);
E v29 = U(t_[2]);
E v30 = U(t_[3]);
}
}
{
vec2 uv_ = vec2(F(v32), F(v33));
uv_.xy *= uintBitsToFloat(cb.c[231].xy);
{ vec4 t_ = vec4(textureLod(animationImage[1], uv_, 0.0));
E v0 = U(t_[0]);
E v1 = U(t_[1]);
E v2 = U(t_[2]);
E v3 = U(t_[3]);
}
}
E v48 = (0x3daaaaabu);
E v33 = (0x3daaaaabu);
{
vec2 uv_ = vec2(F(v47), F(v48));
uv_.xy *= uintBitsToFloat(cb.c[232].xy);
{ vec4 t_ = vec4(textureLod(animationImage[2], uv_, 0.0));
E v47 = U(t_[0]);
E v48 = U(t_[1]);
E v49 = U(t_[2]);
}
}
{
vec2 uv_ = vec2(F(v32), F(v33));
uv_.xy *= uintBitsToFloat(cb.c[233].xy);
{ vec4 t_ = vec4(textureLod(animationImage[3], uv_, 0.0));
E v32 = U(t_[0]);
E v33 = U(t_[1]);
E v34 = U(t_[2]);
}
}
#ifdef MN_DISTANCE
A(v52,F(v15) * F(s3) + (-F(v52)));
#else
A(v52,F(v15) * F(s1) + (-F(v52)));
#endif
A(v15,F(v27) - F(v0));
A(v27,F(v28) - F(v1));
A(v0,F(v15) * F(v52) + F(v0));
A(v15,F(v0) * F(v0));
A(v1,F(v27) * F(v52) + F(v1));
A(v27,F(v29) - F(v2));
A(v15,F(v1) * F(v1) + F(v15));
A(v2,F(v27) * F(v52) + F(v2));
A(v27,F(v30) - F(v3));
A(v15,F(v2) * F(v2) + F(v15));
A(v3,F(v27) * F(v52) + F(v3));
A(v15,F(v3) * F(v3) + F(v15));
A(v27,inversesqrt(F(v15)));
A(v28,F(v47) - F(v32));
A(v29,F(v48) - F(v33));
A(v30,F(v49) - F(v34));
A(v48,F(v27) * F(v0));
A(v47,F(v27) * F(v1));
A(v15,F(v27) * F(v2));
A(v49,F(v27) * F(v3));
A(v32,F(v28) * F(v52) + F(v32));
A(v33,F(v29) * F(v52) + F(v33));
A(v34,F(v30) * F(v52) + F(v34));
pc = 5u; break;
case 4u:
s16 = U(96,0x40);
s17 = U(96,0x44);
s18 = U(96,0x48);
s19 = U(96,0x4c);
s20 = U(96,0x50);
s21 = U(96,0x54);
s22 = U(96,0x58);
s23 = U(96,0x5c);
E v32 = (s16);
E v33 = (s17);
E v34 = (s18);
E v48 = (s20);
E v47 = (s21);
E v15 = (s22);
E v49 = (s23);
case 5u:
E v29 = (0u);
#ifdef MN_DISTANCE
vcc_lo = s60 & 64u;
#else
vcc_lo = s56 & 64u;
#endif
scc = vcc_lo != 0u;
E v30 = (0u);
E v28 = (0u);
if (!scc) { pc = 7u; break; }
case 6u:
E v3 = (0x3ed55555u);
E v1 = (0x3ed55555u);
#ifdef MN_DISTANCE
s2 = U(96,0x90);
s3 = U(96,0x94);
A(v0,F(s3) * F(v19));
#else
s16 = U(96,0x90);
s17 = U(96,0x94);
A(v0,F(s17) * F(v19));
#endif
A(v53,floor(F(v0)));
A(v2,F(0x3fc00000u) + F(v53));
#ifdef MN_DISTANCE
A(v0,1.0 / F(s2));
#else
A(v0,1.0 / F(s16));
#endif
A(v27,0.5 + F(v53));
A(v2,F(v0) * F(v2));
A(v0,F(v0) * F(v27));
{
vec2 uv_ = vec2(F(v2), F(v3));
uv_.xy *= uintBitsToFloat(cb.c[234].xy);
{ vec4 t_ = vec4(textureLod(animationImage[4], uv_, 0.0));
E v27 = U(t_[0]);
E v28 = U(t_[1]);
E v29 = U(t_[2]);
}
}
{
vec2 uv_ = vec2(F(v0), F(v1));
uv_.xy *= uintBitsToFloat(cb.c[235].xy);
{ vec4 t_ = vec4(textureLod(animationImage[5], uv_, 0.0));
E v0 = U(t_[0]);
E v1 = U(t_[1]);
E v2 = U(t_[2]);
}
}
#ifdef MN_DISTANCE
A(v53,F(s3) * F(v19) + (-F(v53)));
#else
A(v53,F(s17) * F(v19) + (-F(v53)));
#endif
A(v27,F(v27) - F(v0));
A(v28,F(v28) - F(v1));
A(v52,F(v29) - F(v2));
A(v29,F(v53) * F(v27) + F(v0));
A(v30,F(v53) * F(v28) + F(v1));
A(v28,F(v53) * F(v52) + F(v2));
case 7u:
A(v1,F(v50) * F(v35));
A(v27,(F(v50) * F(v50) + F(v50)) * 0.5);
A(v0,F(v35) - F(v31));
#ifdef MN_DISTANCE
s1 = U(96,0x80);
E v2 = uint(int(clamp(F(s1), -2147483648.0, 2147483520.0)));
#else
s0 = U(96,0x80);
E v2 = uint(int(clamp(F(s0), -2147483648.0, 2147483520.0)));
#endif
A(v52,float(int(v2)));
A(v3,1.0 / F(v52));
A(v3,F(v31) * F(v3));
A(v31,(-F(v52)) * F(v3));
A(v53,1.0 + F(v52));
A(v31,F(v31) * F(v53));
A(v52,F(v52) * F(v35));
{ uint a_ = v7; uint b_ = v2; E v35 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (int(v7) < int(v2))) ? 1u : 0u; vcc_hi = 0u;
A(v52,0.5 * F(v31) + F(v52));
A(v31,float(int(v35)));
A(v1,F(v3) * (-F(v27)) + F(v1));
E v3 = (vcc_lo & 1u) != 0u ? 0x3f800000u : 0u;
E v2 = (vcc_lo & 1u) != 0u ? 0u : 0x3f800000u;
A(v52,F(v31) * F(v0) + F(v52));
A(v0,F(v1) * F(v3));
A(v0,F(v52) * F(v2) + F(v0));
A(v3,F(v16) * F(v0) + F(v12));
A(v31,F(v49) * F(v3));
A(v1,F(v17) * F(v0) + F(v13));
A(v16,(-F(v47)) * F(v3));
A(v12,F(v15) * F(v3));
A(v2,F(v18) * F(v0) + F(v14));
A(v0,F(v48) * F(v3));
A(v17,F(v49) * F(v1) + F(v12));
A(v31,F(v1) * (-F(v15)) + F(v31));
A(v16,F(v1) * F(v48) + F(v16));
A(v31,F(v2) * F(v47) + F(v31));
A(v0,F(v1) * F(v47) + F(v0));
A(v16,F(v2) * F(v49) + F(v16));
A(v17,F(v2) * (-F(v48)) + F(v17));
A(v2,F(v15) * F(v2) + F(v0));
A(v32,F(v31) * F(v49) + F(v32));
A(v33,F(v17) * F(v49) + F(v33));
A(v34,F(v16) * F(v49) + F(v34));
A(v32,F(v2) * F(v48) + F(v32));
A(v33,F(v48) * (-F(v16)) + F(v33));
A(v34,F(v17) * F(v48) + F(v34));
A(v32,F(v16) * F(v47) + F(v32));
A(v33,F(v2) * F(v47) + F(v33));
A(v34,F(v47) * (-F(v31)) + F(v34));
#ifdef MN_DISTANCE
vcc_lo = s60 & 0x00000200u;
#else
vcc_lo = s56 & 0x00000200u;
#endif
scc = vcc_lo != 0u;
A(v32,F(v15) * (-F(v17)) + F(v32));
A(v33,F(v31) * F(v15) + F(v33));
A(v34,F(v2) * F(v15) + F(v34));
A(v17,F(v25) * F(v27) + F(v33));
A(v32,F(v27) * F(v24) + F(v32));
A(v34,F(v27) * F(v26) + F(v34));
if (!scc) { pc = 9u; break; }
case 8u:
E v1 = (0x3f6aaaabu);
E v13 = (0x3f6aaaabu);
#ifdef MN_DISTANCE
s2 = U(96,0x90);
s3 = U(96,0x94);
A(v0,F(s3) * F(v19));
#else
s16 = U(96,0x90);
s17 = U(96,0x94);
A(v0,F(s17) * F(v19));
#endif
A(v24,floor(F(v0)));
A(v0,F(0x3fc00000u) + F(v24));
#ifdef MN_DISTANCE
A(v2,1.0 / F(s2));
#else
A(v2,1.0 / F(s16));
#endif
A(v3,0.5 + F(v24));
A(v0,F(v2) * F(v0));
A(v12,F(v2) * F(v3));
{
vec2 uv_ = vec2(F(v0), F(v1));
uv_.xy *= uintBitsToFloat(cb.c[236].xy);
{ vec4 t_ = vec4(textureLod(animationImage[6], uv_, 0.0));
E v0 = U(t_[0]);
E v1 = U(t_[1]);
E v2 = U(t_[2]);
E v3 = U(t_[3]);
}
}
{
vec2 uv_ = vec2(F(v12), F(v13));
uv_.xy *= uintBitsToFloat(cb.c[237].xy);
{ vec4 t_ = vec4(textureLod(animationImage[7], uv_, 0.0));
E v12 = U(t_[0]);
E v13 = U(t_[1]);
E v14 = U(t_[2]);
E v15 = U(t_[3]);
}
}
#ifdef MN_DISTANCE
A(v24,F(s3) * F(v19) + (-F(v24)));
#else
A(v24,F(s17) * F(v19) + (-F(v24)));
#endif
A(v0,F(v0) - F(v12));
A(v1,F(v1) - F(v13));
A(v12,F(v0) * F(v24) + F(v12));
A(v25,F(v12) * F(v12));
A(v1,F(v24) * F(v1) + F(v13));
A(v13,F(v2) - F(v14));
A(v3,F(v3) - F(v15));
A(v25,F(v1) * F(v1) + F(v25));
A(v14,F(v13) * F(v24) + F(v14));
A(v25,F(v14) * F(v14) + F(v25));
A(v15,F(v3) * F(v24) + F(v15));
A(v25,F(v15) * F(v15) + F(v25));
A(v3,inversesqrt(F(v25)));
A(v2,F(v3) * F(v15));
A(v0,F(v3) * F(v14));
A(v1,F(v3) * F(v1));
A(v13,F(v32) * F(v2));
A(v3,F(v3) * F(v12));
A(v15,(-F(v1)) * F(v32));
A(v24,F(v32) * F(v0));
A(v12,(-F(v0)) * F(v17) + F(v13));
A(v14,F(v32) * F(v3));
A(v15,F(v3) * F(v17) + F(v15));
A(v24,F(v2) * F(v17) + F(v24));
A(v12,F(v1) * F(v34) + F(v12));
A(v14,F(v1) * F(v17) + F(v14));
A(v15,F(v2) * F(v34) + F(v15));
A(v24,F(v34) * (-F(v3)) + F(v24));
A(v17,F(v2) * F(v12));
A(v16,F(v2) * F(v24));
A(v2,F(v2) * F(v15));
A(v14,F(v0) * F(v34) + F(v14));
A(v13,F(v3) * F(v14) + F(v17));
A(v16,F(v3) * (-F(v15)) + F(v16));
A(v2,F(v24) * F(v3) + F(v2));
A(v13,F(v15) * F(v1) + F(v13));
A(v16,F(v14) * F(v1) + F(v16));
A(v2,F(v1) * (-F(v12)) + F(v2));
A(v32,(-F(v24)) * F(v0) + F(v13));
A(v17,F(v0) * F(v12) + F(v16));
A(v34,F(v0) * F(v14) + F(v2));
case 9u:
#ifdef MN_DISTANCE
vcc_lo = s60 & 16u;
#else
vcc_lo = s56 & 16u;
#endif
scc = vcc_lo != 0u;
#ifdef MN_DISTANCE
s56 = U(96,0x60);
s57 = U(96,0x64);
s58 = U(96,0x68);
s59 = U(96,0x6c);
A(v33,F(s56) * F(v32));
A(v32,F(s57) * F(v17));
A(v31,F(s58) * F(v34));
#else
s0 = U(96,0x60);
s1 = U(96,0x64);
s2 = U(96,0x68);
s3 = U(96,0x6c);
A(v33,F(s0) * F(v32));
A(v32,F(s1) * F(v17));
A(v31,F(s2) * F(v34));
#endif
if (!scc) { pc = 11u; break; }
case 10u:
A(v0,float(int(v51)));
#ifdef MN_DISTANCE
s1 = 0x41f80000u;
s2 = U(96,0x4);
s3 = U(96,0x78);
E v1 = uint(int(clamp(F(s2), -2147483648.0, 2147483520.0)));
#else
s24 = 0x41f80000u;
s25 = U(96,0x4);
s20 = U(96,0x78);
E v1 = uint(int(clamp(F(s25), -2147483648.0, 2147483520.0)));
#endif
A(v1,float(int(v1)));
A(v1,1.0 / F(v1));
#ifdef MN_DISTANCE
A(v0,F(s3) * F(v50) + F(v0));
#else
A(v0,F(s20) * F(v50) + F(v0));
#endif
A(v0,F(v1) * F(v0));
A(v34,fract(F(v0)));
A(v0,F(0x41f80000u) * F(v34));
A(v47,floor((-F(v0))));
E v0 = uint(int(clamp((-F(v47)), -2147483648.0, 2147483520.0)));
E v24 = v0 << (1u & 31u);
E v0 = (max(0xffffffffu, 0u) - min(0xffffffffu, 0u)) + v24;
E v12 = (max(1u, 0u) - min(1u, 0u)) + v24;
{ uvec4 f = floatBitsToUint(palette(0u,v0)); v0=f[0]; v1=f[1]; v2=f[2]; v3=f[3]; }
{ uvec4 f = floatBitsToUint(palette(1u,v12)); v12=f[0]; v13=f[1]; v14=f[2]; v15=f[3]; }
{ uvec4 f = floatBitsToUint(palette(2u,v24)); v16=f[0]; v17=f[1]; v18=f[2]; }
E v24 = (max(0xfffffffeu, 0u) - min(0xfffffffeu, 0u)) + v24;
{ uvec4 f = floatBitsToUint(palette(3u,v24)); v24=f[0]; v25=f[1]; v26=f[2]; }
#ifdef MN_DISTANCE
A(v47,F(s1) * (-F(v34)) + (-F(v47)));
#else
A(v47,F(s24) * (-F(v34)) + (-F(v47)));
#endif
A(v35,F(v0) * F(v12));
A(v35,F(v13) * F(v1) + F(v35));
A(v35,F(v14) * F(v2) + F(v35));
A(v35,F(v15) * F(v3) + F(v35));
vcc_lo = ((exec_lo & 1u) != 0u && (F(0u) > F(v35))) ? 1u : 0u; vcc_hi = 0u;
E v12 = (vcc_lo & 1u) != 0u ? (v12 ^ 0x80000000u) : v12;
A(v35,F(v0) - F(v12));
E v34 = (vcc_lo & 1u) != 0u ? (v13 ^ 0x80000000u) : v13;
A(v1,F(v1) - F(v34));
A(v12,F(v35) * F(v47) + F(v12));
E v35 = (vcc_lo & 1u) != 0u ? (v14 ^ 0x80000000u) : v14;
A(v14,F(v12) * F(v12));
A(v0,F(v2) - F(v35));
E v2 = (vcc_lo & 1u) != 0u ? (v15 ^ 0x80000000u) : v15;
A(v34,F(v1) * F(v47) + F(v34));
A(v1,F(v34) * F(v34) + F(v14));
A(v3,F(v3) - F(v2));
A(v35,F(v0) * F(v47) + F(v35));
A(v1,F(v35) * F(v35) + F(v1));
A(v2,F(v3) * F(v47) + F(v2));
A(v1,F(v2) * F(v2) + F(v1));
A(v3,inversesqrt(F(v1)));
A(v2,F(v3) * F(v2));
A(v0,F(v3) * F(v35));
A(v1,F(v3) * F(v34));
A(v34,F(v33) * F(v2));
A(v3,F(v3) * F(v12));
A(v15,(-F(v1)) * F(v33));
A(v35,F(v33) * F(v0));
A(v13,F(v24) - F(v16));
A(v12,F(v33) * F(v3));
A(v14,F(v32) * F(v3) + F(v15));
A(v25,F(v25) - F(v17));
A(v26,F(v26) - F(v18));
A(v34,F(v32) * (-F(v0)) + F(v34));
A(v35,F(v2) * F(v32) + F(v35));
A(v34,F(v1) * F(v31) + F(v34));
A(v16,F(v13) * F(v47) + F(v16));
A(v12,F(v1) * F(v32) + F(v12));
A(v14,F(v2) * F(v31) + F(v14));
A(v35,F(v31) * (-F(v3)) + F(v35));
A(v17,F(v25) * F(v47) + F(v17));
A(v18,F(v26) * F(v47) + F(v18));
A(v16,F(v34) * F(v2) + F(v16));
A(v12,F(v0) * F(v31) + F(v12));
A(v17,F(v35) * F(v2) + F(v17));
A(v18,F(v14) * F(v2) + F(v18));
A(v13,F(v3) * F(v12) + F(v16));
A(v15,(-F(v14)) * F(v3) + F(v17));
A(v18,F(v35) * F(v3) + F(v18));
A(v13,F(v14) * F(v1) + F(v13));
A(v15,F(v12) * F(v1) + F(v15));
A(v18,F(v1) * (-F(v34)) + F(v18));
#ifdef MN_DISTANCE
A(v49,(-F(v35)) * F(v0) + F(v13));
A(v51,F(v0) * F(v34) + F(v15));
A(v52,F(v0) * F(v12) + F(v18));
#else
A(v17,(-F(v35)) * F(v0) + F(v13));
A(v15,F(v34) * F(v0) + F(v15));
A(v18,F(v12) * F(v0) + F(v18));
#endif
pc = 12u; break;
case 11u:
s16 = U(120,0x0);
s17 = U(120,0x4);
s18 = U(120,0x8);
s19 = U(120,0xc);
s20 = U(120,0x10);
s21 = U(120,0x14);
s22 = U(120,0x18);
s23 = U(120,0x1c);
s24 = U(120,0x20);
s25 = U(120,0x24);
s26 = U(120,0x28);
s27 = U(120,0x2c);
E v1 = (s19);
E v2 = (s23);
E v0 = (s27);
A(v1,F(s16) * F(v33) + F(v1));
A(v2,F(s20) * F(v33) + F(v2));
A(v0,F(s24) * F(v33) + F(v0));
#ifdef MN_DISTANCE
A(v49,F(s17) * F(v32) + F(v1));
A(v51,F(s21) * F(v32) + F(v2));
A(v52,F(s25) * F(v32) + F(v0));
A(v49,F(s18) * F(v31) + F(v49));
A(v51,F(s22) * F(v31) + F(v51));
A(v52,F(s26) * F(v31) + F(v52));
#else
A(v17,F(s17) * F(v32) + F(v1));
A(v15,F(s21) * F(v32) + F(v2));
A(v18,F(s25) * F(v32) + F(v0));
A(v17,F(s18) * F(v31) + F(v17));
A(v15,F(s22) * F(v31) + F(v15));
A(v18,F(s26) * F(v31) + F(v18));
#endif
case 12u:
A(v40,F(v29) * F(v44) + F(v40));
A(v2,F(v4) * F(v40));
A(v41,F(v30) * F(v45) + F(v41));
A(v3,F(v5) * F(v41));
#ifdef MN_DISTANCE
vcc_lo = s60 & 0x00000100u;
#else
vcc_lo = s56 & 0x00000100u;
#endif
scc = vcc_lo != 0u;
E v33 = (v9);
E v34 = (v10);
E v47 = (v11);
#ifdef MN_DISTANCE
s1 = U(96,0xfc);
#else
s57 = U(96,0xfc);
#endif
s48 = U(96,0xb0);
s49 = U(96,0xb4);
s50 = U(96,0xb8);
s51 = U(96,0xbc);
s52 = U(96,0xc0);
s53 = U(96,0xc4);
s54 = U(96,0xc8);
s55 = U(96,0xcc);
s16 = U(144,0x40);
s17 = U(144,0x44);
s18 = U(144,0x48);
s19 = U(144,0x4c);
s20 = U(144,0x50);
s21 = U(144,0x54);
s22 = U(144,0x58);
s23 = U(144,0x5c);
s24 = U(144,0x60);
s25 = U(144,0x64);
s26 = U(144,0x68);
s27 = U(144,0x6c);
s28 = U(144,0x70);
s29 = U(144,0x74);
s30 = U(144,0x78);
s31 = U(144,0x7c);
#ifdef MN_DISTANCE
s2 = U(96,0x4c);
#else
s58 = U(96,0x4c);
#endif
s32 = U(144,0x0);
s33 = U(144,0x4);
s34 = U(144,0x8);
s35 = U(144,0xc);
s36 = U(144,0x10);
s37 = U(144,0x14);
s38 = U(144,0x18);
s39 = U(144,0x1c);
s40 = U(144,0x20);
s41 = U(144,0x24);
s42 = U(144,0x28);
s43 = U(144,0x2c);
s44 = U(144,0x30);
s45 = U(144,0x34);
s46 = U(144,0x38);
s47 = U(144,0x3c);
#ifdef MN_DISTANCE
A(v4,F(s1) + F(v42));
A(v5,F(v46) * F(v28) + F(v4));
A(v12,F(s48) * F(v27));
A(v5,F(v43) * F(v50) + F(v5));
A(v5,F(0x3e22f983u) * F(v5));
A(v13,F(s49) * F(v27));
A(v12,F(s52) * F(v50) + F(v12));
A(v5,fract(F(v5)));
E v14 = (s19);
A(v49,F(s56) * F(v12) + F(v49));
A(v12,F(s50) * F(v27));
A(v13,F(s53) * F(v50) + F(v13));
A(v4,cos(F(v5) * 6.283185307179586));
A(v17,F(s16) * F(v49) + F(v14));
E v16 = (s23);
A(v51,F(s57) * F(v13) + F(v51));
A(v12,F(s54) * F(v50) + F(v12));
A(v0,F(v4) * F(v2));
A(v1,sin(F(v5) * 6.283185307179586));
A(v5,F(s20) * F(v49) + F(v16));
A(v17,F(s17) * F(v51) + F(v17));
A(v52,F(s58) * F(v12) + F(v52));
A(v6,F(s27) + F(v6));
A(v0,F(v3) * (-F(v1)) + F(v0));
A(v1,F(v1) * F(v2));
A(v17,F(s18) * F(v52) + F(v17));
A(v5,F(s21) * F(v51) + F(v5));
A(v12,F(s22) * F(v52) + F(v5));
A(v17,F(s2) * F(v0) + F(v17));
E v0 = (s31);
A(v1,F(v3) * F(v4) + F(v1));
A(v6,F(s24) * F(v49) + F(v6));
A(v4,F(s32) * F(v17));
A(v2,F(s25) * F(v51) + F(v6));
A(v12,F(s59) * F(v1) + F(v12));
A(v1,F(s36) * F(v17));
A(v0,F(s28) * F(v49) + F(v0));
A(v5,F(s44) * F(v17));
A(v4,F(s33) * F(v12) + F(v4));
A(v2,F(s26) * F(v52) + F(v2));
A(v0,F(s29) * F(v51) + F(v0));
A(v1,F(s37) * F(v12) + F(v1));
A(v15,F(s34) * F(v2) + F(v4));
A(v3,F(s30) * F(v52) + F(v0));
A(v4,F(s45) * F(v12) + F(v5));
A(v5,F(s40) * F(v17));
A(v1,F(s38) * F(v2) + F(v1));
A(v27,F(s39) * F(v3) + F(v1));
A(v15,F(s35) * F(v3) + F(v15));
A(v4,F(s46) * F(v2) + F(v4));
A(v5,F(s41) * F(v12) + F(v5));
#else
A(v4,F(s57) + F(v42));
A(v4,F(v28) * F(v46) + F(v4));
A(v14,F(s48) * F(v27));
A(v4,F(v43) * F(v50) + F(v4));
A(v4,F(0x3e22f983u) * F(v4));
A(v16,F(s49) * F(v27));
A(v14,F(s52) * F(v50) + F(v14));
A(v12,fract(F(v4)));
A(v4,F(s50) * F(v27));
E v13 = (s19);
A(v17,F(s0) * F(v14) + F(v17));
A(v16,F(s53) * F(v50) + F(v16));
A(v5,cos(F(v12) * 6.283185307179586));
A(v1,F(s1) * F(v16) + F(v15));
E v15 = (s23);
A(v13,F(s16) * F(v17) + F(v13));
A(v4,F(s54) * F(v50) + F(v4));
A(v14,F(v5) * F(v2));
A(v12,sin(F(v12) * 6.283185307179586));
A(v0,F(s2) * F(v4) + F(v18));
A(v13,F(s17) * F(v1) + F(v13));
A(v15,F(s20) * F(v17) + F(v15));
A(v16,F(s18) * F(v0) + F(v13));
A(v2,F(v12) * F(v2));
A(v4,F(s21) * F(v1) + F(v15));
A(v14,F(v3) * (-F(v12)) + F(v14));
A(v12,F(s27) + F(v6));
E v13 = (s31);
A(v16,F(s58) * F(v14) + F(v16));
A(v2,F(v3) * F(v5) + F(v2));
A(v4,F(s22) * F(v0) + F(v4));
A(v12,F(s24) * F(v17) + F(v12));
A(v5,F(s32) * F(v16));
A(v3,F(s3) * F(v2) + F(v4));
A(v4,F(s25) * F(v1) + F(v12));
A(v6,F(s36) * F(v16));
A(v13,F(s28) * F(v17) + F(v13));
A(v14,F(s33) * F(v3) + F(v5));
A(v4,F(s26) * F(v0) + F(v4));
A(v13,F(s29) * F(v1) + F(v13));
A(v1,F(s44) * F(v16));
A(v6,F(s37) * F(v3) + F(v6));
A(v27,F(s38) * F(v4) + F(v6));
A(v14,F(s34) * F(v4) + F(v14));
A(v13,F(s30) * F(v0) + F(v13));
A(v0,F(s40) * F(v16));
A(v1,F(s45) * F(v3) + F(v1));
A(v15,F(s35) * F(v13) + F(v14));
A(v28,F(s46) * F(v4) + F(v1));
A(v27,F(s39) * F(v13) + F(v27));
A(v0,F(s41) * F(v3) + F(v0));
#endif
A(v29,0.5 * F(v15));
#ifdef MN_DISTANCE
A(v28,F(s47) * F(v3) + F(v4));
#else
#endif
A(v30,-0.5 * F(v27));
#ifdef MN_DISTANCE
A(v5,F(s42) * F(v2) + F(v5));
A(v32,F(s43) * F(v3) + F(v5));
#else
A(v28,F(s47) * F(v13) + F(v28));
A(v0,F(s42) * F(v4) + F(v0));
A(v32,F(s43) * F(v13) + F(v0));
#endif
A(v29,0.5 * F(v28) + F(v29));
A(v30,0.5 * F(v28) + F(v30));
if (!scc) { pc = 14u; break; }
case 13u:
A(v3,fract(F(v38)));
A(v0,fract(F(v39)));
A(v1,fract(F(v37)));
A(v5,fract(F(v36)));
#ifdef MN_DISTANCE
E v17 = uint(clamp(F(v36), 0.0, 4294967040.0));
E v24 = uint(clamp(F(v37), 0.0, 4294967040.0));
#else
E v13 = uint(clamp(F(v36), 0.0, 4294967040.0));
E v16 = uint(clamp(F(v37), 0.0, 4294967040.0));
#endif
E v4 = uint(clamp(F(v38), 0.0, 4294967040.0));
E v2 = uint(clamp(F(v39), 0.0, 4294967040.0));
#ifdef MN_DISTANCE
A(v26,F(v8) + F(v5));
A(v36,F(v3) + F(v10));
A(v16,F(v1) + F(v9));
A(v9,F(v0) + F(v11));
#else
A(v18,F(v8) + F(v5));
A(v34,F(v3) + F(v10));
A(v12,F(v1) + F(v9));
A(v11,F(v0) + F(v11));
#endif
s16 = U(96,0x0);
s17 = U(96,0x4);
s18 = U(96,0x8);
s19 = U(96,0xc);
s20 = U(96,0x10);
s21 = U(96,0x14);
s22 = U(96,0x18);
s23 = U(96,0x1c);
s24 = U(96,0x20);
s25 = U(96,0x24);
s26 = U(96,0x28);
s27 = U(96,0x2c);
s28 = U(96,0x30);
s29 = U(96,0x34);
s30 = U(96,0x38);
s31 = U(96,0x3c);
s32 = U(96,0x70);
s33 = U(96,0x74);
E v3 = uint(int(clamp(F(s18), -2147483648.0, 2147483520.0)));
A(v0,float(v3));
A(v1,1.0 / F(v0));
A(v1,F(0x4f800000u) * F(v1));
#ifdef MN_DISTANCE
E v31 = uint(int(clamp(F(s20), -2147483648.0, 2147483520.0)));
#else
E v25 = uint(int(clamp(F(s20), -2147483648.0, 2147483520.0)));
#endif
E v6 = uint(int(clamp(F(s19), -2147483648.0, 2147483520.0)));
A(v0,float(v6));
#ifdef MN_DISTANCE
E v25 = uint(int(clamp(F(s22), -2147483648.0, 2147483520.0)));
#else
E v17 = uint(int(clamp(F(s22), -2147483648.0, 2147483520.0)));
#endif
A(v0,1.0 / F(v0));
E v5 = uint(clamp(F(v1), 0.0, 4294967040.0));
#ifdef MN_DISTANCE
A(v1,float(v31));
#else
A(v1,float(v25));
#endif
A(v1,1.0 / F(v1));
A(v1,F(0x4f800000u) * F(v1));
A(v0,F(0x4f800000u) * F(v0));
#ifdef MN_DISTANCE
E v34 = uint(clamp(F(v1), 0.0, 4294967040.0));
A(v1,float(v25));
A(v33,1.0 / F(v1));
s16 = ((exec_lo & 1u) != 0u && (int(0u) != int(v25))) ? 1u : 0u; s17 = 0u;
E v11 = uint(clamp(F(v0), 0.0, 4294967040.0));
#else
s18 = ((exec_lo & 1u) != 0u && (int(0u) != int(v3))) ? 1u : 0u; s19 = 0u;
E v26 = uint(clamp(F(v1), 0.0, 4294967040.0));
A(v1,float(v17));
A(v9,1.0 / F(v1));
s2 = ((exec_lo & 1u) != 0u && (int(0u) != int(v17))) ? 1u : 0u; s3 = 0u;
E v8 = uint(clamp(F(v0), 0.0, 4294967040.0));
#endif
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v3, v5, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v10 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
#ifdef MN_DISTANCE
s2 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s3 = 0u;
E v0 = (s2 & 1u) != 0u ? v0 : v10;
#else
s0 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s1 = 0u;
E v0 = (s0 & 1u) != 0u ? v0 : v10;
#endif
{ uint h_, l_; umulExtended(v0, v5, h_, l_); E v1 = h_; }
{ uint a_ = v5; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v5; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
#ifdef MN_DISTANCE
E v0 = (s2 & 1u) != 0u ? v0 : v1;
#else
E v0 = (s0 & 1u) != 0u ? v0 : v1;
#endif
{ uint h_, l_; umulExtended(v0, v7, h_, l_); E v0 = h_; }
E v1 = v0 * v3;
#ifdef MN_DISTANCE
s18 = ((exec_lo & 1u) != 0u && (v7 >= v1)) ? 1u : 0u; s19 = 0u;
#else
E v5 = uint(int(clamp(F(s21), -2147483648.0, 2147483520.0)));
s20 = ((exec_lo & 1u) != 0u && (v7 >= v1)) ? 1u : 0u; s21 = 0u;
#endif
{ uint a_ = v7; uint b_ = v1; E v1 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v1 >= v3)) ? 1u : 0u; vcc_hi = 0u;
E v1 = uint(int(clamp(F(s32), -2147483648.0, 2147483520.0)));
#ifdef MN_DISTANCE
E v5 = uint(int(clamp(F(s21), -2147483648.0, 2147483520.0)));
s20 = ((exec_lo & 1u) != 0u && (int(0u) != int(v3))) ? 1u : 0u; s21 = 0u;
#else
#endif
A(v10,float(v5));
#ifdef MN_DISTANCE
s2 = ((exec_lo & 1u) != 0u && (int(0u) != int(v6))) ? 1u : 0u; s3 = 0u;
#else
s0 = ((exec_lo & 1u) != 0u && (int(0u) != int(v6))) ? 1u : 0u; s1 = 0u;
#endif
A(v10,1.0 / F(v10));
#ifdef MN_DISTANCE
E v18 = uint(int(clamp(F(s33), -2147483648.0, 2147483520.0)));
#else
E v14 = uint(int(clamp(F(s33), -2147483648.0, 2147483520.0)));
#endif
A(v10,F(0x4f800000u) * F(v10));
E v10 = uint(clamp(F(v10), 0.0, 4294967040.0));
#ifdef MN_DISTANCE
{ uint lo_ = s18 & vcc_lo; uint hi_ = s19 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
scc = (vcc_lo | vcc_hi) != 0u;
{ uint a_ = 0u; uint ci_ = (vcc_lo & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
{ uint a_ = 0xffffffffu; uint ci_ = (s18 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
E v0 = (s20 & 1u) != 0u ? v0 : 0xffffffffu;
E v0 = v0 * v1;
{ uint a_ = v17; uint r_ = a_ + v0; E v35 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v31, v34, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v17 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
s18 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s19 = 0u;
E v0 = (s18 & 1u) != 0u ? v0 : v17;
{ uint h_, l_; umulExtended(v0, v34, h_, l_); E v1 = h_; }
{ uint a_ = v34; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v34; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
E v0 = (s18 & 1u) != 0u ? v0 : v1;
{ uint h_, l_; umulExtended(v0, v35, h_, l_); E v0 = h_; }
E v1 = v0 * v31;
{ uint a_ = v35; uint b_ = v1; E v17 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v17 >= v31)) ? 1u : 0u; vcc_hi = 0u;
s20 = ((exec_lo & 1u) != 0u && (v35 >= v1)) ? 1u : 0u; s21 = 0u;
A(v1,F(0x4f800000u) * F(v33));
E v33 = uint(clamp(F(v1), 0.0, 4294967040.0));
E v3 = uint(int(clamp(F(s23), -2147483648.0, 2147483520.0)));
s18 = ((exec_lo & 1u) != 0u && (int(0u) != int(v5))) ? 1u : 0u; s19 = 0u;
A(v17,float(v3));
A(v17,1.0 / F(v17));
A(v17,F(0x4f800000u) * F(v17));
E v17 = uint(clamp(F(v17), 0.0, 4294967040.0));
#else
#endif
{ uint lo_ = s20 & vcc_lo; uint hi_ = s21 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
scc = (vcc_lo | vcc_hi) != 0u;
{ uint a_ = 0u; uint ci_ = (vcc_lo & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
{ uint a_ = 0xffffffffu; uint ci_ = (s20 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
#ifdef MN_DISTANCE
vcc_lo = ((exec_lo & 1u) != 0u && (int(0u) != int(v31))) ? 1u : 0u; vcc_hi = 0u;
E v0 = (vcc_lo & 1u) != 0u ? v0 : 0xffffffffu;
E v0 = v0 * v31;
{ uint a_ = v35; uint b_ = v0; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v24; uint r_ = a_ + v0; E v31 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v25, v33, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v24 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
s20 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s21 = 0u;
E v0 = (s20 & 1u) != 0u ? v0 : v24;
{ uint h_, l_; umulExtended(v0, v33, h_, l_); E v1 = h_; }
{ uint a_ = v33; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v33; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
E v0 = (s20 & 1u) != 0u ? v0 : v1;
#else
E v0 = (s18 & 1u) != 0u ? v0 : 0xffffffffu;
E v0 = v0 * v1;
{ uint a_ = v13; uint r_ = a_ + v0; E v31 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v25, v26, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v13 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
s16 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s17 = 0u;
E v0 = (s16 & 1u) != 0u ? v0 : v13;
{ uint h_, l_; umulExtended(v0, v26, h_, l_); E v1 = h_; }
{ uint a_ = v26; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v26; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
E v0 = (s16 & 1u) != 0u ? v0 : v1;
#endif
{ uint h_, l_; umulExtended(v0, v31, h_, l_); E v0 = h_; }
E v1 = v0 * v25;
#ifdef MN_DISTANCE
{ uint a_ = v31; uint b_ = v1; E v24 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v24 >= v25)) ? 1u : 0u; vcc_hi = 0u;
s22 = ((exec_lo & 1u) != 0u && (v31 >= v1)) ? 1u : 0u; s23 = 0u;
s20 = ((exec_lo & 1u) != 0u && (int(0u) != int(v3))) ? 1u : 0u; s21 = 0u;
A(v33,F(v50) * F(s29) + F(v16));
A(v47,F(v50) * F(s31) + F(v9));
A(v26,F(s28) * F(v50) + F(v26));
A(v36,F(s30) * F(v50) + F(v36));
{ uint lo_ = s22 & vcc_lo; uint hi_ = s23 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
#else
{ uint a_ = v31; uint b_ = v1; E v13 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v13 >= v25)) ? 1u : 0u; vcc_hi = 0u;
s18 = ((exec_lo & 1u) != 0u && (v31 >= v1)) ? 1u : 0u; s19 = 0u;
A(v1,F(0x4f800000u) * F(v9));
E v26 = uint(clamp(F(v1), 0.0, 4294967040.0));
E v3 = uint(int(clamp(F(s23), -2147483648.0, 2147483520.0)));
s16 = ((exec_lo & 1u) != 0u && (int(0u) != int(v5))) ? 1u : 0u; s17 = 0u;
A(v13,float(v3));
A(v9,1.0 / F(v13));
A(v9,F(0x4f800000u) * F(v9));
E v13 = uint(clamp(F(v9), 0.0, 4294967040.0));
{ uint lo_ = s18 & vcc_lo; uint hi_ = s19 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
#endif
scc = (vcc_lo | vcc_hi) != 0u;
{ uint a_ = 0u; uint ci_ = (vcc_lo & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
#ifdef MN_DISTANCE
{ uint a_ = 0xffffffffu; uint ci_ = (s22 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
E v8 = (s16 & 1u) != 0u ? v0 : 0xffffffffu;
E v0 = v8 * v25;
{ uint a_ = v31; uint b_ = v0; E v25 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v6, v11, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v31 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
s16 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s17 = 0u;
E v0 = (s16 & 1u) != 0u ? v0 : v31;
{ uint h_, l_; umulExtended(v0, v11, h_, l_); E v1 = h_; }
{ uint a_ = v11; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v11; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
E v0 = (s16 & 1u) != 0u ? v0 : v1;
{ uint h_, l_; umulExtended(v0, v7, h_, l_); E v0 = h_; }
E v1 = v0 * v6;
{ uint a_ = v7; uint b_ = v1; E v11 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v11 >= v6)) ? 1u : 0u; vcc_hi = 0u;
s16 = ((exec_lo & 1u) != 0u && (v7 >= v1)) ? 1u : 0u; s17 = 0u;
A(v1,float(v25));
A(v6,float(v8));
A(v8,F(s24) * F(v1) + F(v26));
A(v33,F(s25) * F(v6) + F(v33));
{ uint lo_ = s16 & vcc_lo; uint hi_ = s17 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
#else
{ uint a_ = 0xffffffffu; uint ci_ = (s18 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (int(0u) != int(v25))) ? 1u : 0u; vcc_hi = 0u;
E v0 = (vcc_lo & 1u) != 0u ? v0 : 0xffffffffu;
E v0 = v0 * v25;
{ uint a_ = v31; uint b_ = v0; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v16; uint r_ = a_ + v0; E v16 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v17, v26, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v24 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
s18 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s19 = 0u;
E v0 = (s18 & 1u) != 0u ? v0 : v24;
{ uint h_, l_; umulExtended(v0, v26, h_, l_); E v1 = h_; }
{ uint a_ = v26; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v26; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
E v0 = (s18 & 1u) != 0u ? v0 : v1;
{ uint h_, l_; umulExtended(v0, v16, h_, l_); E v0 = h_; }
E v1 = v0 * v17;
{ uint a_ = v16; uint b_ = v1; E v24 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v24 >= v17)) ? 1u : 0u; vcc_hi = 0u;
s20 = ((exec_lo & 1u) != 0u && (v16 >= v1)) ? 1u : 0u; s21 = 0u;
s18 = ((exec_lo & 1u) != 0u && (int(0u) != int(v3))) ? 1u : 0u; s19 = 0u;
A(v33,F(v50) * F(s29) + F(v12));
A(v47,F(v50) * F(s31) + F(v11));
A(v18,F(s28) * F(v50) + F(v18));
A(v34,F(s30) * F(v50) + F(v34));
{ uint lo_ = s20 & vcc_lo; uint hi_ = s21 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
#endif
scc = (vcc_lo | vcc_hi) != 0u;
{ uint a_ = 0u; uint ci_ = (vcc_lo & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
#ifdef MN_DISTANCE
{ uint a_ = 0xffffffffu; uint ci_ = (s16 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
E v0 = (s2 & 1u) != 0u ? v0 : 0xffffffffu;
E v0 = v0 * v18;
{ uint a_ = v4; uint r_ = a_ + v0; E v4 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v5, v10, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v6 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
#else
{ uint a_ = 0xffffffffu; uint ci_ = (s20 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
E v24 = (s2 & 1u) != 0u ? v0 : 0xffffffffu;
E v0 = v24 * v17;
{ uint a_ = v16; uint b_ = v0; E v16 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v6, v8, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v17 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
#endif
s2 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s3 = 0u;
#ifdef MN_DISTANCE
E v0 = (s2 & 1u) != 0u ? v0 : v6;
{ uint h_, l_; umulExtended(v0, v10, h_, l_); E v1 = h_; }
{ uint a_ = v10; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v10; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
#else
E v0 = (s2 & 1u) != 0u ? v0 : v17;
{ uint h_, l_; umulExtended(v0, v8, h_, l_); E v1 = h_; }
{ uint a_ = v8; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v8; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
#endif
E v0 = (s2 & 1u) != 0u ? v0 : v1;
#ifdef MN_DISTANCE
{ uint h_, l_; umulExtended(v0, v4, h_, l_); E v0 = h_; }
E v1 = v0 * v5;
{ uint a_ = v4; uint b_ = v1; E v6 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v6 >= v5)) ? 1u : 0u; vcc_hi = 0u;
s2 = ((exec_lo & 1u) != 0u && (v4 >= v1)) ? 1u : 0u; s3 = 0u;
#else
{ uint h_, l_; umulExtended(v0, v7, h_, l_); E v0 = h_; }
E v1 = v0 * v6;
{ uint a_ = v7; uint b_ = v1; E v8 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v8 >= v6)) ? 1u : 0u; vcc_hi = 0u;
s2 = ((exec_lo & 1u) != 0u && (v7 >= v1)) ? 1u : 0u; s3 = 0u;
A(v1,float(v16));
A(v6,float(v24));
A(v8,F(s24) * F(v1) + F(v18));
A(v33,F(s25) * F(v6) + F(v33));
#endif
{ uint lo_ = s2 & vcc_lo; uint hi_ = s3 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
scc = (vcc_lo | vcc_hi) != 0u;
{ uint a_ = 0u; uint ci_ = (vcc_lo & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
{ uint a_ = 0xffffffffu; uint ci_ = (s2 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
#ifdef MN_DISTANCE
E v0 = (s18 & 1u) != 0u ? v0 : 0xffffffffu;
#else
E v0 = (s0 & 1u) != 0u ? v0 : 0xffffffffu;
E v0 = v0 * v14;
{ uint a_ = v4; uint r_ = a_ + v0; E v4 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v5, v10, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
{ uint a_ = 0u; uint b_ = v0; E v6 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
s0 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s1 = 0u;
E v0 = (s0 & 1u) != 0u ? v0 : v6;
{ uint h_, l_; umulExtended(v0, v10, h_, l_); E v1 = h_; }
{ uint a_ = v10; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v10; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
E v0 = (s0 & 1u) != 0u ? v0 : v1;
{ uint h_, l_; umulExtended(v0, v4, h_, l_); E v0 = h_; }
E v1 = v0 * v5;
{ uint a_ = v4; uint b_ = v1; E v6 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v6 >= v5)) ? 1u : 0u; vcc_hi = 0u;
s0 = ((exec_lo & 1u) != 0u && (v4 >= v1)) ? 1u : 0u; s1 = 0u;
{ uint lo_ = s0 & vcc_lo; uint hi_ = s1 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
scc = (vcc_lo | vcc_hi) != 0u;
{ uint a_ = 0u; uint ci_ = (vcc_lo & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
{ uint a_ = 0xffffffffu; uint ci_ = (s0 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
E v0 = (s16 & 1u) != 0u ? v0 : 0xffffffffu;
#endif
E v0 = v0 * v5;
{ uint a_ = v4; uint b_ = v0; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v2; uint r_ = a_ + v0; E v2 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
#ifdef MN_DISTANCE
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v3, v17, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
#else
{ uint h_, l_, c0_, c1_, c2_; umulExtended(v3, v13, h_, l_); l_ = uaddCarry(l_, 0u, c0_); h_ = uaddCarry(uaddCarry(h_, 0u, c1_), c0_, c2_); E { v0 = l_; v1 = h_; } vcc_lo = c1_ | c2_; vcc_hi = 0u; }
#endif
{ uint a_ = 0u; uint b_ = v0; E v4 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
#ifdef MN_DISTANCE
s2 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s3 = 0u;
E v0 = (s2 & 1u) != 0u ? v0 : v4;
{ uint h_, l_; umulExtended(v0, v17, h_, l_); E v1 = h_; }
{ uint a_ = v17; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v17; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
E v0 = (s2 & 1u) != 0u ? v0 : v1;
#else
s0 = ((exec_lo & 1u) != 0u && (int(0u) != int(v1))) ? 1u : 0u; s1 = 0u;
E v0 = (s0 & 1u) != 0u ? v0 : v4;
{ uint h_, l_; umulExtended(v0, v13, h_, l_); E v1 = h_; }
{ uint a_ = v13; uint b_ = v1; E v0 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
{ uint a_ = v13; uint r_ = a_ + v1; E v1 = r_; vcc_lo = uint(r_ < a_); vcc_hi = 0u; }
E v0 = (s0 & 1u) != 0u ? v0 : v1;
#endif
{ uint h_, l_; umulExtended(v0, v2, h_, l_); E v0 = h_; }
E v1 = v0 * v3;
{ uint a_ = v2; uint b_ = v1; E v4 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
vcc_lo = ((exec_lo & 1u) != 0u && (v4 >= v3)) ? 1u : 0u; vcc_hi = 0u;
#ifdef MN_DISTANCE
s2 = ((exec_lo & 1u) != 0u && (v2 >= v1)) ? 1u : 0u; s3 = 0u;
{ uint lo_ = s2 & vcc_lo; uint hi_ = s3 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
#else
s0 = ((exec_lo & 1u) != 0u && (v2 >= v1)) ? 1u : 0u; s1 = 0u;
{ uint lo_ = s0 & vcc_lo; uint hi_ = s1 & vcc_hi; vcc_lo = lo_; vcc_hi = hi_; }
#endif
scc = (vcc_lo | vcc_hi) != 0u;
{ uint a_ = 0u; uint ci_ = (vcc_lo & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
#ifdef MN_DISTANCE
{ uint a_ = 0xffffffffu; uint ci_ = (s2 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
E v0 = (s20 & 1u) != 0u ? v0 : 0xffffffffu;
#else
{ uint a_ = 0xffffffffu; uint ci_ = (s0 & 1u); uint r_ = a_ + v0 + ci_; E v0 = r_; vcc_lo = uint(r_ < a_ || (ci_ != 0u && r_ == a_)); vcc_hi = 0u; }
E v0 = (s18 & 1u) != 0u ? v0 : 0xffffffffu;
#endif
E v1 = v0 * v3;
{ uint a_ = v2; uint b_ = v1; E v1 = a_ - b_; vcc_lo = uint(b_ > a_); vcc_hi = 0u; }
A(v1,float(v1));
A(v0,float(v0));
#ifdef MN_DISTANCE
A(v34,F(v1) * F(s26) + F(v36));
#else
A(v34,F(s26) * F(v1) + F(v34));
#endif
A(v47,F(s27) * F(v0) + F(v47));
case 14u:
E v48 = (v8);
#ifdef MN_DISTANCE
vcc_lo = s60 & 0x00000080u;
#else
vcc_lo = s56 & 0x00000080u;
#endif
scc = vcc_lo != 0u;
if (!scc) { pc = 16u; break; }
case 15u:
E v1 = (0x3f400000u);
E v5 = (0x3f400000u);
#ifdef MN_DISTANCE
s2 = U(96,0x90);
s3 = U(96,0x94);
A(v0,F(s3) * F(v19));
#else
s16 = U(96,0x90);
s17 = U(96,0x94);
A(v0,F(s17) * F(v19));
#endif
A(v8,floor(F(v0)));
A(v0,F(0x3fc00000u) + F(v8));
#ifdef MN_DISTANCE
A(v2,1.0 / F(s2));
#else
A(v2,1.0 / F(s16));
#endif
A(v3,0.5 + F(v8));
A(v0,F(v2) * F(v0));
A(v4,F(v2) * F(v3));
{
vec2 uv_ = vec2(F(v0), F(v1));
uv_.xy *= uintBitsToFloat(cb.c[238].xy);
{ vec4 t_ = vec4(textureLod(animationImage[8], uv_, 0.0));
E v0 = U(t_[0]);
E v1 = U(t_[1]);
E v2 = U(t_[2]);
E v3 = U(t_[3]);
}
}
{
vec2 uv_ = vec2(F(v4), F(v5));
uv_.xy *= uintBitsToFloat(cb.c[239].xy);
{ vec4 t_ = vec4(textureLod(animationImage[9], uv_, 0.0));
E v4 = U(t_[0]);
E v5 = U(t_[1]);
E v6 = U(t_[2]);
E v7 = U(t_[3]);
}
}
#ifdef MN_DISTANCE
A(v8,F(s3) * F(v19) + (-F(v8)));
#else
A(v8,F(s17) * F(v19) + (-F(v8)));
#endif
A(v0,F(v0) - F(v4));
A(v4,F(v4) + F(v20));
A(v1,F(v1) - F(v5));
A(v5,F(v5) + F(v21));
A(v2,F(v2) - F(v6));
A(v6,F(v6) + F(v22));
A(v3,F(v3) - F(v7));
A(v7,F(v7) + F(v23));
A(v20,F(v8) * F(v0) + F(v4));
A(v21,F(v8) * F(v1) + F(v5));
A(v22,F(v8) * F(v2) + F(v6));
A(v23,F(v8) * F(v3) + F(v7));
pc = 16u; break;
case 16u:
#ifdef MN_DISTANCE
s4 = U(96,0x120);
s5 = U(96,0x124);
s6 = U(96,0x128);
s7 = U(96,0x12c);
vcc_lo = ((exec_lo & 1u) != 0u && (F(s7) > F(0u))) ? 1u : 0u; vcc_hi = 0u;
#else
s0 = U(96,0x120);
s1 = U(96,0x124);
s2 = U(96,0x128);
s3 = U(96,0x12c);
vcc_lo = ((exec_lo & 1u) != 0u && (F(s3) > F(0u))) ? 1u : 0u; vcc_hi = 0u;
#endif
if ((vcc_lo & 1u) == 0u) { pc = 18u; break; }
case 17u:
#ifdef MN_DISTANCE
E v20 = (s4);
E v21 = (s5);
E v22 = (s6);
#else
E v20 = (s0);
E v21 = (s1);
E v22 = (s2);
#endif
case 18u:
#ifdef MN_DISTANCE
A(v1,1.0 / F(s0));
vcc_lo = s60 & 0x00040000u;
scc = vcc_lo != 0u;
#else
#endif
E v0 = (0u);
#ifdef MN_DISTANCE
s8 = U(96,0x110);
s9 = U(96,0x114);
s10 = U(96,0x118);
s11 = U(96,0x11c);
s0 = U(96,0xd0);
s1 = U(96,0xd4);
s2 = U(96,0xd8);
s3 = U(96,0xdc);
s4 = U(96,0xe0);
s5 = U(96,0xe4);
s6 = U(96,0xe8);
s7 = U(96,0xec);
s16 = U(4,0x590);
s17 = U(4,0x594);
s18 = U(4,0x598);
s19 = U(4,0x59c);
A(v2,F(v49) - F(s8));
A(v2,F(v2) * F(v2));
A(v3,F(v51) - F(s9));
A(v2,F(v3) * F(v3) + F(v2));
A(v3,F(v52) - F(s10));
A(v2,F(v3) * F(v3) + F(v2));
A(v2,sqrt(F(v2)));
A(v4,F(v2) * F(v1));
A(v3,F(s7) * F(v23));
A(v2,F(s19) * F(v3));
A(v4,clamp((-F(s3)) * F(v1) + F(v4),0.0,1.0));
A(v19,F(v2) * F(v4));
A(v1,F(s16) * F(v20));
A(v2,F(s17) * F(v21));
A(v3,F(s18) * F(v22));
#else
vcc_lo = s56 & 0x00040000u;
scc = vcc_lo != 0u;
s4 = U(96,0xec);
s0 = U(4,0x590);
s1 = U(4,0x594);
s2 = U(4,0x598);
s3 = U(4,0x59c);
A(v1,F(s4) * F(v23));
A(v19,F(s3) * F(v1));
A(v1,F(s0) * F(v20));
A(v2,F(s1) * F(v21));
A(v3,F(s2) * F(v22));
#endif
if (!scc) { pc = 20u; break; }
case 19u:
s0 = U(0,0x28);
s1 = U(0,0x2c);
E v0 = (s1);
A(v0,clamp(F(s0) * F(v28) + F(v0),0.0,1.0));
case 20u:
#ifdef MN_DISTANCE
A(v50,F(s11) * F(v28) + F(v32));
#else
s0 = U(96,0x11c);
A(v50,F(s0) * F(v28) + F(v32));
#endif
case 21u:
{ uint lo_ = s14; uint hi_ = s15; exec_lo = lo_; exec_hi = hi_; }
gl_Position = vec4(F(v15), F(v27), F(v50), F(v28));
if (cb.c[213].z != 0u) gl_Position.z = (gl_Position.z + gl_Position.w) * 0.5;
E v4 = (0u);
p3 = vec4(F(v0), F(v4), F(v4), F(v4));
p2 = vec4(F(v29), F(v30), F(v32), F(v28));
p1 = vec4(F(v48), F(v33), F(v34), F(v47));
p0 = vec4(F(v1), F(v2), F(v3), F(v19));
return;
return;
default: return;
}
}
}
#undef A
#undef E
)";

// The existing fetch/format/palette helpers have no arithmetic qualifiers.
// Reuse only their declarations and helpers, leaving all old GLSL bytes alone.
std::string mnVertexSource(int variant) {
    const std::string fetch = kVs;
    return std::string(kRbfHeader) + kVariants[variant].defines +
           fetch.substr(0,fetch.find("// Each image_sample_lz")) + kMnVs;
}

// Per-pass role, below renderer.cpp's kCompareRoles (48).
constexpr int kRbfRole = 2;
static_assert(kRbfRole < 48);

bool named(const std::string& name, const char* wanted) {
    if (name == wanted) return true;
    const std::string prefix = std::string(wanted) + " +";
    if (name.rfind(prefix, 0) != 0 || name.size() == prefix.size()) return false;
    for (size_t i = prefix.size(); i < name.size(); ++i)
        if (name[i] < '0' || name[i] > '9') return false;
    return true;
}

uint32_t formatComponents(uint32_t dfmt) {
    switch (dfmt) {
    case 1: case 2: case 4: return 1;
    case 3: case 5: case 11: return 2;
    case 13: return 3;
    case 10: case 12: case 14: return 4;
    default: return 0;
    }
}
uint32_t formatBytes(uint32_t dfmt) {
    switch (dfmt) {
    case 1: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 10: return 4;
    case 11: case 12: return 8;
    case 13: return 12;
    case 14: return 16;
    default: return 0;
    }
}

bool decodable(const VertexBuffer& v) {
    if (!v.data.buffer || !v.stride || v.stride % 4 ||
        (uint64_t(v.data.byteOffset) + v.offset) % 4)
        return false;
    if (!formatComponents(v.dfmt)) return false;
    const bool wide = v.dfmt == 4 || v.dfmt == 11 || v.dfmt == 13 || v.dfmt == 14;
    if (wide) return v.nfmt == 7;
    const bool half = v.dfmt == 2 || v.dfmt == 5 || v.dfmt == 12;
    return v.nfmt == 0 || v.nfmt == 1 || (half && v.nfmt == 7);
}

// The decoder reads complete dwords, including packed formats. Require those
// reads to remain inside the actual descriptor range for every declared record.
bool bufferExtent(const VertexBuffer& v, uint32_t bytes) {
    if (!v.data.range || v.data.range == VK_WHOLE_SIZE) return false;
    const uint64_t first = uint64_t(v.data.byteOffset) + v.offset;
    const uint64_t extent = v.records
        ? first + uint64_t(v.records - 1) * v.stride + ((bytes + 3u) & ~3u)
        : first;
    return first <= UINT32_MAX && extent <= v.data.range &&
           extent <= uint64_t(UINT32_MAX) * 4;
}

class Particle final : public Pass {
public:
    const char* name() const override { return "particle"; }

    int claims(const std::string& psName) const override {
        if (named(psName, "ps_ptc_rbf_x_x_x_x_x.pso")) return kRbfRole;
        return named(psName, "ps_ptc_xxx_x_x_x_x_x.pso") ? 1 : 0;
    }

    bool draw(int role, const Draw& d, Gpu& gpu) override {
        const bool rbf = role == kRbfRole;
        if (role != 1 && !rbf) return false;
        if (rbf) {
            if (!d.compareCopy) return decline("RBF requires compare copies");
            const char* enabled = std::getenv("LPN_PARTICLE_RBF");
            if (enabled && std::strcmp(enabled, "0") == 0)
                return decline("RBF disabled by LPN_PARTICLE_RBF");
            for (uint32_t i = 0; i < 4; ++i)
                if ((d.psInputCntl[i] & 0x43fu) != i)
                    return decline("an unsupported RBF interpolator mapping");
        }
        int variant = -1;
        if (d.vsName)
            for (int i = rbf ? 5 : 0; i < (rbf ? 7 : 5); ++i)
                if (named(*d.vsName, kVariants[i].vs)) variant = i;
        if (variant < 0 && rbf) {
            static thread_local std::string why;
            why = "an RBF draw with another vertex shader: " + (d.vsName ? *d.vsName : std::string("?"));
            return decline(why.c_str());
        }
        if (variant < 0) return decline("another vertex shader");
        const Variant& var = kVariants[variant];

        if (d.upscaler) return decline("an upscaler is on");
        if (d.pixelPositions) return decline("positions in pixels");
        if (d.depthBias) return decline("a polygon offset");
        // Rectangle lists (17: three corners each) as the translated pipeline draws them: its
        // geometry shader completes each rectangle (renderer.cpp's expandShader).
        // As the translated pipeline maps them: 1 points, 2 lines, 3 line strip, 4 triangles, 5 fan,
        // 6 strip, 17 rectangles (3 corners) and 19 quads (4 corners) through a geometry shader.
        switch (d.primitive) {
        case 1: case 2: case 3: case 4: case 5: case 6: case 17: case 19: break;
        default: {
            char why[48];
            std::snprintf(why, sizeof why, "primitive type %u", d.primitive);
            return decline(why);
        }
        }
        if (!d.count || ((d.primitive == 4 || d.primitive == 17) && d.count % 3) || (d.primitive == 19 && d.count % 4))
            return decline("an incomplete primitive list");
        if (d.colorCount < 1 || d.colorCount > 2)
            return decline("not one or two colour targets");
        for (uint32_t i = 0; i < d.colorCount; ++i)
            if (!d.color[i].view || d.color[i].format == VK_FORMAT_UNDEFINED)
                return decline("a missing colour attachment");
        if (d.depthStencil.depthBoundsTestEnable)
            return decline("depth bounds enabled");
        if (!d.depth.view &&
            (d.depthStencil.depthTestEnable || d.depthStencil.depthWriteEnable ||
             d.stencil || d.hasStencil))
            return decline("depth or stencil state without an attachment");
        if (d.depth.view && d.depth.format == VK_FORMAT_UNDEFINED)
            return decline("an undefined depth format");
        if (d.scissor[2] < 0 || d.scissor[3] < 0)
            return decline("a negative scissor extent");

        if (d.indexed) {
            uint32_t bytes = d.indexType == VK_INDEX_TYPE_UINT16 ? 2 :
                             d.indexType == VK_INDEX_TYPE_UINT32 ? 4 : 0;
            if (!bytes || !d.index.buffer ||
                (d.index.offset + d.index.byteOffset) % bytes)
                return decline("an unsupported index buffer");
            const uint64_t end = uint64_t(d.index.byteOffset) +
                                 (uint64_t(d.firstIndex) + d.count) * bytes;
            if (!d.index.range || d.index.range == VK_WHOLE_SIZE || end > d.index.range)
                return decline("an index range outside its buffer");
        }

        uint32_t c[kRbfConstants][4] = {};
        uint64_t loaded[(kRbfConstants * 4 + 63) / 64] = {};
        const auto readLoads = [&](std::span<const Load> loads) {
            for (const Load& l : loads) {
                const uint32_t* data = l.vs ? d.vsData : d.psData;
                const size_t size = l.vs ? d.vsSize : d.psSize;
                const auto& offset = l.vs ? d.vsOffset : d.psOffset;
                const auto& load = l.vs ? d.vsLoad : d.load;
                const int64_t at = offset ? offset(l.pc) : -1;
                std::array<uint32_t, 16> temporary{};
                const uint32_t* source = nullptr;
                if (data && at >= 0 && uint64_t(at) <= size &&
                    l.n <= size - size_t(at))
                    source = data + size_t(at);
                else if (load && load(l.pc, temporary.data(), l.n))
                    source = temporary.data();
                if (!source) return false;
                for (uint32_t j = 0; j < l.n; ++j) {
                    const uint32_t to = l.index * 4 + l.at + j;
                    const uint32_t value = source[j];
                    // Captures of untaken branches contain zeros. A later
                    // inactive copy must not erase a live overlapping load.
                    if (value || !(loaded[to / 64] >> (to % 64) & 1))
                        c[to / 4][to % 4] = value;
                    loaded[to / 64] |= uint64_t(1) << (to % 64);
                }
            }
            return true;
        };
        if (!readLoads(var.loads) ||
            !readLoads(rbf ? std::span<const Load>(kPsRbf) : std::span<const Load>(kPs)))
            return decline("a scalar load window is missing");

        const uint32_t flags = c[var.flags][0];

        const VertexBuffer* slots[kFetches] = {};
        const VertexBuffer* palettes[kPalettes] = {};
        for (const VertexBuffer& v : d.vertex) {
            if (v.slot >= 0 && uint32_t(v.slot) < kFetches && v.components) {
                if (slots[v.slot]) return decline("duplicate fetch input");
                slots[v.slot] = &v;
            }
            if (v.slot < 0)
                for (uint32_t i = 0; i < kPalettes; ++i)
                    if (v.pc == var.palettePc[i]) {
                        if (palettes[i]) return decline("duplicate palette instruction input");
                        palettes[i] = &v;
                    }
        }
        // v4.xyz, v8.xy, v12.xyzw, v16.xyz, v20.xyzw,
        // v24.xyzw, v28.w, v32.w, v36.xyzw, v40.xyzw, v44.xyz.
        // Slot 8 is required to keep the supplied fetch layout unambiguous.
        uint32_t used[kFetches] = {3,2,4,3,4,4,4,4,4,4,3};
        // The MN fetch layout has a 28-byte corner record: xyz + xyzw.
        // Its normal-map UVs live in v10/v11, not copies of v8/v9.
        if (rbf) used[1] = 4;
        for (uint32_t i = 0; i < kFetches; ++i) {
            const VertexBuffer* v = slots[i];
            if (!v || !decodable(*v) || v->components < used[i] ||
                formatComponents(v->dfmt) < used[i])
                return decline("an unsupported fetch input");
            for (uint32_t j = 0; j < used[i]; ++j)
                if (((v->dstSel >> (3 * j)) & 7) != 4 + j)
                    return decline("a fetch component selection it does not decode");
            if (!bufferExtent(*v, formatBytes(v->dfmt)))
                return decline("a fetch address layout outside its range");
            c[cFetch + i][0] = uint32_t((uint64_t(v->data.byteOffset) + v->offset) / 4);
            c[cFetch + i][1] = v->stride / 4;
            c[cFetch + i][2] = v->dfmt | v->nfmt << 4 | (v->indexVgpr ? 0x100u : 0u);
            c[cFetch + i][3] = v->records;
        }

        const bool paletteEnabled = (flags & 16u) != 0;
        for (uint32_t i = 0; i < kPalettes; ++i) {
            if (!paletteEnabled) {
                palettes[i] = slots[0]; // valid unused descriptor
                continue;
            }
            const VertexBuffer* v = palettes[i];
            if (!v || !v->data.buffer || v->stride != 16 || v->offset ||
                v->data.byteOffset % 4 || v->dfmt != 14 || v->nfmt != 7 ||
                v->dstSel != 0xfac || !bufferExtent(*v, 16))
                return decline("a palette layout it does not read exactly");
            c[cPalette + i][0] = v->data.byteOffset / 4;
            c[cPalette + i][1] = 4;
            c[cPalette + i][2] = v->records;
        }

        const Texture* texture = nullptr;
        for (const Texture& t : d.textures)
            if (t.pc == 0x24) {
                if (texture) return decline("duplicate pixel sample PC");
                texture = &t;
            }
        if (!texture || !texture->view || !texture->sampler)
            return decline("no pixel texture and sampler at PC 0x24");
        VkDescriptorImageInfo image{
            texture->sampler, texture->view, VK_IMAGE_LAYOUT_GENERAL};
        std::memcpy(c[cTexScale], texture->scale, sizeof texture->scale);

        std::array<VkDescriptorImageInfo, 2> rbfImages{};
        if (rbf) {
            constexpr uint32_t pc[2] = {0x6c,0x110};
            for (uint32_t i = 0; i < 2; ++i) {
                const Texture* sample = nullptr;
                for (const Texture& t : d.textures)
                    if (t.pc == pc[i]) {
                        if (sample) return decline("duplicate RBF sample PC");
                        sample = &t;
                    }
                if (!sample || !sample->view || !sample->sampler)
                    return decline("an RBF texture or sampler is missing");
                rbfImages[i] = {sample->sampler, sample->view, VK_IMAGE_LAYOUT_GENERAL};
                std::memcpy(c[cRbfTexScale + i], sample->scale, sizeof sample->scale);
            }
        }

        std::array<VkDescriptorImageInfo, kVsTextures> vsImages{};
        constexpr uint32_t sampleFlags[kVsTextures] = {
            0x20,0x20,0x20,0x20,0x40,0x40,0x200,0x200,0x80,0x80};
        for (uint32_t i = 0; i < kVsTextures; ++i) {
            vsImages[i] = image; // valid unused descriptor
            if (!(flags & sampleFlags[i])) continue;
            const Texture* sample = nullptr;
            for (const Texture& t : d.vsTextures)
                if (t.pc == var.texturePc[i]) {
                    if (sample) return decline("duplicate vertex sample PC");
                    sample = &t;
                }
            if (!sample || !sample->view || !sample->sampler)
                return decline("a vertex texture or sampler is missing at its sample PC");
            vsImages[i] = {
                sample->sampler, sample->view, VK_IMAGE_LAYOUT_GENERAL};
            std::memcpy(c[cVsTexScale + i], sample->scale, sizeof sample->scale);
        }

        for (uint32_t i = 0; i < d.colorCount; ++i) {
            int32_t sw[4];
            swizzle(d.color[i], sw);
            for (int j = 0; j < 4; ++j)
                if (sw[j] < 0 || sw[j] > 3)
                    return decline("an unsupported colour export swizzle");
            c[cOut][i] = uint32_t(sw[0] | sw[1] << 2 | sw[2] << 4 | sw[3] << 6);
        }
        c[cOut][2] = d.clipZHalf ? 1 : 0;

        const VkPipeline pipe = pipeline(gpu, variant, d);
        if (!pipe) return decline("no pipeline");
        Buffer constants;
        if (!gpu.upload(c, (rbf ? kRbfConstants : kConstants) * sizeof c[0], constants))
            return decline("no room for constants");

        std::array<VkDescriptorBufferInfo, kFetches + kPalettes + 1> buffers{};
        for (uint32_t i = 0; i < kFetches; ++i)
            buffers[i] = {slots[i]->data.buffer, slots[i]->data.offset, slots[i]->data.range};
        for (uint32_t i = 0; i < kPalettes; ++i)
            buffers[kFetches + i] = {
                palettes[i]->data.buffer, palettes[i]->data.offset, palettes[i]->data.range};
        buffers.back() = {constants.buffer, constants.offset, constants.range};

        const VkViewport viewport = d.vkViewport;
        const VkRect2D scissor{{d.scissor[0], d.scissor[1]},
                              {uint32_t(d.scissor[2]), uint32_t(d.scissor[3])}};
        std::array<uint32_t, 6> stencil{};
        for (int i = 0; i < 2; ++i) {
            stencil[i * 3] = d.stencilRef[i];
            stencil[i * 3 + 1] = d.stencilCompare[i];
            stencil[i * 3 + 2] = d.stencilWrite[i];
        }
        char description[256];
        std::snprintf(description, sizeof description,
                      "vs %s; flags 0x%x; primitive %u; %s %u; targets %u; "
                      "swizzles 0x%x 0x%x; clipZHalf %u; palette %u",
                      var.vs, flags, d.primitive, d.indexed ? "indices" : "vertices",
                      d.count, d.colorCount, c[cOut][0], c[cOut][1], c[cOut][2],
                      unsigned(paletteEnabled));
        info_ = description;
        if (!logged_[variant].exchange(true))
            std::fprintf(stderr, "[native] particle: drawing %s natively\n", var.vs);

        gpu.beginRendering(d.color, d.colorCount, d.depth, d.hasStencil);
        gpu.record([pipe, layout = layout_, buffers, image, vsImages, rbfImages, rbf,
                    viewport, scissor, stencil,
                    bc = std::to_array(d.blendConstants), indexed = d.indexed,
                    index = d.index, indexType = d.indexType, firstIndex = d.firstIndex,
                    count = d.count, instances = d.instances, pushSet = gpu.pushDescriptorSet()](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdSetBlendConstants(cmd, bc.data());
            for (int i = 0; i < 2; ++i) {
                const VkStencilFaceFlags face =
                    i ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
                vkCmdSetStencilReference(cmd, face, stencil[i * 3]);
                vkCmdSetStencilCompareMask(cmd, face, stencil[i * 3 + 1]);
                vkCmdSetStencilWriteMask(cmd, face, stencil[i * 3 + 2]);
            }
            VkWriteDescriptorSet writes[6]{};
            for (uint32_t i = 0; i < (rbf ? 6u : 5u); ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            }
            writes[0].descriptorCount = kFetches;
            writes[0].pBufferInfo = buffers.data();
            writes[1].descriptorCount = kPalettes;
            writes[1].pBufferInfo = buffers.data() + kFetches;
            writes[2].pBufferInfo = &buffers.back();
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[3].pImageInfo = &image;
            writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[4].descriptorCount = kVsTextures;
            writes[4].pImageInfo = vsImages.data();
            if (rbf) {
                writes[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[5].descriptorCount = 2;
                writes[5].pImageInfo = rbfImages.data();
            }
            pushSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, rbf ? 6 : 5, writes);
            if (indexed) {
                vkCmdBindIndexBuffer(cmd, index.buffer, index.offset + index.byteOffset, indexType);
                vkCmdDrawIndexed(cmd, count, instances, firstIndex, 0, 0);
            } else {
                vkCmdDraw(cmd, count, instances, 0, 0);
            }
        });
        return true;
    }

    std::string lastDrawInfo() const override { return info_; }

private:
    bool decline(const char* why) {
        std::lock_guard lock(m_);
        if (declined_.insert(why).second && declined_.size() <= 32)
            std::fprintf(stderr,
                         "[native] particle: a draw left to the translated renderer (%s)\n", why);
        return false;
    }

    VkPipeline pipeline(Gpu& gpu, int variant, const Draw& d) {
        const auto& z = d.depthStencil;
        const bool stencil = d.stencil && d.hasStencil && z.stencilTestEnable;
        // Keep complete enumerants in the key, rather than packing blend
        // factors into fields that could overlap as Vulkan adds enumerants.
        std::vector<uint32_t> key{
            uint32_t(variant), d.colorCount, d.writeMask,
            uint32_t(d.depth.view ? d.depth.format : VK_FORMAT_UNDEFINED),
            uint32_t(d.hasStencil), z.depthTestEnable, z.depthWriteEnable,
            uint32_t(z.depthCompareOp), uint32_t(d.cull), uint32_t(d.frontFace),
            uint32_t(stencil)};
        for (uint32_t i = 0; i < d.colorCount; ++i) {
            const auto& b = d.blendState[i];
            key.insert(key.end(), {
                uint32_t(d.color[i].format), b.blendEnable,
                uint32_t(b.srcColorBlendFactor), uint32_t(b.dstColorBlendFactor),
                uint32_t(b.colorBlendOp), uint32_t(b.srcAlphaBlendFactor),
                uint32_t(b.dstAlphaBlendFactor), uint32_t(b.alphaBlendOp)});
        }
        if (stencil)
            for (int i = 0; i < 2; ++i) {
                const auto& s = i ? z.back : z.front;
                key.insert(key.end(), {
                    uint32_t(s.failOp), uint32_t(s.passOp),
                    uint32_t(s.depthFailOp), uint32_t(s.compareOp)});
            }

        key.push_back(d.primitive);
        std::lock_guard lock(m_);
        if (auto it = pipes_.find(key); it != pipes_.end()) return it->second;
        VkPipeline& out = pipes_[key];
        const VkDevice device = gpu.device();
        if (!setLayout_) {
            const VkDescriptorSetLayoutBinding bindings[] = {
                {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kFetches, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kPalettes, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                 VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kVsTextures,
                 VK_SHADER_STAGE_VERTEX_BIT, nullptr},
                {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2,
                 VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo dl{
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
            dl.bindingCount = 6;
            dl.pBindings = bindings;
            if (vkCreateDescriptorSetLayout(device, &dl, nullptr, &setLayout_) != VK_SUCCESS)
                return out = VK_NULL_HANDLE;
        }
        if (!layout_) {
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pl.setLayoutCount = 1;
            pl.pSetLayouts = &setLayout_;
            if (vkCreatePipelineLayout(device, &pl, nullptr, &layout_) != VK_SUCCESS)
                return out = VK_NULL_HANDLE;
        }

        const std::string header = kHeader;
        const bool rbf = variant >= 5;
        const VkShaderModule vs = gpu.shader(
            rbf ? mnVertexSource(variant) : header + kVariants[variant].defines + kVs,
            Gpu::Stage::Vertex);
        const std::string fragmentHeader =
            "#version 450\n#extension GL_EXT_demote_to_helper_invocation : require\n" +
            header.substr(header.find('\n') + 1);
        const VkShaderModule fs = gpu.shader(
            rbf ? std::string(kRbfHeader) + kRbfFs : fragmentHeader + kFs,
            Gpu::Stage::Fragment);
        if (!vs || !fs) return out = VK_NULL_HANDLE;
        const bool rects = d.primitive == 17 || d.primitive == 19;
        const VkShaderModule gs = rects ? gpu.shader(d.primitive == 19 ? kQuadGs : kRectGs, Gpu::Stage::Geometry) : VK_NULL_HANDLE;
        if (rects && !gs) return out = VK_NULL_HANDLE;

        VkPipelineShaderStageCreateInfo stages[3]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                     VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                     VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        switch (d.primitive) {
        case 1: ia.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
        case 2: ia.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
        case 3: ia.topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
        case 5: ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN; break;
        case 6: ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
        case 19: ia.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY; break;
        default: ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
        }
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = d.cull;
        rs.frontFace = d.frontFace;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = z.depthTestEnable;
        ds.depthWriteEnable = z.depthWriteEnable;
        ds.depthCompareOp = z.depthCompareOp;
        if (stencil) {
            ds.stencilTestEnable = VK_TRUE;
            ds.front = z.front;
            ds.back = z.back;
        }
        std::array<VkPipelineColorBlendAttachmentState, 2> attachments{};
        std::array<VkFormat, 2> formats{};
        for (uint32_t i = 0; i < d.colorCount; ++i) {
            attachments[i] = d.blendState[i];
            attachments[i].colorWriteMask = (d.writeMask >> (4 * i)) & 0xf;
            formats[i] = d.color[i].format;
        }
        VkPipelineColorBlendStateCreateInfo blend{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = d.colorCount;
        blend.pAttachments = attachments.data();
        const VkDynamicState states[] = {
            VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
            VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK};
        VkPipelineDynamicStateCreateInfo dynamic{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = 6;
        dynamic.pDynamicStates = states;
        VkPipelineRenderingCreateInfo rendering{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = d.colorCount;
        rendering.pColorAttachmentFormats = formats.data();
        rendering.depthAttachmentFormat =
            d.depth.view ? d.depth.format : VK_FORMAT_UNDEFINED;
        rendering.stencilAttachmentFormat =
            d.depth.view && d.hasStencil ? d.depth.format : VK_FORMAT_UNDEFINED;
        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &rendering;
        pi.stageCount = 2;
        if (rects) {
            stages[2] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_GEOMETRY_BIT, gs, "main", nullptr};
            pi.stageCount = 3;
        }
        pi.pStages = stages;
        pi.pVertexInputState = &vi;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vp;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &blend;
        pi.pDynamicState = &dynamic;
        pi.layout = layout_;
        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pi, nullptr, &out) != VK_SUCCESS)
            out = VK_NULL_HANDLE;
        return out;
    }

    std::mutex m_;
    std::set<std::string> declined_;
    std::atomic<bool> logged_[7]{};
    std::map<std::vector<uint32_t>, VkPipeline> pipes_;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    static inline thread_local std::string info_;
};

} // namespace

Pass* particlePass() {
    static Particle pass;
    return &pass;
}

} // namespace host::native
