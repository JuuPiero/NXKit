// NXKit - 2D GPU layer on deko3d (see gfx.h).
//
// Frames in flight: 2. Each has its own slice of one CPU-visible block (command memory, vertex
// stream, index stream) guarded by a fence. Textures own their memory blocks; their image
// descriptors live in one descriptor set indexed by texture id, written through the command
// buffer (pushData) so updates are ordered with the draws.
#include <nxk/gfx.h>
#include <nxk/platform.h>
#include <switch.h>
#include <deko3d.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// kit shaders compiled by uam at build time (tools/native.ts writes nxk_shaders.cpp)
extern const uint8_t nxk_shader_sprite_vsh[];
extern const uint32_t nxk_shader_sprite_vsh_size;
extern const uint8_t nxk_shader_sprite_fsh[];
extern const uint32_t nxk_shader_sprite_fsh_size;

namespace nxk {
namespace gfx {
namespace {

constexpr int kFrames = 2;
constexpr uint32_t kMaxTextures = 4096;
constexpr uint32_t kSamplers = 6;  // filter (2) x wrap (3)
constexpr uint32_t kUboSize = DK_UNIFORM_BUF_ALIGNMENT;

uint32_t alignUp(uint32_t v, uint32_t a) { return (v + a - 1) & ~(a - 1); }

struct Tex {
    bool used = false;
    DkMemBlock mem = nullptr;
    DkImage image;
    DkMemBlock dsMem = nullptr;  // render textures: depth-stencil for masks
    DkImage ds;
    int w = 0, h = 0;
    bool premultiplied = true;
    bool render = false;
    Filter filter = Filter::Linear;
    Wrap wrap = Wrap::Clamp;
    uint32_t bytes = 0;
};

struct State {
    TextureId tex = ~0u;
    Blend blend = Blend::Normal;
    uint8_t colorMask = 0xF;
    float cutoff = 0;
    bool operator==(const State& o) const { return tex == o.tex && blend == o.blend && colorMask == o.colorMask && cutoff == o.cutoff; }
};

Config g_cfg;
DkDevice g_dev = nullptr;
DkQueue g_queue = nullptr;
DkSwapchain g_swap = nullptr;
DkMemBlock g_fbMem = nullptr, g_dsMem = nullptr;
DkImage g_fb[kFrames];
DkImage g_ds;
DkMemBlock g_codeMem = nullptr;
DkShader g_vsh, g_fsh;
DkMemBlock g_dynMem = nullptr;
uint32_t g_slice = 0;
DkCmdBuf g_cmd = nullptr;
DkFence g_fences[kFrames];
bool g_fenceUsed[kFrames] = {};
DkMemBlock g_descMem = nullptr;  // image descriptors, then sampler descriptors
DkMemBlock g_uboMem = nullptr;   // vertex UBO, fragment UBO
std::vector<Tex> g_tex;          // index = id - 1
std::vector<uint32_t> g_dirtyDescriptors;
size_t g_texBytes = 0;
TextureId g_white = 0;

// frame state
uint32_t g_frame = 0;
int g_ring = 0;
int g_fbSlot = -1;
bool g_inFrame = false;
Vertex* g_vtx = nullptr;
uint16_t* g_idx = nullptr;
uint32_t g_vtxCap = 0, g_idxCap = 0;
uint32_t g_vtxUsed = 0, g_idxUsed = 0;
uint32_t g_batchVertex = 0, g_batchIndex = 0;  // start of the pending batch
State g_state, g_bound;
bool g_boundValid = false;
float g_fragMode = -1, g_fragCutoff = -1;
float g_cutoff = 0;  // setAlphaCutoff
int g_targetW = 0, g_targetH = 0;
StencilMode g_stencil = StencilMode::Off;
uint8_t g_stencilRef = 0;
bool g_targetHasStencil = true;
Stats g_stats, g_last;
std::string g_shotPath;
DkMemBlock g_shotMem = nullptr;

uint32_t samplerIndex(Filter f, Wrap w) { return (uint32_t)f * 3 + (uint32_t)w; }

DkMemBlock makeBlock(uint32_t size, uint32_t flags) {
    DkMemBlockMaker m;
    dkMemBlockMakerDefaults(&m, g_dev, alignUp(size, DK_MEMBLOCK_ALIGNMENT));
    m.flags = flags;
    return dkMemBlockCreate(&m);
}

// image memory: its own block, offset aligned for the layout
bool makeImage(DkImage* img, DkMemBlock* mem, const DkImageLayout& layout) {
    uint32_t size = (uint32_t)dkImageLayoutGetSize(&layout);
    uint32_t align = dkImageLayoutGetAlignment(&layout);
    uint32_t extra = align > DK_MEMBLOCK_ALIGNMENT ? align : 0;
    *mem = makeBlock(size + extra, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image);
    if (!*mem) return false;
    DkGpuAddr base = dkMemBlockGetGpuAddr(*mem);
    uint32_t off = (uint32_t)(((base + align - 1) & ~(DkGpuAddr)(align - 1)) - base);
    dkImageInitialize(img, &layout, *mem, off);
    return true;
}

void layoutFor(DkImageLayout* layout, int w, int h, DkImageFormat fmt, uint32_t flags) {
    DkImageLayoutMaker m;
    dkImageLayoutMakerDefaults(&m, g_dev);
    m.flags = flags;
    m.format = fmt;
    m.dimensions[0] = (uint32_t)w;
    m.dimensions[1] = (uint32_t)h;
    dkImageLayoutInitialize(layout, &m);
}

// runs a one-off command list and waits for it (uploads, setup)
template <class F>
void runNow(F&& record) {
    DkMemBlock mem = makeBlock(64 * 1024, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    DkCmdBufMaker cm;
    dkCmdBufMakerDefaults(&cm, g_dev);
    DkCmdBuf cb = dkCmdBufCreate(&cm);
    dkCmdBufAddMemory(cb, mem, 0, 64 * 1024);
    record(cb);
    dkQueueSubmitCommands(g_queue, dkCmdBufFinishList(cb));
    dkQueueWaitIdle(g_queue);
    dkCmdBufDestroy(cb);
    dkMemBlockDestroy(mem);
}

void upload(Tex& t, const void* rgba) {
    uint32_t bytes = (uint32_t)t.w * (uint32_t)t.h * 4;
    DkMemBlock staging = makeBlock(bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    memcpy(dkMemBlockGetCpuAddr(staging), rgba, bytes);
    runNow([&](DkCmdBuf cb) {
        DkImageView view;
        dkImageViewDefaults(&view, &t.image);
        DkCopyBuf src = {dkMemBlockGetGpuAddr(staging), 0, 0};
        DkImageRect rect = {0, 0, 0, (uint32_t)t.w, (uint32_t)t.h, 1};
        dkCmdBufCopyBufferToImage(cb, &src, &view, &rect, 0);
    });
    dkMemBlockDestroy(staging);
}

void markDescriptor(TextureId id) { g_dirtyDescriptors.push_back(id); }

void writeDescriptors() {
    if (g_dirtyDescriptors.empty()) return;
    DkGpuAddr base = dkMemBlockGetGpuAddr(g_descMem);
    for (uint32_t id : g_dirtyDescriptors) {
        if (id == 0 || id > g_tex.size() || !g_tex[id - 1].used) continue;
        DkImageView view;
        dkImageViewDefaults(&view, &g_tex[id - 1].image);
        DkImageDescriptor d;
        dkImageDescriptorInitialize(&d, &view, false, false);
        dkCmdBufPushData(g_cmd, base + (DkGpuAddr)id * sizeof(DkImageDescriptor), &d, sizeof d);
    }
    g_dirtyDescriptors.clear();
    dkCmdBufBarrier(g_cmd, DkBarrier_None, DkInvalidateFlags_Descriptors);
}

void bindBlend(Blend b, uint8_t mask) {
    DkColorState cs;
    dkColorStateDefaults(&cs);
    dkColorStateSetBlendEnable(&cs, 0, b != Blend::None);
    dkCmdBufBindColorState(g_cmd, &cs);
    DkBlendState bs;
    dkBlendStateDefaults(&bs);
    DkBlendOp op = DkBlendOp_Add;
    DkBlendFactor sc = DkBlendFactor_One, dc = DkBlendFactor_InvSrcAlpha, sa = DkBlendFactor_One, da = DkBlendFactor_InvSrcAlpha;
    switch (b) {
        case Blend::Add: dc = da = DkBlendFactor_One; break;
        case Blend::Multiply: sc = DkBlendFactor_DstColor; break;
        case Blend::Screen: dc = DkBlendFactor_InvSrcColor; break;
        case Blend::Min: op = DkBlendOp_Min; dc = da = DkBlendFactor_One; break;
        case Blend::Max: op = DkBlendOp_Max; dc = da = DkBlendFactor_One; break;
        case Blend::Subtract: op = DkBlendOp_RevSub; dc = da = DkBlendFactor_One; break;
        case Blend::Erase: sc = sa = DkBlendFactor_Zero; break;
        default: break;
    }
    dkBlendStateSetOps(&bs, op, op);
    dkBlendStateSetFactors(&bs, sc, dc, sa, da);
    dkCmdBufBindBlendState(g_cmd, 0, &bs);
    DkColorWriteState ws;
    dkColorWriteStateDefaults(&ws);
    uint8_t m = (g_stencil == StencilMode::WriteIncr || g_stencil == StencilMode::WriteDecr) ? 0 : mask;
    dkColorWriteStateSetMask(&ws, 0, m);
    dkCmdBufBindColorWriteState(g_cmd, &ws);
}

void bindStencil() {
    DkDepthStencilState ds;
    dkDepthStencilStateDefaults(&ds);
    ds.depthTestEnable = 0;
    ds.depthWriteEnable = 0;
    ds.stencilTestEnable = g_stencil != StencilMode::Off && g_targetHasStencil;
    DkStencilOp pass = g_stencil == StencilMode::WriteIncr ? DkStencilOp_Incr : g_stencil == StencilMode::WriteDecr ? DkStencilOp_Decr : DkStencilOp_Keep;
    ds.stencilFrontFailOp = ds.stencilBackFailOp = DkStencilOp_Keep;
    ds.stencilFrontDepthFailOp = ds.stencilBackDepthFailOp = DkStencilOp_Keep;
    ds.stencilFrontPassOp = ds.stencilBackPassOp = pass;
    ds.stencilFrontCompareOp = ds.stencilBackCompareOp = DkCompareOp_Equal;
    dkCmdBufBindDepthStencilState(g_cmd, &ds);
    dkCmdBufSetStencil(g_cmd, DkFace_FrontAndBack, 0xFF, g_stencilRef, 0xFF);
}

void flush() {
    uint32_t count = g_idxUsed - g_batchIndex;
    if (count == 0) return;
    const State& s = g_state;
    if (!g_boundValid || s.blend != g_bound.blend || s.colorMask != g_bound.colorMask) bindBlend(s.blend, s.colorMask);
    if (!g_boundValid || s.tex != g_bound.tex) {
        TextureId id = s.tex ? s.tex : g_white;
        const Tex& t = g_tex[id - 1];
        dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 0, dkMakeTextureHandle(id, samplerIndex(t.filter, t.wrap)));
    }
    {
        const Tex& t = g_tex[(s.tex ? s.tex : g_white) - 1];
        float mode = t.premultiplied ? 0.0f : 1.0f;
        if (mode != g_fragMode || s.cutoff != g_fragCutoff) {
            float data[4] = {mode, s.cutoff, 0, 0};
            DkGpuAddr ubo = dkMemBlockGetGpuAddr(g_uboMem) + kUboSize;
            dkCmdBufPushConstants(g_cmd, ubo, kUboSize, 0, sizeof data, data);
            g_fragMode = mode;
            g_fragCutoff = s.cutoff;
        }
    }
    g_bound = s;
    g_boundValid = true;
    dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, count, 1, g_batchIndex, (int32_t)g_batchVertex, 0);
    g_stats.drawCalls++;
    g_batchIndex = g_idxUsed;
    g_batchVertex = g_vtxUsed;
}

void fullScissor() {
    DkScissor sc = {0, 0, (uint32_t)g_targetW, (uint32_t)g_targetH};
    dkCmdBufSetScissors(g_cmd, 0, &sc, 1);
}

void saveShot() {
    const int w = g_cfg.width, h = g_cfg.height;
    const uint8_t* px = (const uint8_t*)dkMemBlockGetCpuAddr(g_shotMem);
    const uint32_t row = ((uint32_t)w * 3 + 3) & ~3u;
    std::vector<uint8_t> bmp(54 + row * (uint32_t)h, 0);
    uint8_t* p = bmp.data();
    auto u32 = [](uint8_t* d, uint32_t v) { d[0] = v; d[1] = v >> 8; d[2] = v >> 16; d[3] = v >> 24; };
    p[0] = 'B'; p[1] = 'M';
    u32(p + 2, (uint32_t)bmp.size()); u32(p + 10, 54); u32(p + 14, 40);
    u32(p + 18, (uint32_t)w); u32(p + 22, (uint32_t)h);
    p[26] = 1; p[28] = 24;
    u32(p + 34, row * (uint32_t)h);
    for (int y = 0; y < h; y++) {
        const uint8_t* src = px + (size_t)(h - 1 - y) * (size_t)w * 4;  // BMP rows bottom-up
        uint8_t* dst = p + 54 + (size_t)y * row;
        for (int x = 0; x < w; x++) {
            dst[x * 3] = src[x * 4 + 2];
            dst[x * 3 + 1] = src[x * 4 + 1];
            dst[x * 3 + 2] = src[x * 4];
        }
    }
    if (platform::writeFile(g_shotPath.c_str(), bmp.data(), bmp.size())) platform::logf("%s", g_shotPath.c_str());
    else platform::logf("screenshot: cannot write %s", g_shotPath.c_str());
    g_shotPath.clear();
}

}  // namespace

bool init(const Config& c) {
    g_cfg = c;
    DkDeviceMaker dm;
    dkDeviceMakerDefaults(&dm);
    dm.flags = DkDeviceFlags_DepthZeroToOne | DkDeviceFlags_OriginUpperLeft;
    g_dev = dkDeviceCreate(&dm);
    if (!g_dev) return false;

    // framebuffers + depth-stencil
    DkImageLayout fbLayout;
    layoutFor(&fbLayout, c.width, c.height, DkImageFormat_RGBA8_Unorm, DkImageFlags_UsageRender | DkImageFlags_UsagePresent);
    uint32_t fbSize = alignUp((uint32_t)dkImageLayoutGetSize(&fbLayout), dkImageLayoutGetAlignment(&fbLayout));
    g_fbMem = makeBlock(kFrames * fbSize, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image);
    DkImage const* images[kFrames];
    for (int i = 0; i < kFrames; i++) {
        dkImageInitialize(&g_fb[i], &fbLayout, g_fbMem, (uint32_t)i * fbSize);
        images[i] = &g_fb[i];
    }
    DkSwapchainMaker sm;
    dkSwapchainMakerDefaults(&sm, g_dev, nwindowGetDefault(), images, kFrames);
    g_swap = dkSwapchainCreate(&sm);
    DkImageLayout dsLayout;
    layoutFor(&dsLayout, c.width, c.height, DkImageFormat_Z24S8, DkImageFlags_UsageRender);
    makeImage(&g_ds, &g_dsMem, dsLayout);

    // shaders
    g_codeMem = makeBlock(64 * 1024, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code);
    uint8_t* code = (uint8_t*)dkMemBlockGetCpuAddr(g_codeMem);
    uint32_t off = 0;
    auto load = [&](DkShader* sh, const uint8_t* bytes, uint32_t size) {
        memcpy(code + off, bytes, size);
        DkShaderMaker m;
        dkShaderMakerDefaults(&m, g_codeMem, off);
        dkShaderInitialize(sh, &m);
        off = alignUp(off + size, DK_SHADER_CODE_ALIGNMENT);
    };
    load(&g_vsh, nxk_shader_sprite_vsh, nxk_shader_sprite_vsh_size);
    load(&g_fsh, nxk_shader_sprite_fsh, nxk_shader_sprite_fsh_size);

    // per-frame memory: command memory, vertex stream, index stream
    g_vtxCap = c.vertexBytes / sizeof(Vertex);
    g_idxCap = c.indexBytes / sizeof(uint16_t);
    g_slice = alignUp(c.commandBytes, 256) + alignUp(c.vertexBytes, 256) + alignUp(c.indexBytes, 256);
    g_dynMem = makeBlock(kFrames * g_slice, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    DkCmdBufMaker cm;
    dkCmdBufMakerDefaults(&cm, g_dev);
    g_cmd = dkCmdBufCreate(&cm);

    g_descMem = makeBlock((kMaxTextures + 1 + kSamplers) * sizeof(DkImageDescriptor), DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    g_uboMem = makeBlock(2 * kUboSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);

    DkQueueMaker qm;
    dkQueueMakerDefaults(&qm, g_dev);
    qm.flags = DkQueueFlags_Graphics;
    g_queue = dkQueueCreate(&qm);

    // samplers (written once, CPU side: nothing reads them yet)
    DkSamplerDescriptor* sd = (DkSamplerDescriptor*)((uint8_t*)dkMemBlockGetCpuAddr(g_descMem) + (kMaxTextures + 1) * sizeof(DkImageDescriptor));
    for (int f = 0; f < 2; f++)
        for (int w = 0; w < 3; w++) {
            DkSampler s;
            dkSamplerDefaults(&s);
            s.minFilter = s.magFilter = f ? DkFilter_Linear : DkFilter_Nearest;
            DkWrapMode wm = w == 0 ? DkWrapMode_ClampToEdge : w == 1 ? DkWrapMode_Repeat : DkWrapMode_MirroredRepeat;
            s.wrapMode[0] = s.wrapMode[1] = s.wrapMode[2] = wm;
            dkSamplerDescriptorInitialize(&sd[f * 3 + w], &s);
        }

    const uint32_t white = 0xFFFFFFFFu;
    g_white = createTexture(1, 1, &white, true, Filter::Nearest, Wrap::Clamp);
    return true;
}

void shutdown() {
    if (!g_dev) return;
    dkQueueWaitIdle(g_queue);
    for (size_t i = 0; i < g_tex.size(); i++)
        if (g_tex[i].used) destroyTexture((TextureId)(i + 1));
    dkQueueDestroy(g_queue);
    dkCmdBufDestroy(g_cmd);
    if (g_shotMem) dkMemBlockDestroy(g_shotMem);
    dkMemBlockDestroy(g_uboMem);
    dkMemBlockDestroy(g_descMem);
    dkMemBlockDestroy(g_dynMem);
    dkMemBlockDestroy(g_codeMem);
    dkSwapchainDestroy(g_swap);
    dkMemBlockDestroy(g_dsMem);
    dkMemBlockDestroy(g_fbMem);
    dkDeviceDestroy(g_dev);
    g_dev = nullptr;
}

int screenWidth() { return g_cfg.width; }
int screenHeight() { return g_cfg.height; }

static TextureId allocId() {
    for (size_t i = 0; i < g_tex.size(); i++)
        if (!g_tex[i].used) return (TextureId)(i + 1);
    if (g_tex.size() >= kMaxTextures) return 0;
    g_tex.emplace_back();
    return (TextureId)g_tex.size();
}

TextureId createTexture(int w, int h, const void* rgba, bool premultiplied, Filter f, Wrap wrap) {
    if (w <= 0 || h <= 0) return 0;
    TextureId id = allocId();
    if (!id) return 0;
    Tex& t = g_tex[id - 1];
    t = Tex();
    DkImageLayout layout;
    layoutFor(&layout, w, h, DkImageFormat_RGBA8_Unorm, 0);
    if (!makeImage(&t.image, &t.mem, layout)) return 0;
    t.used = true;
    t.w = w;
    t.h = h;
    t.premultiplied = premultiplied;
    t.filter = f;
    t.wrap = wrap;
    t.bytes = (uint32_t)dkImageLayoutGetSize(&layout);
    g_texBytes += t.bytes;
    if (rgba) upload(t, rgba);
    markDescriptor(id);
    return id;
}

void updateTexture(TextureId id, const void* rgba) {
    if (id == 0 || id > g_tex.size() || !g_tex[id - 1].used || !rgba) return;
    upload(g_tex[id - 1], rgba);
}

void setSampler(TextureId id, Filter f, Wrap wrap) {
    if (id == 0 || id > g_tex.size()) return;
    if (g_inFrame && g_state.tex == id) flush();
    g_tex[id - 1].filter = f;
    g_tex[id - 1].wrap = wrap;
    if (g_bound.tex == id) g_boundValid = false;
}

TextureId createRenderTexture(int w, int h, Filter f) {
    if (w <= 0 || h <= 0) return 0;
    TextureId id = allocId();
    if (!id) return 0;
    Tex& t = g_tex[id - 1];
    t = Tex();
    DkImageLayout layout;
    layoutFor(&layout, w, h, DkImageFormat_RGBA8_Unorm, DkImageFlags_UsageRender);
    if (!makeImage(&t.image, &t.mem, layout)) return 0;
    DkImageLayout dsLayout;
    layoutFor(&dsLayout, w, h, DkImageFormat_Z24S8, DkImageFlags_UsageRender);
    makeImage(&t.ds, &t.dsMem, dsLayout);
    t.used = true;
    t.render = true;
    t.w = w;
    t.h = h;
    t.premultiplied = true;
    t.filter = f;
    t.bytes = (uint32_t)(dkImageLayoutGetSize(&layout) + dkImageLayoutGetSize(&dsLayout));
    g_texBytes += t.bytes;
    markDescriptor(id);
    return id;
}

void destroyTexture(TextureId id) {
    if (id == 0 || id > g_tex.size() || !g_tex[id - 1].used) return;
    if (g_inFrame) flush();
    // the GPU may still read it: wait (destruction is rare: scene changes)
    dkQueueWaitIdle(g_queue);
    Tex& t = g_tex[id - 1];
    if (t.mem) dkMemBlockDestroy(t.mem);
    if (t.dsMem) dkMemBlockDestroy(t.dsMem);
    g_texBytes -= t.bytes;
    t = Tex();
    if (g_bound.tex == id) g_boundValid = false;
}

int textureWidth(TextureId id) { return id && id <= g_tex.size() ? g_tex[id - 1].w : 0; }
int textureHeight(TextureId id) { return id && id <= g_tex.size() ? g_tex[id - 1].h : 0; }
size_t textureBytes() { return g_texBytes; }

void beginFrame() {
    g_ring = (int)(g_frame % kFrames);
    double t0 = platform::nowMs();
    if (g_fenceUsed[g_ring]) dkFenceWait(&g_fences[g_ring], -1);
    g_stats = Stats();
    g_stats.gpuWaitMs = (float)(platform::nowMs() - t0);
    uint8_t* cpu = (uint8_t*)dkMemBlockGetCpuAddr(g_dynMem) + (size_t)g_ring * g_slice;
    DkGpuAddr gpu = dkMemBlockGetGpuAddr(g_dynMem) + (DkGpuAddr)g_ring * g_slice;
    uint32_t cmdBytes = alignUp(g_cfg.commandBytes, 256), vtxBytes = alignUp(g_cfg.vertexBytes, 256);
    dkCmdBufClear(g_cmd);
    dkCmdBufAddMemory(g_cmd, g_dynMem, (uint32_t)g_ring * g_slice, cmdBytes);
    g_vtx = (Vertex*)(cpu + cmdBytes);
    g_idx = (uint16_t*)(cpu + cmdBytes + vtxBytes);
    g_vtxUsed = g_idxUsed = g_batchVertex = g_batchIndex = 0;
    g_boundValid = false;
    g_fragMode = g_fragCutoff = -1;
    g_inFrame = true;

    g_fbSlot = dkQueueAcquireImage(g_queue, g_swap);

    dkCmdBufBindImageDescriptorSet(g_cmd, dkMemBlockGetGpuAddr(g_descMem), kMaxTextures + 1);
    dkCmdBufBindSamplerDescriptorSet(g_cmd, dkMemBlockGetGpuAddr(g_descMem) + (kMaxTextures + 1) * sizeof(DkImageDescriptor), kSamplers);
    if (g_frame == 0) dkCmdBufBarrier(g_cmd, DkBarrier_None, DkInvalidateFlags_Descriptors);  // samplers written by the CPU
    writeDescriptors();

    DkShader const* shaders[] = {&g_vsh, &g_fsh};
    dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
    DkRasterizerState rs;
    dkRasterizerStateDefaults(&rs);
    rs.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(g_cmd, &rs);
    DkGpuAddr ubo = dkMemBlockGetGpuAddr(g_uboMem);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Vertex, 0, ubo, kUboSize);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Fragment, 0, ubo + kUboSize, kUboSize);
    DkVtxAttribState attribs[3] = {};
    attribs[0].bufferId = 0; attribs[0].offset = 0; attribs[0].size = DkVtxAttribSize_2x32; attribs[0].type = DkVtxAttribType_Float;
    attribs[1].bufferId = 0; attribs[1].offset = 8; attribs[1].size = DkVtxAttribSize_2x32; attribs[1].type = DkVtxAttribType_Float;
    attribs[2].bufferId = 0; attribs[2].offset = 16; attribs[2].size = DkVtxAttribSize_4x8; attribs[2].type = DkVtxAttribType_Unorm;
    dkCmdBufBindVtxAttribState(g_cmd, attribs, 3);
    DkVtxBufferState vbs = {sizeof(Vertex), 0};
    dkCmdBufBindVtxBufferState(g_cmd, &vbs, 1);
    dkCmdBufBindVtxBuffer(g_cmd, 0, gpu + cmdBytes, vtxBytes);
    dkCmdBufBindIdxBuffer(g_cmd, DkIdxFormat_Uint16, gpu + cmdBytes + vtxBytes);
    g_stencil = StencilMode::Off;
    g_stencilRef = 0;
}

void beginTarget(TextureId target, int w, int h, const float view[4]) {
    flush();
    DkImageView color, ds;
    if (target && target <= g_tex.size() && g_tex[target - 1].render) {
        Tex& t = g_tex[target - 1];
        dkImageViewDefaults(&color, &t.image);
        dkImageViewDefaults(&ds, &t.ds);
        g_targetHasStencil = t.dsMem != nullptr;
    } else {
        dkImageViewDefaults(&color, &g_fb[g_fbSlot]);
        dkImageViewDefaults(&ds, &g_ds);
        g_targetHasStencil = true;
    }
    // what was rendered before may be sampled now
    dkCmdBufBarrier(g_cmd, DkBarrier_Fragments, DkInvalidateFlags_Image);
    dkCmdBufBindRenderTarget(g_cmd, &color, g_targetHasStencil ? &ds : nullptr);
    g_targetW = w;
    g_targetH = h;
    DkViewport vp = {0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};
    dkCmdBufSetViewports(g_cmd, 0, &vp, 1);
    fullScissor();
    float vw = view[2] != 0 ? view[2] : 1, vh = view[3] != 0 ? view[3] : 1;
    // clip space y points up (deko3d keeps GL's NDC; OriginUpperLeft only moves window coordinates): y down = -y
    float data[4] = {2.0f / vw, -2.0f / vh, -1.0f - 2.0f * view[0] / vw, 1.0f + 2.0f * view[1] / vh};
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_uboMem), kUboSize, 0, sizeof data, data);
    g_stencil = StencilMode::Off;
    bindStencil();
    g_boundValid = false;
}

void clear(float r, float g, float b, float a, bool stencil) {
    flush();
    fullScissor();
    dkCmdBufClearColorFloat(g_cmd, 0, DkColorMask_RGBA, r, g, b, a);
    if (stencil && g_targetHasStencil) dkCmdBufClearDepthStencil(g_cmd, true, 1.0f, 0xFF, 0);
}

void setScissor(const int* rect) {
    flush();
    if (!rect) {
        fullScissor();
        return;
    }
    int x = rect[0] < 0 ? 0 : rect[0], y = rect[1] < 0 ? 0 : rect[1];
    int x2 = rect[0] + rect[2], y2 = rect[1] + rect[3];
    if (x2 > g_targetW) x2 = g_targetW;
    if (y2 > g_targetH) y2 = g_targetH;
    DkScissor sc = {(uint32_t)x, (uint32_t)y, (uint32_t)(x2 > x ? x2 - x : 0), (uint32_t)(y2 > y ? y2 - y : 0)};
    dkCmdBufSetScissors(g_cmd, 0, &sc, 1);
}

void setStencil(StencilMode mode, uint8_t ref) {
    if (mode == g_stencil && ref == g_stencilRef) return;
    flush();
    g_stencil = mode;
    g_stencilRef = ref;
    bindStencil();
    g_boundValid = false;  // color write mask depends on the stencil mode
}

void setAlphaCutoff(float cutoff) { g_cutoff = cutoff > 0 ? cutoff : 0; }

void draw(const Vertex* vertices, uint32_t vertexCount, const uint16_t* indices, uint32_t indexCount,
          TextureId texture, Blend blend, uint8_t colorMask) {
    if (!g_inFrame || vertexCount == 0 || indexCount == 0) return;
    State s{texture, blend, colorMask, g_cutoff};
    if (!(s == g_state)) {
        flush();
        g_state = s;
    }
    if (vertexCount > g_vtxCap || indexCount > g_idxCap) return;
    if (g_vtxUsed + vertexCount > g_vtxCap || g_idxUsed + indexCount > g_idxCap) return;  // stream full: dropped
    if (g_vtxUsed + vertexCount - g_batchVertex > 65535) flush();
    memcpy(g_vtx + g_vtxUsed, vertices, vertexCount * sizeof(Vertex));
    uint16_t base = (uint16_t)(g_vtxUsed - g_batchVertex);
    uint16_t* out = g_idx + g_idxUsed;
    for (uint32_t i = 0; i < indexCount; i++) out[i] = (uint16_t)(indices[i] + base);
    g_vtxUsed += vertexCount;
    g_idxUsed += indexCount;
    g_stats.vertices += vertexCount;
    g_stats.indices += indexCount;
}

void endFrame() {
    if (!g_inFrame) return;
    flush();
    bool shot = !g_shotPath.empty();
    if (shot) {
        const uint32_t bytes = (uint32_t)g_cfg.width * (uint32_t)g_cfg.height * 4;
        if (!g_shotMem) g_shotMem = makeBlock(bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
        dkCmdBufBarrier(g_cmd, DkBarrier_Fragments, 0);
        DkImageView view;
        dkImageViewDefaults(&view, &g_fb[g_fbSlot]);
        DkImageRect rect = {0, 0, 0, (uint32_t)g_cfg.width, (uint32_t)g_cfg.height, 1};
        DkCopyBuf dst = {dkMemBlockGetGpuAddr(g_shotMem), 0, 0};
        dkCmdBufCopyImageToBuffer(g_cmd, &view, &rect, &dst, 0);
    }
    dkCmdBufSignalFence(g_cmd, &g_fences[g_ring], false);
    g_fenceUsed[g_ring] = true;
    dkQueueSubmitCommands(g_queue, dkCmdBufFinishList(g_cmd));
    dkQueuePresentImage(g_queue, g_swap, g_fbSlot);
    if (shot) {
        dkQueueWaitIdle(g_queue);
        saveShot();
    }
    g_inFrame = false;
    g_last = g_stats;
    g_frame++;
}

void requestScreenshot(const char* path) { g_shotPath = path ? path : ""; }

const Stats& lastFrameStats() { return g_last; }

}  // namespace gfx
}  // namespace nxk
