// NXKit - 2D GPU layer on deko3d (see gfx.h).
//
// Frames in flight: 2. Each has its own slice of one CPU-visible block (command memory, vertex
// stream, index stream) guarded by a fence. Textures own their memory blocks; their image
// descriptors live in one descriptor set indexed by texture id, written through the command
// buffer (pushData) so updates are ordered with the draws.
#include <nxk/gfx.h>
#include <nxk/gfx3d.h>
#include <nxk/platform.h>
#include <switch.h>
#include <deko3d.h>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// kit shaders compiled by uam at build time (tools/native.ts writes nxk_shaders.cpp)
extern const uint8_t nxk_shader_sprite_vsh[];
extern const uint32_t nxk_shader_sprite_vsh_size;
extern const uint8_t nxk_shader_sprite_fsh[];
extern const uint32_t nxk_shader_sprite_fsh_size;
extern const uint8_t nxk_shader_mesh_vsh[];
extern const uint32_t nxk_shader_mesh_vsh_size;
extern const uint8_t nxk_shader_mesh_fsh[];
extern const uint32_t nxk_shader_mesh_fsh_size;
extern const uint8_t nxk_shader_meshc_vsh[];
extern const uint8_t nxk_shader_spritec_vsh[];
extern const uint32_t nxk_shader_spritec_vsh_size;
extern const uint8_t nxk_shader_spritef_vsh[];
extern const uint32_t nxk_shader_spritef_vsh_size;
extern const uint32_t nxk_shader_meshc_vsh_size;
extern const uint8_t nxk_shader_sky_vsh[];
extern const uint32_t nxk_shader_sky_vsh_size;
extern const uint8_t nxk_shader_sky_fsh[];
extern const uint32_t nxk_shader_sky_fsh_size;
extern const uint8_t nxk_shader_shadow_vsh[];
extern const uint32_t nxk_shader_shadow_vsh_size;
extern const uint8_t nxk_shader_shadow_fsh[];
extern const uint32_t nxk_shader_shadow_fsh_size;
extern const uint8_t nxk_shader_meshi_vsh[];
extern const uint32_t nxk_shader_meshi_vsh_size;
extern const uint8_t nxk_shader_tree_vsh[];
extern const uint32_t nxk_shader_tree_vsh_size;
extern const uint8_t nxk_shader_shadowa_fsh[];
extern const uint32_t nxk_shader_shadowa_fsh_size;
extern const uint8_t nxk_shader_shadowt_vsh[];
extern const uint32_t nxk_shader_shadowt_vsh_size;
extern const uint8_t nxk_shader_resolve_fsh[];
extern const uint32_t nxk_shader_resolve_fsh_size;
extern const uint8_t nxk_shader_shadowt_fsh[];
extern const uint32_t nxk_shader_shadowt_fsh_size;
extern const uint8_t nxk_shader_grass_vsh[];
extern const uint32_t nxk_shader_grass_vsh_size;
extern const uint8_t nxk_shader_shadowi_vsh[];
extern const uint32_t nxk_shader_shadowi_vsh_size;
extern const uint8_t nxk_shader_post_vsh[];
extern const uint32_t nxk_shader_post_vsh_size;
extern const uint8_t nxk_shader_post_fsh[];
extern const uint32_t nxk_shader_post_fsh_size;
extern const uint8_t nxk_shader_image_fsh[];
extern const uint32_t nxk_shader_image_fsh_size;
extern const uint8_t nxk_shader_lut_fsh[];
extern const uint32_t nxk_shader_lut_fsh_size;

namespace nxk {
namespace gfx {
namespace {

constexpr int kFrames = 2;
constexpr uint32_t kMaxTextures = 4096;
constexpr uint32_t kSamplers = 14;  // filter (2) x wrap (3), the shadow-map compare one, the cube maps' trilinear one, filter x wrap with mips
constexpr uint32_t kShadowSampler = 6;
constexpr uint32_t kCubeSampler = 7;
constexpr uint32_t kMipSamplers = 8;
// image descriptors: id = the image, id + kSrgbViews = the same image read as sRGB (RGBA8 images; others: the same)
constexpr uint32_t kSrgbViews = kMaxTextures + 1;
constexpr uint32_t kImageDescriptors = 2 * (kMaxTextures + 1);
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
    bool depth = false;  // createShadowMap: the image is a depth buffer
    bool alias = false;  // a view of another texture's depth-stencil (owns no memory)
    bool cube = false;   // createCubeTexture: 6 faces, `levels` mips
    bool rgba8 = false;  // RGBA8_Unorm: has an sRGB view
    bool half = false;   // RGBA16_Float: linear colors
    bool linear = false;  // render textures whose texels read as linear colors (RGBA16F, RGBA8_sRGB)
    uint8_t levels = 1, texelBytes = 4;
    TextureId depthView = 0;  // hdrDepthView: the alias sampling `ds`
    Filter filter = Filter::Linear;
    Wrap wrap = Wrap::Clamp;
    uint32_t bytes = 0;
};

struct State {
    TextureId tex = ~0u;
    Blend blend = Blend::Normal;
    uint8_t colorMask = 0xF;
    float cutoff = 0;
    uint32_t shader = 0;  // setSpriteShader: the app shader + the serial of its data (0 = built-in)
    bool operator==(const State& o) const { return tex == o.tex && blend == o.blend && colorMask == o.colorMask && cutoff == o.cutoff && shader == o.shader; }
};

// app fragment shaders (setSpriteShader)
struct SpriteShader {
    DkMemBlock mem = nullptr;
    DkShader shader;
};
constexpr uint32_t kSpriteShaderData = 4096;
struct SpriteShaderUse {
    SpriteShaderId id = 0;
    uint32_t serial = 0;
    uint32_t bytes = 0;
    uint8_t data[kSpriteShaderData];
    TextureId textures[7] = {};
    int textureCount = 0;
};

Config g_cfg;
DkDevice g_dev = nullptr;
DkQueue g_queue = nullptr;
DkSwapchain g_swap = nullptr;
DkMemBlock g_fbMem = nullptr, g_dsMem = nullptr;
DkImage g_fb[kFrames];
DkImage g_ds;
DkMemBlock g_codeMem = nullptr;
DkShader g_vsh, g_fsh, g_spritecVsh, g_spritefVsh;
std::vector<SpriteShader> g_spriteShaders;  // index = id - 1
SpriteShaderUse g_spriteUse;                 // what the current state's shader draws with
uint32_t g_spriteSerial = 0;
uint32_t g_curShader = 0;                   // State::shader of the next draws
DkMemBlock g_spriteUbo = nullptr;            // their block (pushed per batch)
DkShader g_meshiVsh, g_shadowiVsh, g_grassVsh, g_treeVsh, g_shadowaFsh, g_shadowtVsh, g_shadowtFsh, g_resolveFsh;
DkShader g_meshVsh, g_meshcVsh, g_meshFsh, g_skyVsh, g_skyFsh, g_shadowVsh, g_shadowFsh, g_postVsh, g_postFsh, g_imageFsh, g_lutFsh;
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
TextureId g_target = 0;  // the current beginTarget (0 = the screen)
StencilMode g_stencil = StencilMode::Off;
uint8_t g_stencilRef = 0;
bool g_targetHasStencil = true;
Stats g_stats, g_last;
DkGpuAddr g_streamGpu = 0;   // this frame's vertex stream (index stream follows it)
uint32_t g_streamVtxBytes = 0;

// 3D (gfx3d.h)
struct Mesh {
    DkMemBlock mem = nullptr;
    uint32_t vertexCount = 0, indexCount = 0, indexOffset = 0, bytes = 0;
    uint32_t vertexBytes = 0;  // one vertex copy (dynamic meshes: kFrames copies, the frame's at g_ring)
    uint32_t uv1Offset = 0;    // createMesh uv1: 2 floats per vertex after the indices (0 = none)
    uint32_t colorOffset = 0;  // colors: 4 floats per vertex (dynamic meshes: kFrames copies of colorBytes), 0 = none
    uint32_t colorBytes = 0;
    bool dynamic = false;
};
std::vector<Mesh> g_meshes;  // index = id - 1
size_t g_meshBytes = 0;
// createGrass: static instance buffers (counted in meshBytes)
struct GrassBuf {
    DkMemBlock mem = nullptr;
    uint32_t count = 0, bytes = 0;
};
std::vector<GrassBuf> g_grass;  // index = id - 1
std::vector<DkMemBlock> g_grassRetired[kFrames];  // destroyGrass: freed once the frame that may read them has finished
const Trees3D* g_treeParams = nullptr;  // drawTrees: pipe 4
const Grass3D* g_grassParams = nullptr;  // drawGrass: read by prepareDraw (pipe 3)
// reflection probe maps of the current view (begin3D: View3D::probes), bound per draw by prepareDraw
TextureId g_probeMaps[kMaxProbes3D] = {};
int g_probeCount = 0;
constexpr uint32_t kFrameUboSize = 4096;  // mesh_fsh.glsl Frame (3888 bytes)
constexpr uint32_t kDrawUboSize = 512;    // Draw (416 bytes; uniform buffers are 256-byte aligned)
constexpr uint32_t kShadowUboSize = 256;  // shadowt_vsh.glsl Shadow (224 bytes)
constexpr uint32_t kPostUboSize = 1024;   // post_fsh.glsl Post (1008 bytes)
DkMemBlock g_ubo3dMem = nullptr;          // Frame, Draw, Shadow, Post, the constant vertex streams
constexpr uint32_t kConstVertexAt = kFrameUboSize + kDrawUboSize + kShadowUboSize + kPostUboSize;  // white, uv 0 (bindMeshStreams)
bool g_drawUv1 = false;                   // drawMeshRanges: the mesh has a uv1 stream (read by prepareDraw)
uint32_t g_streamStrides = ~0u;           // bindMeshStreams: the vertex buffer layout bound
// app mesh programs (createMeshShader): their block (binding 2 of both stages, pushed per draw)
struct MeshShader {
    DkMemBlock mem = nullptr;
    DkShader vsh, fsh, ivsh;
    bool instanced = false;  // ivsh: drawMeshInstanced
};
std::vector<MeshShader> g_meshShaders;  // index = id - 1
constexpr uint32_t kMeshShaderData = 4096;
DkMemBlock g_meshShaderUbo = nullptr;
bool g_in3D = false, g_inShadow = false;
Cull g_shadowCull = Cull::None;
int g_shadowShaders = -1;  // shadow pass: bit 0 instanced, bit 1 cutout, 4 = tree billboards
bool g_shadowCut = false;  // setShadowCutout
bool g_shadowClamp = true;       // shadow pass: depth clamp (directional maps)
// uploadInstances: a ring of kFrames slices (allocated at the first upload), this frame's runs
constexpr uint32_t kInstanceBytes = 80;  // 16 floats of matrix + 4 of color
DkMemBlock g_instMem = nullptr;
uint32_t g_instSlice = 0, g_instUsed = 0;
struct InstanceRun {
    uint32_t offset, count;  // bytes into the frame's slice, instances
};
std::vector<InstanceRun> g_instRuns;
// createInstances: their own buffers; ids carry kStaticInstances
constexpr uint32_t kStaticInstances = 0x80000000u;
struct InstanceBuf {
    DkMemBlock mem = nullptr;
    InstanceRun run = {0, 0};
    uint32_t bytes = 0;
};
std::vector<InstanceBuf> g_instBufs;  // index = (id & ~kStaticInstances) - 1
// bloom chain (postProcess): RGBA16F levels at 1/2, 1/4... of the target, down and up
struct BloomChain {
    int w = 0, h = 0, levels = 0;
    TextureId down[8] = {}, up[8] = {};
};
// postProcess with automatic exposure: 64 / 16 / 4 / 1 luminance reduction + the adapted value ping-pong (1 x 1)
struct ExposureChain {
    TextureId lum[4] = {}, hist[2] = {};
    int read = 0;
    bool valid = false;
};
// volumetric fog: half-resolution march + history ping-pong
struct FogChain {
    TextureId march = 0, hist[2] = {};
    int w = 0, h = 0, read = 0;
    bool valid = false;
    uint32_t frame = 0;
    float prevViewProj[16];
};
// postProcess passes (PostPasses3D): full-resolution ping-pong copies of the image, half-resolution depth of field,
// the AO image; the camera's previous view-projection (motion blur)
struct PassChain {
    TextureId full[2] = {}, half[2] = {}, ao = 0;
    int w = 0, h = 0, aoW = 0, aoH = 0;
    bool motionValid = false;
    float prevViewProj[16];
};
// imagePasses: reflection trace + histories (reflections, temporal AA) ping-pong
struct ImageChain {
    TextureId trace = 0, ssr[2] = {}, taa[2] = {};
    int w = 0, h = 0, ssrRead = 0, taaRead = 0;
    bool ssrValid = false, taaValid = false;
    uint32_t frame = 0;
    float prevViewProj[16], prevJitter[2] = {};
};
// The passes' images and histories are kept per camera (useHistory): cameras of different sizes never recreate each
// other's images, and each one reprojects into its own previous frame. Dropped when unused for a while.
struct CameraImages {
    uint32_t camera = 0, lastFrame = 0;
    BloomChain bloom;
    TextureId fxaa = 0;  // postProcess with FXAA: the composite's LDR image
    ExposureChain exposure;
    FogChain fog;
    PassChain passes;
    ImageChain image;
    TextureId upscaled = 0;  // upscale: the enlarged image before its sharpening
};
std::vector<CameraImages*> g_cameras;
CameraImages* g_cam = nullptr;
CameraImages& cam();
void dropUnusedHistories();
// beginMultisample: the multisampled images by size / format / samples, dropped once unused for a while
struct MsImage {
    TextureId color = 0, depth = 0;  // depth = an alias of color's ds
    int w = 0, h = 0, samples = 0;
    DkImageFormat format = DkImageFormat_None;
    uint64_t lastFrame = 0;
};
std::vector<MsImage> g_msImages;
void dropMsImages();
int g_msActive = -1;        // the image being drawn into (index), -1 = none
TextureId g_msTarget = 0;   // what it resolves to
float g_msView[4];
struct State3D {
    Blend blend = Blend::None;
    Cull cull = Cull::None;
    bool mirrored = false;
    bool depthWrite = false, depthTest = false;
    Stencil3D stencil = Stencil3D::Off;
    uint8_t stencilBits = 0;
    bool noColor = false;
    TextureId tex = ~0u;
    bool texRepeat = false;
    bool valid = false;
    int pipe = 0;  // bound vertex layout: 0 = Vertex3D (mesh_vsh), 1 = VertexColor3D (meshc_vsh), 2 = Vertex3D + instances (meshi_vsh), 3 = Vertex3D + grass (grass_vsh)
    MeshShaderId program = 0;  // pipe 0: the app program bound (0 = mesh_vsh / mesh_fsh)
} g_s3;
std::string g_shotPath;
DkMemBlock g_shotMem = nullptr;

uint32_t samplerIndex(Filter f, Wrap w) { return (uint32_t)f * 3 + (uint32_t)w; }
uint32_t samplerOf(const Tex& t, bool repeat = false) { return t.cube ? kCubeSampler : samplerIndex(t.filter, repeat ? Wrap::Repeat : t.wrap) + (t.levels > 1 ? kMipSamplers : 0); }

DkMemBlock makeBlock(uint32_t size, uint32_t flags) {
    DkMemBlockMaker m;
    dkMemBlockMakerDefaults(&m, g_dev, alignUp(size, DK_MEMBLOCK_ALIGNMENT));
    m.flags = flags;
    return dkMemBlockCreate(&m);
}

// Command memory beyond Config::commandBytes: deko3d asks for more when a frame records more (thousands of draws
// with their pushed uniforms); without this callback it stopped the app. Blocks are kept per ring slot (the GPU
// reads them until that frame's fence) and reused by the next frames of the slot.
std::vector<DkMemBlock> g_cmdExtra[kFrames];
size_t g_cmdExtraUsed[kFrames] = {};
uint32_t g_cmdExtraLogged = 0;
void addCommandMemory(void*, DkCmdBuf cb, size_t minReq) {
    std::vector<DkMemBlock>& list = g_cmdExtra[g_ring];
    size_t& used = g_cmdExtraUsed[g_ring];
    const uint32_t want = alignUp((uint32_t)(minReq > g_cfg.commandBytes ? minReq : g_cfg.commandBytes), DK_MEMBLOCK_ALIGNMENT);
    while (used < list.size() && dkMemBlockGetSize(list[used]) < want) used++;
    if (used == list.size()) list.push_back(makeBlock(want, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached));
    DkMemBlock b = list[used++];
    dkCmdBufAddMemory(cb, b, 0, (uint32_t)dkMemBlockGetSize(b));
    if ((uint32_t)used > g_cmdExtraLogged) {
        g_cmdExtraLogged = (uint32_t)used;
        char line[128];
        snprintf(line, sizeof line, "gfx: a frame needed %u more block(s) of command memory (Config::commandBytes %u KB)", (unsigned)used, (unsigned)(g_cfg.commandBytes >> 10));
        platform::log(line);
    }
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

void layoutFor(DkImageLayout* layout, int w, int h, DkImageFormat fmt, uint32_t flags, int levels = 1) {
    DkImageLayoutMaker m;
    dkImageLayoutMakerDefaults(&m, g_dev);
    m.flags = flags;
    m.format = fmt;
    m.dimensions[0] = (uint32_t)w;
    m.dimensions[1] = (uint32_t)h;
    m.mipLevels = (uint32_t)levels;
    // deko3d gives images of 6 - 8 rows blocks of two GOBs (1.5 x the height, rounded up) but sizes and samples them as one:
    // copies wrote behind the image's memory (heap corruption) and it read back scrambled
    if (h <= 8 && !(flags & DkImageFlags_PitchLinear)) m.flags |= DkImageFlags_CustomTileSize, m.tileSize = DkTileSize_OneGob;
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
    uint32_t bytes = 0;
    const auto side = [](int n, int l) { return (uint32_t)(n >> l > 0 ? n >> l : 1); };
    for (int l = 0; l < t.levels; l++) bytes += side(t.w, l) * side(t.h, l) * t.texelBytes;
    DkMemBlock staging = makeBlock(bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    memcpy(dkMemBlockGetCpuAddr(staging), rgba, bytes);
    runNow([&](DkCmdBuf cb) {
        DkGpuAddr at = dkMemBlockGetGpuAddr(staging);
        for (int l = 0; l < t.levels; l++) {
            const uint32_t w = side(t.w, l), h = side(t.h, l);
            DkImageView view;
            dkImageViewDefaults(&view, &t.image);
            view.mipLevelOffset = (uint8_t)l;
            DkCopyBuf src = {at, 0, 0};
            DkImageRect rect = {0, 0, 0, w, h, 1};
            dkCmdBufCopyBufferToImage(cb, &src, &view, &rect, 0);
            at += (DkGpuAddr)w * h * t.texelBytes;
        }
    });
    dkMemBlockDestroy(staging);
}

void writeDescriptors();
// textures created during a frame get their descriptor in this frame's command list (else at the next beginFrame)
void markDescriptor(TextureId id) {
    g_dirtyDescriptors.push_back(id);
    if (g_inFrame) writeDescriptors();
}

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
        if (g_tex[id - 1].rgba8) {
            view.format = DkImageFormat_RGBA8_Unorm_sRGB;
            dkImageDescriptorInitialize(&d, &view, false, false);
        }
        dkCmdBufPushData(g_cmd, base + (DkGpuAddr)(id + kSrgbViews) * sizeof(DkImageDescriptor), &d, sizeof d);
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

// the pipeline state of g_state (framed: drawFramed's vertex shader, always rebound)
void bindState(bool framed) {
    const State& s = g_state;
    if (framed || !g_boundValid || s.shader != g_bound.shader) {
        // app shader: its program, block and textures (the serial changes with every setSpriteShader)
        const bool custom = s.shader && g_spriteUse.id && g_spriteUse.id <= g_spriteShaders.size();
        const bool wasCustom = g_boundValid && g_bound.shader;
        if (custom) {
            DkShader const* shaders[] = {framed ? &g_spritefVsh : &g_spritecVsh, &g_spriteShaders[g_spriteUse.id - 1].shader};
            dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
            DkGpuAddr ubo = dkMemBlockGetGpuAddr(g_spriteUbo);
            dkCmdBufBindUniformBuffer(g_cmd, DkStage_Fragment, 1, ubo, kSpriteShaderData);
            if (g_spriteUse.bytes) dkCmdBufPushConstants(g_cmd, ubo, kSpriteShaderData, 0, alignUp(g_spriteUse.bytes, 4), g_spriteUse.data);
            for (int i = 0; i < g_spriteUse.textureCount; i++) {
                TextureId id = g_spriteUse.textures[i];
                if (!id || id > g_tex.size() || !g_tex[id - 1].used) id = g_white;
                const Tex& t = g_tex[id - 1];
                dkCmdBufBindTexture(g_cmd, DkStage_Fragment, (uint32_t)(i + 1), dkMakeTextureHandle(id, samplerOf(t)));
            }
        } else if (wasCustom || !g_boundValid) {
            DkShader const* shaders[] = {&g_vsh, &g_fsh};
            dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
        }
    }
    if (!g_boundValid || s.blend != g_bound.blend || s.colorMask != g_bound.colorMask) bindBlend(s.blend, s.colorMask);
    if (!g_boundValid || s.tex != g_bound.tex) {
        TextureId id = s.tex ? s.tex : g_white;
        const Tex& t = g_tex[id - 1];
        dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 0, dkMakeTextureHandle(id, samplerOf(t)));
    }
    {
        const Tex& t = g_tex[(s.tex ? s.tex : g_white) - 1];
        float mode = t.half || t.linear ? 2.0f : t.premultiplied ? 0.0f : 1.0f;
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
}

void flush() {
    uint32_t count = g_idxUsed - g_batchIndex;
    if (count == 0) return;
    bindState(false);
    dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, count, 1, g_batchIndex, (int32_t)g_batchVertex, 0);
    g_stats.drawCalls++;
    g_batchIndex = g_idxUsed;
    g_batchVertex = g_vtxUsed;
}

// the 2D pipeline state (frame start, after a 3D pass)
void bind2D() {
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
    dkCmdBufBindVtxBuffer(g_cmd, 0, g_streamGpu, g_streamVtxBytes);
    dkCmdBufBindIdxBuffer(g_cmd, DkIdxFormat_Uint16, g_streamGpu + g_streamVtxBytes);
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
    g_codeMem = makeBlock(256 * 1024, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code);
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
    load(&g_meshVsh, nxk_shader_mesh_vsh, nxk_shader_mesh_vsh_size);
    load(&g_meshFsh, nxk_shader_mesh_fsh, nxk_shader_mesh_fsh_size);
    load(&g_meshcVsh, nxk_shader_meshc_vsh, nxk_shader_meshc_vsh_size);
    load(&g_spritecVsh, nxk_shader_spritec_vsh, nxk_shader_spritec_vsh_size);
    load(&g_spritefVsh, nxk_shader_spritef_vsh, nxk_shader_spritef_vsh_size);
    load(&g_skyVsh, nxk_shader_sky_vsh, nxk_shader_sky_vsh_size);
    load(&g_skyFsh, nxk_shader_sky_fsh, nxk_shader_sky_fsh_size);
    load(&g_shadowVsh, nxk_shader_shadow_vsh, nxk_shader_shadow_vsh_size);
    load(&g_shadowFsh, nxk_shader_shadow_fsh, nxk_shader_shadow_fsh_size);
    load(&g_postVsh, nxk_shader_post_vsh, nxk_shader_post_vsh_size);
    load(&g_meshiVsh, nxk_shader_meshi_vsh, nxk_shader_meshi_vsh_size);
    load(&g_grassVsh, nxk_shader_grass_vsh, nxk_shader_grass_vsh_size);
    load(&g_treeVsh, nxk_shader_tree_vsh, nxk_shader_tree_vsh_size);
    load(&g_shadowaFsh, nxk_shader_shadowa_fsh, nxk_shader_shadowa_fsh_size);
    load(&g_shadowtVsh, nxk_shader_shadowt_vsh, nxk_shader_shadowt_vsh_size);
    load(&g_shadowtFsh, nxk_shader_shadowt_fsh, nxk_shader_shadowt_fsh_size);
    load(&g_resolveFsh, nxk_shader_resolve_fsh, nxk_shader_resolve_fsh_size);
    load(&g_shadowiVsh, nxk_shader_shadowi_vsh, nxk_shader_shadowi_vsh_size);
    load(&g_postFsh, nxk_shader_post_fsh, nxk_shader_post_fsh_size);
    load(&g_imageFsh, nxk_shader_image_fsh, nxk_shader_image_fsh_size);
    load(&g_lutFsh, nxk_shader_lut_fsh, nxk_shader_lut_fsh_size);

    // per-frame memory: command memory, vertex stream, index stream
    g_vtxCap = c.vertexBytes / sizeof(Vertex);
    g_idxCap = c.indexBytes / sizeof(uint16_t);
    g_slice = alignUp(c.commandBytes, 256) + alignUp(c.vertexBytes, 256) + alignUp(c.indexBytes, 256);
    g_dynMem = makeBlock(kFrames * g_slice, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    DkCmdBufMaker cm;
    dkCmdBufMakerDefaults(&cm, g_dev);
    cm.cbAddMem = addCommandMemory;
    g_cmd = dkCmdBufCreate(&cm);

    g_descMem = makeBlock((kImageDescriptors + kSamplers) * sizeof(DkImageDescriptor), DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    g_uboMem = makeBlock(2 * kUboSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    g_spriteUbo = makeBlock(kSpriteShaderData, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    g_ubo3dMem = makeBlock(alignUp(kConstVertexAt + 32, DK_MEMBLOCK_ALIGNMENT), DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    if (g_ubo3dMem) {
        static const float constant[8] = {1, 1, 1, 1, 0, 0, 0, 0};
        memcpy((uint8_t*)dkMemBlockGetCpuAddr(g_ubo3dMem) + kConstVertexAt, constant, sizeof constant);
    }
    g_meshShaderUbo = makeBlock(kMeshShaderData, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);

    DkQueueMaker qm;
    dkQueueMakerDefaults(&qm, g_dev);
    qm.flags = DkQueueFlags_Graphics;
    g_queue = dkQueueCreate(&qm);

    // samplers (written once, CPU side: nothing reads them yet)
    DkSamplerDescriptor* sd = (DkSamplerDescriptor*)((uint8_t*)dkMemBlockGetCpuAddr(g_descMem) + kImageDescriptors * sizeof(DkImageDescriptor));
    for (int f = 0; f < 2; f++)
        for (int w = 0; w < 3; w++) {
            DkSampler s;
            dkSamplerDefaults(&s);
            s.minFilter = s.magFilter = f ? DkFilter_Linear : DkFilter_Nearest;
            DkWrapMode wm = w == 0 ? DkWrapMode_ClampToEdge : w == 1 ? DkWrapMode_Repeat : DkWrapMode_MirroredRepeat;
            s.wrapMode[0] = s.wrapMode[1] = s.wrapMode[2] = wm;
            dkSamplerDescriptorInitialize(&sd[f * 3 + w], &s);
        }
    for (int f = 0; f < 2; f++)
        for (int w = 0; w < 3; w++) {
            DkSampler s;
            dkSamplerDefaults(&s);
            s.minFilter = s.magFilter = f ? DkFilter_Linear : DkFilter_Nearest;
            s.mipFilter = f ? DkMipFilter_Linear : DkMipFilter_Nearest;
            s.maxAnisotropy = f ? 4.0f : 1.0f;
            s.wrapMode[0] = s.wrapMode[1] = s.wrapMode[2] = w == 0 ? DkWrapMode_ClampToEdge : w == 1 ? DkWrapMode_Repeat : DkWrapMode_MirroredRepeat;
            dkSamplerDescriptorInitialize(&sd[kMipSamplers + f * 3 + w], &s);
        }
    {
        DkSampler s;  // shadow maps: depth comparison (1 = the reference is nearer), 2 x 2 filtered
        dkSamplerDefaults(&s);
        s.minFilter = s.magFilter = DkFilter_Linear;
        s.wrapMode[0] = s.wrapMode[1] = s.wrapMode[2] = DkWrapMode_ClampToEdge;
        s.compareEnable = true;
        s.compareOp = DkCompareOp_Lequal;
        dkSamplerDescriptorInitialize(&sd[kShadowSampler], &s);
    }
    {
        DkSampler s;
        dkSamplerDefaults(&s);
        s.minFilter = s.magFilter = DkFilter_Linear;
        s.mipFilter = DkMipFilter_Linear;
        s.wrapMode[0] = s.wrapMode[1] = s.wrapMode[2] = DkWrapMode_ClampToEdge;
        dkSamplerDescriptorInitialize(&sd[kCubeSampler], &s);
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
    for (std::vector<DkMemBlock>& list : g_cmdExtra) {
        for (DkMemBlock b : list) dkMemBlockDestroy(b);
        list.clear();
    }
    if (g_shotMem) dkMemBlockDestroy(g_shotMem);
    for (size_t i = 0; i < g_meshes.size(); i++)
        if (g_meshes[i].mem) dkMemBlockDestroy(g_meshes[i].mem);
    g_meshes.clear();
    for (GrassBuf& b : g_grass)
        if (b.mem) dkMemBlockDestroy(b.mem);
    g_grass.clear();
    for (InstanceBuf& b : g_instBufs)
        if (b.mem) dkMemBlockDestroy(b.mem);
    g_instBufs.clear();
    for (std::vector<DkMemBlock>& list : g_grassRetired) {
        for (DkMemBlock b : list) dkMemBlockDestroy(b);
        list.clear();
    }
    dkMemBlockDestroy(g_ubo3dMem);
    dkMemBlockDestroy(g_meshShaderUbo);
    if (g_instMem) dkMemBlockDestroy(g_instMem);
    g_instMem = nullptr;
    for (MeshShader& s : g_meshShaders) dkMemBlockDestroy(s.mem);
    g_meshShaders.clear();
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

TextureId createTexture(int w, int h, const void* rgba, bool premultiplied, Filter f, Wrap wrap, int levels) {
    if (w <= 0 || h <= 0) return 0;
    int full = 1;
    while ((w > h ? w : h) >> full) full++;
    levels = levels < 1 || !rgba ? 1 : levels > full ? full : levels;
    TextureId id = allocId();
    if (!id) return 0;
    Tex& t = g_tex[id - 1];
    t = Tex();
    DkImageLayout layout;
    layoutFor(&layout, w, h, DkImageFormat_RGBA8_Unorm, 0, levels);
    if (!makeImage(&t.image, &t.mem, layout)) return 0;
    t.used = true;
    t.rgba8 = true;
    t.levels = (uint8_t)levels;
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

TextureId createHalfTexture(int w, int h, const void* rgba16f, Filter f, Wrap wrap) {
    if (w <= 0 || h <= 0) return 0;
    TextureId id = allocId();
    if (!id) return 0;
    Tex& t = g_tex[id - 1];
    t = Tex();
    DkImageLayout layout;
    layoutFor(&layout, w, h, DkImageFormat_RGBA16_Float, 0);
    if (!makeImage(&t.image, &t.mem, layout)) return 0;
    t.used = t.half = true;
    t.texelBytes = 8;
    t.w = w;
    t.h = h;
    t.filter = f;
    t.wrap = wrap;
    t.bytes = (uint32_t)dkImageLayoutGetSize(&layout);
    g_texBytes += t.bytes;
    if (rgba16f) upload(t, rgba16f);
    markDescriptor(id);
    return id;
}

void updateTexture(TextureId id, const void* rgba) {
    if (id == 0 || id > g_tex.size() || !g_tex[id - 1].used || g_tex[id - 1].cube || !rgba) return;
    upload(g_tex[id - 1], rgba);
}

size_t cubeTextureBytes(int size, int levels, Format format) {
    size_t n = 0;
    for (int l = 0; l < levels; l++) {
        const size_t s = (size_t)(size >> l > 0 ? size >> l : 1);
        n += s * s * 6 * (format == Format::RGBA16F ? 8 : 4);
    }
    return n;
}

static void uploadCube(Tex& t, const void* data) {
    const size_t bytes = cubeTextureBytes(t.w, t.levels, t.texelBytes == 8 ? Format::RGBA16F : Format::RGBA8);
    DkMemBlock staging = makeBlock((uint32_t)bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    if (!staging) return;
    memcpy(dkMemBlockGetCpuAddr(staging), data, bytes);
    runNow([&](DkCmdBuf cb) {
        DkGpuAddr at = dkMemBlockGetGpuAddr(staging);
        for (int l = 0; l < t.levels; l++) {
            const uint32_t s = (uint32_t)(t.w >> l > 0 ? t.w >> l : 1);
            DkImageView view;
            dkImageViewDefaults(&view, &t.image);
            view.type = DkImageType_2DArray;
            view.mipLevelOffset = (uint8_t)l;
            for (uint32_t f = 0; f < 6; f++) {
                DkCopyBuf src = {at, 0, 0};
                DkImageRect rect = {0, 0, f, s, s, 1};
                dkCmdBufCopyBufferToImage(cb, &src, &view, &rect, 0);
                at += (DkGpuAddr)s * s * t.texelBytes;
            }
        }
    });
    dkMemBlockDestroy(staging);
}

TextureId createCubeTexture(int size, int levels, Format format, bool srgb, const void* data) {
    if (size <= 0 || !data) return 0;
    int full = 1;
    while (size >> full) full++;
    levels = levels < 1 ? 1 : levels > full ? full : levels;
    TextureId id = allocId();
    if (!id) return 0;
    Tex& t = g_tex[id - 1];
    t = Tex();
    DkImageLayoutMaker m;
    dkImageLayoutMakerDefaults(&m, g_dev);
    m.type = DkImageType_Cubemap;
    m.format = format == Format::RGBA16F ? DkImageFormat_RGBA16_Float : srgb ? DkImageFormat_RGBA8_Unorm_sRGB : DkImageFormat_RGBA8_Unorm;
    m.dimensions[0] = m.dimensions[1] = (uint32_t)size;
    m.mipLevels = (uint32_t)levels;
    if (size <= 8) m.flags |= DkImageFlags_CustomTileSize, m.tileSize = DkTileSize_OneGob;  // (layoutFor)
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &m);
    if (!makeImage(&t.image, &t.mem, layout)) return 0;
    t.used = true;
    t.cube = true;
    t.w = t.h = size;
    t.levels = (uint8_t)levels;
    t.texelBytes = format == Format::RGBA16F ? 8 : 4;
    t.bytes = (uint32_t)dkImageLayoutGetSize(&layout);
    g_texBytes += t.bytes;
    uploadCube(t, data);
    markDescriptor(id);
    return id;
}

void updateCubeTexture(TextureId id, const void* data) {
    if (!isCubeTexture(id) || !data) return;
    uploadCube(g_tex[id - 1], data);
}

bool isCubeTexture(TextureId id) { return id && id <= g_tex.size() && g_tex[id - 1].used && g_tex[id - 1].cube; }

void setSampler(TextureId id, Filter f, Wrap wrap) {
    if (id == 0 || id > g_tex.size()) return;
    if (g_inFrame && g_state.tex == id) flush();
    g_tex[id - 1].filter = f;
    g_tex[id - 1].wrap = wrap;
    if (g_bound.tex == id) g_boundValid = false;
}

static TextureId makeRenderTexture(int w, int h, Filter f, Format format, bool depthStencil) {
    if (w <= 0 || h <= 0) return 0;
    TextureId id = allocId();
    if (!id) return 0;
    Tex& t = g_tex[id - 1];
    t = Tex();
    DkImageLayout layout;
    layoutFor(&layout, w, h, format == Format::RGBA16F ? DkImageFormat_RGBA16_Float : format == Format::RGBA8_sRGB ? DkImageFormat_RGBA8_Unorm_sRGB : DkImageFormat_RGBA8_Unorm, DkImageFlags_UsageRender);
    if (!makeImage(&t.image, &t.mem, layout)) return 0;
    t.bytes = (uint32_t)dkImageLayoutGetSize(&layout);
    if (depthStencil) {
        DkImageLayout dsLayout;
        layoutFor(&dsLayout, w, h, DkImageFormat_Z24S8, DkImageFlags_UsageRender);
        makeImage(&t.ds, &t.dsMem, dsLayout);
        t.bytes += (uint32_t)dkImageLayoutGetSize(&dsLayout);
    }
    t.used = true;
    t.render = true;
    t.rgba8 = format == Format::RGBA8;
    t.half = format == Format::RGBA16F;
    t.linear = format != Format::RGBA8;
    t.w = w;
    t.h = h;
    t.premultiplied = true;
    t.filter = f;
    g_texBytes += t.bytes;
    markDescriptor(id);
    return id;
}

// what the frame recorded so far goes to the GPU; recording continues (the state stays in the queue)
static void submitPartial() {
    flush();
    if (DkCmdList list = dkCmdBufFinishList(g_cmd)) dkQueueSubmitCommands(g_queue, list);
}

bool isHalfTexture(TextureId t) { return t && t <= g_tex.size() && g_tex[t - 1].half; }
bool isLinearTexture(TextureId t) { return t && t <= g_tex.size() && (g_tex[t - 1].half || g_tex[t - 1].linear); }

// the raw texels of a rectangle (4 or 8 bytes each), valid until the next call; null = refused
static const void* readRaw(TextureId id, int x, int y, int w, int h, bool& half) {
    if (id > g_tex.size() || (id && (!g_tex[id - 1].used || g_tex[id - 1].cube || g_tex[id - 1].depth))) return nullptr;
    const int tw = id ? g_tex[id - 1].w : g_cfg.width, th = id ? g_tex[id - 1].h : g_cfg.height;
    if (x < 0 || y < 0 || w <= 0 || h <= 0 || x + w > tw || y + h > th) return nullptr;
    half = id && g_tex[id - 1].half;
    static DkMemBlock mem = nullptr, cmdMem = nullptr;
    static DkCmdBuf cmd = nullptr;
    static uint32_t size = 0;
    const uint32_t bytes = (uint32_t)w * (uint32_t)h * (half ? 8u : 4u);
    if (bytes > size) {
        if (mem) dkMemBlockDestroy(mem);
        mem = makeBlock(bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
        size = mem ? bytes : 0;
        if (!mem) return nullptr;
    }
    if (!cmd) {
        cmdMem = makeBlock(DK_MEMBLOCK_ALIGNMENT, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
        DkCmdBufMaker m;
        dkCmdBufMakerDefaults(&m, g_dev);
        cmd = dkCmdBufCreate(&m);
    }
    if (g_inFrame) submitPartial();
    dkQueueWaitIdle(g_queue);  // (also: the previous list of `cmd` is done)
    dkCmdBufClear(cmd);
    dkCmdBufAddMemory(cmd, cmdMem, 0, DK_MEMBLOCK_ALIGNMENT);
    dkCmdBufBarrier(cmd, DkBarrier_Full, 0);
    DkImageView view;
    dkImageViewDefaults(&view, id ? &g_tex[id - 1].image : &g_fb[g_fbSlot]);
    DkImageRect rect = {(uint32_t)x, (uint32_t)y, 0, (uint32_t)w, (uint32_t)h, 1};
    DkCopyBuf dst = {dkMemBlockGetGpuAddr(mem), 0, 0};
    dkCmdBufCopyImageToBuffer(cmd, &view, &rect, &dst, 0);
    dkQueueSubmitCommands(g_queue, dkCmdBufFinishList(cmd));
    dkQueueWaitIdle(g_queue);
    return dkMemBlockGetCpuAddr(mem);
}

bool readTextureFloat(TextureId id, int x, int y, int w, int h, float* out) {
    bool half = false;
    const void* src = readRaw(id, x, y, w, h, half);
    if (!src) return false;
    const size_t n = (size_t)w * h * 4;
    for (size_t i = 0; i < n; i++) {
        if (!half) {
            out[i] = ((const uint8_t*)src)[i] / 255.0f;
            continue;
        }
        const uint32_t b = ((const uint16_t*)src)[i], e = b >> 10 & 31, m = b & 1023;
        const float v = e == 0 ? (float)m / 16777216.0f : e == 31 ? (m ? 0.0f : 65504.0f) : ldexpf((float)(1024 + m), (int)e - 25);
        out[i] = b & 0x8000 ? -v : v;
    }
    return true;
}

bool readTexture(TextureId id, int x, int y, int w, int h, void* out) {
    bool half = false;
    const void* src = readRaw(id, x, y, w, h, half);
    if (!src) return false;
    if (!half) {
        memcpy(out, src, (size_t)w * h * 4);
        return true;
    }
    static std::vector<uint8_t> lut;  // half float bits -> sRGB byte
    if (lut.empty()) {
        lut.resize(65536);
        for (uint32_t b = 0; b < 65536; b++) {
            const uint32_t e = b >> 10 & 31, m = b & 1023;
            float v = e == 0 ? (float)m / 16777216.0f : e == 31 ? (m ? 0.0f : 1.0f) : ldexpf((float)(1024 + m), (int)e - 25);
            if (b & 0x8000) v = 0;
            v = v > 1 ? 1 : v;
            lut[b] = (uint8_t)((v <= 0.0031308f ? v * 12.92f : 1.055f * powf(v, 1 / 2.4f) - 0.055f) * 255.0f + 0.5f);
        }
    }
    const uint16_t* s = (const uint16_t*)src;
    uint8_t* o = (uint8_t*)out;
    for (size_t i = 0; i < (size_t)w * h; i++, s += 4, o += 4) {
        for (int c = 0; c < 3; c++) o[c] = lut[s[c]];
        const uint32_t e = s[3] >> 10 & 31;  // alpha is linear
        const float a = s[3] & 0x8000 ? 0 : e == 0 ? 0 : e >= 15 ? 1 : ldexpf((float)(1024 + (s[3] & 1023)), (int)e - 25);
        o[3] = (uint8_t)(a * 255.0f + 0.5f);
    }
    return true;
}

bool copyTexture(TextureId from, TextureId to) {
    if (!g_inFrame || !to || to > g_tex.size() || from > g_tex.size() || from == to) return false;
    const Tex& d = g_tex[to - 1];
    const int w = from ? g_tex[from - 1].w : g_cfg.width, h = from ? g_tex[from - 1].h : g_cfg.height;
    if (!d.used || d.w != w || d.h != h || d.half != (from && g_tex[from - 1].half)) return false;
    flush();
    dkCmdBufBarrier(g_cmd, DkBarrier_Fragments, 0);
    DkImageView a, b;
    dkImageViewDefaults(&a, from ? &g_tex[from - 1].image : &g_fb[g_fbSlot]);
    dkImageViewDefaults(&b, &d.image);
    DkImageRect rect = {0, 0, 0, (uint32_t)w, (uint32_t)h, 1};
    dkCmdBufCopyImage(g_cmd, &a, &rect, &b, &rect, 0);
    dkCmdBufBarrier(g_cmd, DkBarrier_Full, DkInvalidateFlags_Image);
    return true;
}

TextureId createRenderTexture(int w, int h, Filter f, Format format) { return makeRenderTexture(w, h, f, format, true); }

void destroyTexture(TextureId id) {
    if (id == 0 || id > g_tex.size() || !g_tex[id - 1].used) return;
    // the GPU may still read it, and so may what this frame recorded: submit and wait (destruction is rare: scene changes)
    if (g_inFrame) submitPartial();
    dkQueueWaitIdle(g_queue);
    Tex& t = g_tex[id - 1];
    if (t.depthView) g_tex[t.depthView - 1] = Tex();  // owns no memory
    if (t.mem) dkMemBlockDestroy(t.mem);
    if (t.dsMem) dkMemBlockDestroy(t.dsMem);
    g_texBytes -= t.bytes;
    t = Tex();
    if (g_bound.tex == id) g_boundValid = false;
}

int textureWidth(TextureId id) { return id && id <= g_tex.size() ? g_tex[id - 1].w : 0; }
int textureHeight(TextureId id) { return id && id <= g_tex.size() ? g_tex[id - 1].h : 0; }
size_t textureBytes() { return g_texBytes; }

void setSwapInterval(int vblanks) {
    static int current = 1;
    if (vblanks < 1) vblanks = 1;
    if (!g_swap || vblanks == current) return;
    dkSwapchainSetSwapInterval(g_swap, (uint32_t)vblanks);
    current = vblanks;
}

void beginFrame() {
    dropUnusedHistories();
    dropMsImages();
    g_ring = (int)(g_frame % kFrames);
    double t0 = platform::nowMs();
    if (g_fenceUsed[g_ring]) dkFenceWait(&g_fences[g_ring], -1);
    for (DkMemBlock b : g_grassRetired[g_ring]) dkMemBlockDestroy(b);
    g_grassRetired[g_ring].clear();
    g_stats = Stats();
    g_stats.gpuWaitMs = (float)(platform::nowMs() - t0);
    uint8_t* cpu = (uint8_t*)dkMemBlockGetCpuAddr(g_dynMem) + (size_t)g_ring * g_slice;
    DkGpuAddr gpu = dkMemBlockGetGpuAddr(g_dynMem) + (DkGpuAddr)g_ring * g_slice;
    uint32_t cmdBytes = alignUp(g_cfg.commandBytes, 256), vtxBytes = alignUp(g_cfg.vertexBytes, 256);
    dkCmdBufClear(g_cmd);
    dkCmdBufAddMemory(g_cmd, g_dynMem, (uint32_t)g_ring * g_slice, cmdBytes);
    g_cmdExtraUsed[g_ring] = 0;
    g_vtx = (Vertex*)(cpu + cmdBytes);
    g_idx = (uint16_t*)(cpu + cmdBytes + vtxBytes);
    g_vtxUsed = g_idxUsed = g_batchVertex = g_batchIndex = 0;
    g_instUsed = 0;
    g_instRuns.clear();
    g_boundValid = false;
    g_curShader = 0;
    g_fragMode = g_fragCutoff = -1;
    g_inFrame = true;

    g_fbSlot = dkQueueAcquireImage(g_queue, g_swap);

    dkCmdBufBindImageDescriptorSet(g_cmd, dkMemBlockGetGpuAddr(g_descMem), kImageDescriptors);
    dkCmdBufBindSamplerDescriptorSet(g_cmd, dkMemBlockGetGpuAddr(g_descMem) + kImageDescriptors * sizeof(DkImageDescriptor), kSamplers);
    if (g_frame == 0) dkCmdBufBarrier(g_cmd, DkBarrier_None, DkInvalidateFlags_Descriptors);  // samplers written by the CPU
    writeDescriptors();

    g_streamGpu = gpu + cmdBytes;
    g_streamVtxBytes = vtxBytes;
    bind2D();
    g_stencil = StencilMode::Off;
    g_stencilRef = 0;
}

void beginTarget(TextureId target, int w, int h, const float view[4]) {
    if (g_in3D) end3D();
    if (g_inShadow) endShadowPass();
    flush();
    DkImageView color, ds;
    g_target = 0;
    if (target && target <= g_tex.size() && g_tex[target - 1].render) {
        g_target = target;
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
    float data[8] = {2.0f / vw, -2.0f / vh, -1.0f - 2.0f * view[0] / vw, 1.0f + 2.0f * view[1] / vh, (float)w, (float)h, 0, 0};
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_uboMem), kUboSize, 0, sizeof data, data);
    g_stencil = StencilMode::Off;
    bindStencil();
    g_boundValid = false;
}

static void bindMultisample(int samples) {
    DkMultisampleState ms;
    dkMultisampleStateDefaults(&ms);
    ms.mode = ms.rasterizerMode = samples >= 8 ? DkMsMode_8x : samples >= 4 ? DkMsMode_4x : samples >= 2 ? DkMsMode_2x : DkMsMode_1x;
    dkMultisampleStateSetLocations(&ms, nullptr, 0);
    dkCmdBufBindMultisampleState(g_cmd, &ms);
}

bool beginMultisample(TextureId target, int w, int h, const float view[4], int samples) {
    beginTarget(target, w, h, view);
    samples = samples >= 8 ? 8 : samples >= 4 ? 4 : samples >= 2 ? 2 : 0;
    if (!samples) return false;
    const Tex* t = g_target ? &g_tex[g_target - 1] : nullptr;
    if (t ? (t->w != w || t->h != h || !t->dsMem) : (w != g_cfg.width || h != g_cfg.height)) return false;
    const DkImageFormat format = !t ? DkImageFormat_RGBA8_Unorm : t->half ? DkImageFormat_RGBA16_Float : t->linear ? DkImageFormat_RGBA8_Unorm_sRGB : DkImageFormat_RGBA8_Unorm;
    int at = -1;
    for (size_t i = 0; i < g_msImages.size(); i++) {
        const MsImage& m = g_msImages[i];
        if (m.w == w && m.h == h && m.samples == samples && m.format == format) at = (int)i;
    }
    if (at < 0) {
        MsImage m;
        m.w = w, m.h = h, m.samples = samples, m.format = format;
        m.color = allocId();
        if (!m.color) return false;
        {
            Tex& c = g_tex[m.color - 1];
            c = Tex();
            auto make = [&](DkImage* image, DkMemBlock* mem, DkImageFormat fmt) {
                DkImageLayoutMaker mk;
                dkImageLayoutMakerDefaults(&mk, g_dev);
                mk.type = DkImageType_2DMS;
                mk.flags = DkImageFlags_UsageRender | DkImageFlags_HwCompression;
                mk.format = fmt;
                mk.msMode = samples == 8 ? DkMsMode_8x : samples == 4 ? DkMsMode_4x : DkMsMode_2x;
                mk.dimensions[0] = (uint32_t)w, mk.dimensions[1] = (uint32_t)h;
                DkImageLayout layout;
                dkImageLayoutInitialize(&layout, &mk);
                c.bytes += (uint32_t)dkImageLayoutGetSize(&layout);
                return makeImage(image, mem, layout);
            };
            c.used = true;
            if (!make(&c.image, &c.mem, format) || !make(&c.ds, &c.dsMem, DkImageFormat_Z24S8)) {
                if (c.mem) dkMemBlockDestroy(c.mem);
                c = Tex();
                return false;
            }
            c.w = w, c.h = h;
            c.filter = Filter::Nearest;
            g_texBytes += c.bytes;
        }
        m.depth = allocId();
        if (!m.depth) {
            destroyTexture(m.color);
            return false;
        }
        Tex& d = g_tex[m.depth - 1];
        d = Tex();
        d.used = d.alias = d.depth = true;
        d.image = g_tex[m.color - 1].ds;
        d.w = w, d.h = h;
        d.filter = Filter::Nearest;
        g_tex[m.color - 1].depthView = m.depth;
        markDescriptor(m.color);
        markDescriptor(m.depth);
        g_msImages.push_back(m);
        at = (int)g_msImages.size() - 1;
    }
    g_msImages[(size_t)at].lastFrame = g_frame;
    g_msActive = at;
    g_msTarget = target;
    memcpy(g_msView, view, sizeof g_msView);
    DkImageView color, ds;
    dkImageViewDefaults(&color, &g_tex[g_msImages[(size_t)at].color - 1].image);
    dkImageViewDefaults(&ds, &g_tex[g_msImages[(size_t)at].color - 1].ds);
    dkCmdBufBindRenderTarget(g_cmd, &color, &ds);
    g_targetHasStencil = true;
    bindMultisample(samples);
    return true;
}

void clear(float r, float g, float b, float a, bool stencil) {
    flush();
    fullScissor();
    dkCmdBufClearColorFloat(g_cmd, 0, DkColorMask_RGBA, r, g, b, a);
    if (stencil && g_targetHasStencil) dkCmdBufClearDepthStencil(g_cmd, true, 1.0f, 0xFF, 0);
}

void clearDepth() {
    flush();
    fullScissor();
    if (g_targetHasStencil) dkCmdBufClearDepthStencil(g_cmd, true, 1.0f, 0xFF, 0);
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

SpriteShaderId createSpriteShader(const void* code, uint32_t size) {
    if (!g_dev || !code || size < 64) return 0;
    SpriteShader sh;
    sh.mem = makeBlock(alignUp(size + DK_SHADER_CODE_UNUSABLE_SIZE, DK_MEMBLOCK_ALIGNMENT), DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code);
    if (!sh.mem) return 0;
    memcpy(dkMemBlockGetCpuAddr(sh.mem), code, size);
    DkShaderMaker m;
    dkShaderMakerDefaults(&m, sh.mem, 0);
    dkShaderInitialize(&sh.shader, &m);
    if (!dkShaderIsValid(&sh.shader) || dkShaderGetStage(&sh.shader) != DkStage_Fragment) {
        dkMemBlockDestroy(sh.mem);
        return 0;
    }
    g_spriteShaders.push_back(sh);
    return (SpriteShaderId)g_spriteShaders.size();
}

void setSpriteShader(SpriteShaderId id, const void* data, uint32_t bytes, const TextureId* textures, int textureCount) {
    if (!g_inFrame) return;
    if (!id && !g_curShader) return;
    flush();
    if (!id || id > g_spriteShaders.size()) {
        g_curShader = 0;
        return;
    }
    g_spriteUse.id = id;
    g_spriteUse.bytes = bytes < kSpriteShaderData ? bytes : kSpriteShaderData;
    if (data && g_spriteUse.bytes) memcpy(g_spriteUse.data, data, g_spriteUse.bytes);
    g_spriteUse.textureCount = textureCount < 0 ? 0 : textureCount > 7 ? 7 : textureCount;
    for (int i = 0; i < g_spriteUse.textureCount; i++) g_spriteUse.textures[i] = textures[i];
    if (++g_spriteSerial == 0) g_spriteSerial = 1;
    g_spriteUse.serial = g_spriteSerial;
    g_curShader = g_spriteSerial;
}

void draw(const Vertex* vertices, uint32_t vertexCount, const uint16_t* indices, uint32_t indexCount,
          TextureId texture, Blend blend, uint8_t colorMask) {
    if (!g_inFrame || g_in3D || g_inShadow || vertexCount == 0 || indexCount == 0) return;
    State s{texture, blend, colorMask, g_cutoff, g_curShader};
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

void drawFramed(const VertexFramed* vertices, uint32_t vertexCount, const uint16_t* indices, uint32_t indexCount,
                TextureId texture, Blend blend, uint8_t colorMask) {
    if (!g_inFrame || g_in3D || g_inShadow || !vertices || !indices || vertexCount == 0 || indexCount == 0) return;
    if (!g_curShader || !g_spriteUse.id || g_spriteUse.id > g_spriteShaders.size()) return;  // app programs only
    flush();
    // the 2D stream's space: whole Vertex slots (like drawColored)
    const uint32_t slots = (vertexCount * (uint32_t)sizeof(VertexFramed) + sizeof(Vertex) - 1) / sizeof(Vertex);
    if (g_vtxUsed + slots > g_vtxCap || g_idxUsed + indexCount > g_idxCap) return;  // stream full: dropped
    g_state = State{texture, blend, colorMask, g_cutoff, g_curShader};
    bindState(true);
    DkVtxAttribState attribs[4] = {};
    attribs[0].bufferId = 0; attribs[0].offset = 0; attribs[0].size = DkVtxAttribSize_2x32; attribs[0].type = DkVtxAttribType_Float;
    attribs[1].bufferId = 0; attribs[1].offset = 8; attribs[1].size = DkVtxAttribSize_2x32; attribs[1].type = DkVtxAttribType_Float;
    attribs[2].bufferId = 0; attribs[2].offset = 16; attribs[2].size = DkVtxAttribSize_4x8; attribs[2].type = DkVtxAttribType_Unorm;
    attribs[3].bufferId = 0; attribs[3].offset = 20; attribs[3].size = DkVtxAttribSize_4x32; attribs[3].type = DkVtxAttribType_Float;
    dkCmdBufBindVtxAttribState(g_cmd, attribs, 4);
    DkVtxBufferState vbs = {sizeof(VertexFramed), 0};
    dkCmdBufBindVtxBufferState(g_cmd, &vbs, 1);
    const uint32_t vtxOff = g_vtxUsed * (uint32_t)sizeof(Vertex);
    memcpy(g_vtx + g_vtxUsed, vertices, vertexCount * sizeof(VertexFramed));
    memcpy(g_idx + g_idxUsed, indices, indexCount * sizeof(uint16_t));
    dkCmdBufBindVtxBuffer(g_cmd, 0, g_streamGpu + vtxOff, vertexCount * (uint32_t)sizeof(VertexFramed));
    dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, indexCount, 1, g_idxUsed, 0, 0);
    g_vtxUsed += slots;
    g_idxUsed += indexCount;
    g_batchVertex = g_vtxUsed;
    g_batchIndex = g_idxUsed;
    g_stats.drawCalls++;
    g_stats.vertices += vertexCount;
    g_stats.indices += indexCount;
    // back to the 2D batches' vertex layout (the next batch rebinds its shaders)
    attribs[0] = {}; attribs[1] = {}; attribs[2] = {};
    attribs[0].bufferId = 0; attribs[0].offset = 0; attribs[0].size = DkVtxAttribSize_2x32; attribs[0].type = DkVtxAttribType_Float;
    attribs[1].bufferId = 0; attribs[1].offset = 8; attribs[1].size = DkVtxAttribSize_2x32; attribs[1].type = DkVtxAttribType_Float;
    attribs[2].bufferId = 0; attribs[2].offset = 16; attribs[2].size = DkVtxAttribSize_4x8; attribs[2].type = DkVtxAttribType_Unorm;
    dkCmdBufBindVtxAttribState(g_cmd, attribs, 3);
    vbs = {sizeof(Vertex), 0};
    dkCmdBufBindVtxBufferState(g_cmd, &vbs, 1);
    dkCmdBufBindVtxBuffer(g_cmd, 0, g_streamGpu, g_streamVtxBytes);
    g_boundValid = false;
}

void endFrame() {
    if (!g_inFrame) return;
    if (g_in3D) end3D();
    if (g_inShadow) endShadowPass();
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

// ================================================================ 3D (gfx3d.h)

namespace {

void mul4(const float* a, const float* b, float* out) {  // out = a * b (column-major)
    float r[16];
    for (int c = 0; c < 4; c++)
        for (int k = 0; k < 4; k++)
            r[c * 4 + k] = a[k] * b[c * 4] + a[4 + k] * b[c * 4 + 1] + a[8 + k] * b[c * 4 + 2] + a[12 + k] * b[c * 4 + 3];
    memcpy(out, r, sizeof r);
}

bool invert4(const float* m, float* out) {
    float inv[16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (det == 0) return false;
    det = 1.0f / det;
    for (int i = 0; i < 16; i++) out[i] = inv[i] * det;
    return true;
}

// std140 layouts of mesh_vsh.glsl / mesh_fsh.glsl / sky_fsh.glsl
struct FrameUbo {
    float viewProj[16], invViewProj[16];
    float cameraPos[4], cameraDir[4], ambientSky[4], ambientGround[4], fogColor[4], fogParams[4];
    float outParams[4], colorFilter[4], vignetteColor[4], viewportInfo[4];
    float skyTop[4], skyHorizon[4], skyGround[4], counts[4];
    float lights[kMaxLights3D][16];
    float shadowMatrix[kMaxShadowCascades3D][16], shadowParams[4], shadowParams2[4];
    float cascadeRect[kMaxShadowCascades3D][4], cascadeBias[kMaxShadowCascades3D][4];
    float view[16], projection[16];
    float localShadowInfo[4];
    float tileMatrix[kMaxShadowTiles3D][16], tileRect[kMaxShadowTiles3D][4], tileParams[kMaxShadowTiles3D][4];
    float probeMin[kMaxProbes3D][4], probeMax[kMaxProbes3D][4], probePos[kMaxProbes3D][4];
};
static_assert(sizeof(FrameUbo) <= kFrameUboSize, "Frame UBO");
struct DrawUbo {
    float model[16];
    float normal[12];
    float color[4], emission[4], surface[4], uvTransform[4], extra[4];
    float maps[4];   // normal scale, normal map bound, metallic map (0 none, 1 glTF, 2 Unity), emission map bound
    float maps2[4];  // occlusion strength, occlusion channel (0 R, 1 G), occlusion map bound
    // grass_vsh (drawGrass): wind / tint; meshes: aux0 = the lightmap's uv1 transform (maps2[3] = lightmap bound)
    float aux0[4], aux1[4];
    float probe[4];  // reflection probes: first, second (-1 = the sky), weight of the first (x < 0 = none)
    float sh[9][4];  // light probe: rgb; sh[0].w = intensity (0 = none: the rest isn't written)
};
struct PostUbo {
    float texel[4], bloomParams[4], bloomTint[4];
    float outParams[4], colorFilter[4], vignetteColor[4], viewportInfo[4];
    float exposureParams[4];  // key log2, compensation, min, max (adapt) | center weight, aspect (luminance)
    float exposureAdapt[4];   // dt, speed dark -> light, light -> dark, history valid
    float exposureOn[4];      // x = 1: multiply by exp2(exposure texture)
    float invViewProj[16], prevViewProj[16];
    float fog[4];             // density, base height, ln 2 / falloff, max distance
    float fog2[4];            // anisotropy, light intensity, steps, frame
    float fogAlbedo[4];       // w = shadow strength
    float fogAmbient[4];      // w = shadow cascades (0 = no shadow map)
    float fogLight[4];        // towards the light
    float fogLightColor[4];   // w = history valid
    float fogTexel[4];        // 1 / size, size of the fog image
    float zParams[4];         // projection [10], [14], 1 = orthographic
    float grade[4];           // LUT on, LUT size, time, target height
    float chroma[4];          // chromatic aberration intensity
    float distortion[4];      // URP _Distortion
    float distortionCenter[4];
    float grain[4];           // intensity, response, cell size
    float viewProj[16];       // world -> clip (SSAO)
    float ssao[4];            // intensity, radius, samples, falloff distance
    float ssaoTexel[4];       // 1 / depth size, AO image size
    float dof[4];             // Gaussian: start, end, max radius | Bokeh: focus distance, max CoC, max radius, 1 / aspect
    float dofDir[4];          // Gaussian blur step (uv), high quality
    float bokeh[4];           // blades, rotation (rad), curvature
    float motion[4];          // intensity, clamp, samples
    float panini[4];          // view extents, distance, crop scale
    float probeInfo[4];       // probe passes: target level
    float shadowMatrix[kMaxShadowCascades3D][16], cascadeRect[kMaxShadowCascades3D][4], cascadeBias[4];  // fog: the shadow map's cascades
};
static_assert(sizeof(PostUbo) <= kPostUboSize, "Post UBO");
struct ImageUbo {  // image_fsh.glsl Image (pushed into the post block)
    float viewProj[16], invViewProj[16], prevViewProj[16];
    float size[4], zParams[4], p[7][4];
};
static_assert(sizeof(ImageUbo) <= kPostUboSize, "Image UBO");
static_assert(sizeof(DrawUbo) <= kDrawUboSize, "Draw UBO");

void set3(float* d, const float* s, float w) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = w; }

void bindTex3D(uint32_t slot, TextureId id, bool repeat = false) {
    if (!id || id > g_tex.size() || !g_tex[id - 1].used) id = g_white;
    const Tex& t = g_tex[id - 1];
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, slot, dkMakeTextureHandle(id, samplerOf(t, repeat)));
}

// tree billboards: instance attributes only (root; width, height, angle; tint), the corners come from gl_VertexID
void bindTreeAttribs(bool color) {
    DkVtxAttribState a[3] = {};
    a[0].offset = 0; a[0].size = DkVtxAttribSize_3x32; a[0].type = DkVtxAttribType_Float;
    a[1].offset = 12; a[1].size = DkVtxAttribSize_4x32; a[1].type = DkVtxAttribType_Float;
    a[2].offset = 40; a[2].size = DkVtxAttribSize_4x8; a[2].type = DkVtxAttribType_Unorm;
    dkCmdBufBindVtxAttribState(g_cmd, a, color ? 3 : 2);
    DkVtxBufferState vbs = {(uint32_t)sizeof(GrassInstance3D), 1};
    dkCmdBufBindVtxBufferState(g_cmd, &vbs, 1);
}

void bindMeshShaders(int pipe, MeshShaderId program = 0) {
    const MeshShader* app = (!pipe || pipe == 2) && program && program <= g_meshShaders.size() ? &g_meshShaders[program - 1] : nullptr;
    DkShader const* shaders[] = {app ? (pipe ? &app->ivsh : &app->vsh) : pipe == 4 ? &g_treeVsh : pipe == 3 ? &g_grassVsh : pipe == 2 ? &g_meshiVsh : pipe ? &g_meshcVsh : &g_meshVsh, app ? &app->fsh : &g_meshFsh};
    dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
    DkVtxAttribState attribs[10] = {};
    if (pipe == 4) {
        bindTreeAttribs(true);
        return;
    }
    if (pipe == 3) {
        attribs[0].bufferId = 0; attribs[0].offset = 0; attribs[0].size = DkVtxAttribSize_3x32; attribs[0].type = DkVtxAttribType_Float;
        attribs[1].bufferId = 0; attribs[1].offset = 12; attribs[1].size = DkVtxAttribSize_3x32; attribs[1].type = DkVtxAttribType_Float;
        attribs[2].bufferId = 0; attribs[2].offset = 24; attribs[2].size = DkVtxAttribSize_2x32; attribs[2].type = DkVtxAttribType_Float;
        attribs[3].bufferId = 1; attribs[3].offset = 0; attribs[3].size = DkVtxAttribSize_3x32; attribs[3].type = DkVtxAttribType_Float;
        attribs[4].bufferId = 1; attribs[4].offset = 12; attribs[4].size = DkVtxAttribSize_4x32; attribs[4].type = DkVtxAttribType_Float;
        attribs[5].bufferId = 1; attribs[5].offset = 28; attribs[5].size = DkVtxAttribSize_3x32; attribs[5].type = DkVtxAttribType_Float;
        attribs[6].bufferId = 1; attribs[6].offset = 40; attribs[6].size = DkVtxAttribSize_4x8; attribs[6].type = DkVtxAttribType_Unorm;
        dkCmdBufBindVtxAttribState(g_cmd, attribs, 7);
        DkVtxBufferState vbs[2] = {{(uint32_t)sizeof(Vertex3D), 0}, {(uint32_t)sizeof(GrassInstance3D), 1}};
        dkCmdBufBindVtxBufferState(g_cmd, vbs, 2);
        return;
    }
    if (pipe == 2) {
        attribs[0].bufferId = 0; attribs[0].offset = 0; attribs[0].size = DkVtxAttribSize_3x32; attribs[0].type = DkVtxAttribType_Float;
        attribs[1].bufferId = 0; attribs[1].offset = 12; attribs[1].size = DkVtxAttribSize_3x32; attribs[1].type = DkVtxAttribType_Float;
        attribs[2].bufferId = 0; attribs[2].offset = 24; attribs[2].size = DkVtxAttribSize_2x32; attribs[2].type = DkVtxAttribType_Float;
        for (int k = 0; k < 5; k++) {  // matrix columns, color
            attribs[3 + k].bufferId = 1; attribs[3 + k].offset = 16 * k; attribs[3 + k].size = DkVtxAttribSize_4x32; attribs[3 + k].type = DkVtxAttribType_Float;
        }
        attribs[8].bufferId = 2; attribs[8].offset = 0; attribs[8].size = DkVtxAttribSize_4x32; attribs[8].type = DkVtxAttribType_Float;
        attribs[9].bufferId = 3; attribs[9].offset = 0; attribs[9].size = DkVtxAttribSize_2x32; attribs[9].type = DkVtxAttribType_Float;
        dkCmdBufBindVtxAttribState(g_cmd, attribs, app ? 10 : 9);
        g_streamStrides = ~0u;
        return;
    }
    if (pipe) {
        attribs[0].bufferId = 0; attribs[0].offset = 0; attribs[0].size = DkVtxAttribSize_3x32; attribs[0].type = DkVtxAttribType_Float;
        attribs[1].bufferId = 0; attribs[1].offset = 12; attribs[1].size = DkVtxAttribSize_2x32; attribs[1].type = DkVtxAttribType_Float;
        attribs[2].bufferId = 0; attribs[2].offset = 20; attribs[2].size = DkVtxAttribSize_4x8; attribs[2].type = DkVtxAttribType_Unorm;
    } else {
        attribs[0].bufferId = 0; attribs[0].offset = 0; attribs[0].size = DkVtxAttribSize_3x32; attribs[0].type = DkVtxAttribType_Float;
        attribs[1].bufferId = 0; attribs[1].offset = 12; attribs[1].size = DkVtxAttribSize_3x32; attribs[1].type = DkVtxAttribType_Float;
        attribs[2].bufferId = 0; attribs[2].offset = 24; attribs[2].size = DkVtxAttribSize_2x32; attribs[2].type = DkVtxAttribType_Float;
        // uv1 and colors: buffers 1 / 2, bound by bindMeshStreams to the mesh's streams or to one constant element
        attribs[3].bufferId = 1; attribs[3].offset = 0; attribs[3].size = DkVtxAttribSize_2x32; attribs[3].type = DkVtxAttribType_Float;
        attribs[4].bufferId = 2; attribs[4].offset = 0; attribs[4].size = DkVtxAttribSize_4x32; attribs[4].type = DkVtxAttribType_Float;
        dkCmdBufBindVtxAttribState(g_cmd, attribs, 5);
        g_streamStrides = ~0u;
        return;
    }
    dkCmdBufBindVtxAttribState(g_cmd, attribs, 3);
    DkVtxBufferState vbs = {(uint32_t)sizeof(VertexColor3D), 0};
    dkCmdBufBindVtxBufferState(g_cmd, &vbs, 1);
}

// a mesh's vertices (buffer 0), uv1 (1; instanced draws: 3, `instances` in 1) and colors (2). A missing stream = one constant
// element read by every vertex (stride 0): uv 0, white
void bindMeshStreams(const Mesh& m, bool colors, DkGpuAddr instances = 0, uint32_t instanceBytes = 0) {
    const DkGpuAddr base = dkMemBlockGetGpuAddr(m.mem), none = dkMemBlockGetGpuAddr(g_ubo3dMem) + kConstVertexAt;
    colors = colors && m.colorOffset;
    const uint32_t strides = (m.uv1Offset ? 1u : 0u) | (colors ? 2u : 0u) | (instances ? 4u : 0u);
    if (strides != g_streamStrides) {
        g_streamStrides = strides;
        const uint32_t uv1 = m.uv1Offset ? 8u : 0u;
        DkVtxBufferState vbs[4] = {{(uint32_t)sizeof(Vertex3D), 0}, {instances ? kInstanceBytes : uv1, instances ? 1u : 0u}, {colors ? 16u : 0u, 0}, {uv1, 0}};
        dkCmdBufBindVtxBufferState(g_cmd, vbs, instances ? 4 : 3);
    }
    dkCmdBufBindVtxBuffer(g_cmd, 0, base + (m.dynamic ? (DkGpuAddr)g_ring * m.vertexBytes : 0), m.vertexBytes);
    if (instances) dkCmdBufBindVtxBuffer(g_cmd, 1, instances, instanceBytes);
    if (m.uv1Offset) dkCmdBufBindVtxBuffer(g_cmd, instances ? 3 : 1, base + m.uv1Offset, m.vertexCount * 8);
    else dkCmdBufBindVtxBuffer(g_cmd, instances ? 3 : 1, none + 16, 16);
    if (colors) dkCmdBufBindVtxBuffer(g_cmd, 2, base + m.colorOffset + (m.dynamic ? (DkGpuAddr)g_ring * m.colorBytes : 0), m.colorBytes);
    else dkCmdBufBindVtxBuffer(g_cmd, 2, none, 16);
}

void bindMeshPipeline() {
    bindMeshShaders(0);
    g_s3 = State3D();
}

}  // namespace

static MeshId makeMesh(const Vertex3D* vertices, uint32_t vertexCount, const uint32_t* indices, uint32_t indexCount, bool dynamic, const float* uv1, const float* colors) {
    if (!g_dev || (!vertices && !dynamic) || !indices || !vertexCount || !indexCount) return 0;
    Mesh m;
    m.vertexCount = vertexCount;
    m.indexCount = indexCount;
    m.dynamic = dynamic;
    m.vertexBytes = alignUp(vertexCount * (uint32_t)sizeof(Vertex3D), 256);
    m.indexOffset = m.vertexBytes * (dynamic ? kFrames : 1);
    if (uv1) m.uv1Offset = alignUp(m.indexOffset + indexCount * 4, 256);
    uint32_t end = uv1 ? m.uv1Offset + vertexCount * 8 : m.indexOffset + indexCount * 4;
    if (colors) {
        m.colorBytes = alignUp(vertexCount * 16, 256);
        m.colorOffset = alignUp(end, 256);
        end = m.colorOffset + m.colorBytes * (dynamic ? kFrames : 1);
    }
    m.bytes = alignUp(end, DK_MEMBLOCK_ALIGNMENT);
    m.mem = makeBlock(m.bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    if (!m.mem) return 0;
    uint8_t* cpu = (uint8_t*)dkMemBlockGetCpuAddr(m.mem);
    for (int k = 0; k < (dynamic ? kFrames : 1); k++) {
        if (vertices) memcpy(cpu + k * m.vertexBytes, vertices, vertexCount * sizeof(Vertex3D));
        else memset(cpu + k * m.vertexBytes, 0, vertexCount * sizeof(Vertex3D));
    }
    memcpy(cpu + m.indexOffset, indices, indexCount * 4);
    if (uv1) memcpy(cpu + m.uv1Offset, uv1, (size_t)vertexCount * 8);
    if (colors)
        for (int k = 0; k < (dynamic ? kFrames : 1); k++) memcpy(cpu + m.colorOffset + k * m.colorBytes, colors, (size_t)vertexCount * 16);
    g_meshBytes += m.bytes;
    for (size_t i = 0; i < g_meshes.size(); i++)
        if (!g_meshes[i].mem) {
            g_meshes[i] = m;
            return (MeshId)(i + 1);
        }
    g_meshes.push_back(m);
    return (MeshId)g_meshes.size();
}

MeshId createMesh(const Vertex3D* vertices, uint32_t vertexCount, const uint32_t* indices, uint32_t indexCount, const float* uv1, const float* colors) {
    return makeMesh(vertices, vertexCount, indices, indexCount, false, uv1, colors);
}

MeshId createDynamicMesh(uint32_t vertexCount, const uint32_t* indices, uint32_t indexCount, const float* uv1, const float* colors) {
    return makeMesh(nullptr, vertexCount, indices, indexCount, true, uv1, colors);
}

void updateMesh(MeshId id, const Vertex3D* vertices, const float* colors) {
    if (!id || id > g_meshes.size() || !g_meshes[id - 1].mem || !vertices) return;
    const Mesh& m = g_meshes[id - 1];
    if (!m.dynamic) return;
    uint8_t* cpu = (uint8_t*)dkMemBlockGetCpuAddr(m.mem) + (size_t)g_ring * m.vertexBytes;
    memcpy(cpu, vertices, m.vertexCount * sizeof(Vertex3D));
    if (colors && m.colorOffset) memcpy((uint8_t*)dkMemBlockGetCpuAddr(m.mem) + m.colorOffset + (size_t)g_ring * m.colorBytes, colors, (size_t)m.vertexCount * 16);
}

void destroyMesh(MeshId id) {
    if (!id || id > g_meshes.size() || !g_meshes[id - 1].mem) return;
    if (g_inFrame) submitPartial();
    dkQueueWaitIdle(g_queue);  // the GPU may still read it (rare: scene changes)
    g_meshBytes -= g_meshes[id - 1].bytes;
    dkMemBlockDestroy(g_meshes[id - 1].mem);
    g_meshes[id - 1] = Mesh();
}

size_t meshBytes() { return g_meshBytes; }

void perspective(float fovY, float aspect, float n, float f, float o[16]) {
    memset(o, 0, 16 * sizeof(float));
    float t = 1.0f / tanf(fovY * 0.5f);
    o[0] = t / (aspect != 0 ? aspect : 1);
    o[5] = t;
    o[10] = f / (n - f);
    o[11] = -1;
    o[14] = n * f / (n - f);
}

void orthographic(float hw, float hh, float n, float f, float o[16]) {
    memset(o, 0, 16 * sizeof(float));
    o[0] = 1.0f / (hw != 0 ? hw : 1);
    o[5] = 1.0f / (hh != 0 ? hh : 1);
    o[10] = 1.0f / (n - f);
    o[14] = n / (n - f);
    o[15] = 1;
}

void begin3D(const View3D& v) {
    if (!g_inFrame || g_in3D) return;
    flush();
    g_in3D = true;
    g_stencil = StencilMode::Off;  // 3D draws bind their own stencil state (Draw3D::stencil); color writes follow it
    FrameUbo u;
    memset(&u, 0, sizeof u);
    mul4(v.projection, v.view, u.viewProj);
    memcpy(u.view, v.view, sizeof u.view);
    memcpy(u.projection, v.projection, sizeof u.projection);
    if (!invert4(u.viewProj, u.invViewProj)) memset(u.invViewProj, 0, sizeof u.invViewProj);
    set3(u.cameraPos, v.cameraPosition, v.orthographic ? 1.0f : 0.0f);
    float fwd[3] = {-v.view[2], -v.view[6], -v.view[10]};  // -(third row of the view rotation)
    float fl = sqrtf(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]);
    if (fl > 0) fwd[0] /= fl, fwd[1] /= fl, fwd[2] /= fl;
    const bool env = v.environment && v.environment <= g_tex.size() && g_tex[v.environment - 1].used;
    const bool envMap = v.environmentMap && v.environmentMap <= g_tex.size() && g_tex[v.environmentMap - 1].used && g_tex[v.environmentMap - 1].render;
    set3(u.cameraDir, fwd, envMap ? (float)g_tex[v.environmentMap - 1].w : 0.0f);
    set3(u.ambientSky, v.ambientSky, v.environmentIntensity);
    set3(u.ambientGround, v.ambientGround, !env ? 0.0f : g_tex[v.environment - 1].half ? 2.0f : 1.0f);
    set3(u.fogColor, v.fogColor, v.fog ? 1.0f : 0.0f);
    u.fogParams[0] = v.fogNear;
    u.fogParams[1] = v.fogFar > v.fogNear ? v.fogFar : v.fogNear + 1e-3f;
    const OutputTransform& o = v.output;
    u.outParams[0] = o.saturation;
    u.outParams[1] = v.hdr ? 2.0f : o.curve ? 1.0f : 0.0f;
    u.outParams[2] = o.vignette * 3.0f;  // URP: intensity x 3
    u.outParams[3] = o.vignetteSmoothness;
    set3(u.colorFilter, o.colorFilter, o.vignetteRounded ? 1.0f : 0.0f);
    set3(u.vignetteColor, o.vignetteColor, g_targetH > 0 ? (float)g_targetW / (float)g_targetH : 1.0f);
    u.viewportInfo[0] = o.vignetteCenter[0];
    u.viewportInfo[1] = 1.0f - o.vignetteCenter[1];  // window y points down
    u.viewportInfo[2] = g_targetW > 0 ? 1.0f / (float)g_targetW : 0;
    u.viewportInfo[3] = g_targetH > 0 ? 1.0f / (float)g_targetH : 0;
    set3(u.skyTop, v.skyTop, 0);
    set3(u.skyHorizon, v.skyHorizon, 0);
    set3(u.skyGround, v.skyGround, 0);
    int n = v.lightCount < 0 ? 0 : v.lightCount > kMaxLights3D ? kMaxLights3D : v.lightCount;
    u.counts[0] = (float)n;
    for (int i = 0; i < n; i++) {
        const Light3D& l = v.lights[i];
        float* L = u.lights[i];
        set3(L, l.position, (float)(int)l.type);
        float d[3] = {l.direction[0], l.direction[1], l.direction[2]};
        float dl = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (dl > 0) d[0] /= dl, d[1] /= dl, d[2] /= dl;
        set3(L + 4, l.color, l.range);
        set3(L + 8, d, cosf(l.spotOuter));
        L[12] = cosf(l.spotInner < l.spotOuter ? l.spotInner : l.spotOuter * 0.999f);
        L[13] = l.decay;
        L[14] = -1;
    }
    // shadow tiles (point / spot lights, directional ones besides View3D::shadow)
    const bool local = v.localShadowMap && v.localShadowMap <= g_tex.size() && g_tex[v.localShadowMap - 1].used && g_tex[v.localShadowMap - 1].depth;
    const int tiles = local ? (v.localShadowTileCount < 0 ? 0 : v.localShadowTileCount > kMaxShadowTiles3D ? kMaxShadowTiles3D : v.localShadowTileCount) : 0;
    u.localShadowInfo[0] = local ? 1.0f / (float)g_tex[v.localShadowMap - 1].w : 0;
    u.localShadowInfo[1] = (float)tiles;
    for (int i = 0; i < tiles; i++) {
        const ShadowTile3D& t = v.localShadowTiles[i];
        memcpy(u.tileMatrix[i], t.matrix, sizeof u.tileMatrix[i]);
        memcpy(u.tileRect[i], t.rect, sizeof u.tileRect[i]);
        u.tileParams[i][0] = t.strength;
        u.tileParams[i][1] = t.normalBias;
        u.tileParams[i][2] = t.depthBias;
        u.tileParams[i][3] = t.soft ? 1.0f : 0.0f;
    }
    for (int i = 0; i < n; i++) {
        const Light3D& l = v.lights[i];
        const int faces = l.type == LightType::Point ? 6 : 1;
        if (l.shadowTile >= 0 && l.shadowTile + faces <= tiles) u.lights[i][14] = (float)l.shadowTile;
    }
    // reflection probes (a draw naming a missing one falls back to the sky)
    g_probeCount = v.probeCount < 0 ? 0 : v.probeCount > kMaxProbes3D ? kMaxProbes3D : v.probeCount;
    for (int i = 0; i < g_probeCount; i++) {
        const Probe3D& p = v.probes[i];
        g_probeMaps[i] = p.map && p.map <= g_tex.size() && g_tex[p.map - 1].used ? p.map : 0;
        set3(u.probeMin[i], p.boxMin, p.boxProjection ? 1.0f : 0.0f);
        set3(u.probeMax[i], p.boxMax, p.intensity);
        set3(u.probePos[i], p.position, g_probeMaps[i] ? (float)g_tex[p.map - 1].w : 0.0f);
    }
    const Shadow3D& sh = v.shadow;
    const bool shadow = sh.map && sh.map <= g_tex.size() && g_tex[sh.map - 1].used && g_tex[sh.map - 1].depth && sh.light >= 0 && sh.light < n;
    u.shadowParams[0] = shadow ? (float)sh.light : -1.0f;
    if (shadow) {
        u.shadowParams[1] = sh.strength;
        u.shadowParams[2] = 1.0f / (float)g_tex[sh.map - 1].w;
        u.shadowParams[3] = 1.0f / (float)g_tex[sh.map - 1].h;
        const int cascades = sh.cascadeCount < 1 ? 1 : sh.cascadeCount > kMaxShadowCascades3D ? kMaxShadowCascades3D : sh.cascadeCount;
        u.shadowParams2[0] = (float)cascades;
        for (int i = 0; i < cascades; i++) {
            const ShadowCascade3D& c = sh.cascades[i];
            memcpy(u.shadowMatrix[i], c.matrix, sizeof c.matrix);
            memcpy(u.cascadeRect[i], c.rect, sizeof c.rect);
            u.cascadeBias[i][0] = c.normalBias;
            u.cascadeBias[i][1] = c.depthBias;
            // filter mode: 0 hard, 1 = 3 x 3, 2 = 16 Vogel taps, < 0 = contact hardening with -mode penumbra texels per unit depth
            u.cascadeBias[i][2] = !sh.soft ? 0.0f : sh.quality >= 2 && c.penumbra > 0 ? -c.penumbra : sh.quality >= 1 ? 2.0f : 1.0f;
        }
    }
    DkGpuAddr ubo = dkMemBlockGetGpuAddr(g_ubo3dMem);
    dkCmdBufPushConstants(g_cmd, ubo, kFrameUboSize, 0, sizeof u, &u);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Vertex, 0, ubo, kFrameUboSize);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Fragment, 0, ubo, kFrameUboSize);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Vertex, 1, ubo + kFrameUboSize, kDrawUboSize);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Fragment, 1, ubo + kFrameUboSize, kDrawUboSize);
    const DkGpuAddr appUbo = dkMemBlockGetGpuAddr(g_meshShaderUbo);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Vertex, 2, appUbo, kMeshShaderData);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Fragment, 2, appUbo, kMeshShaderData);
    bindTex3D(1, env ? v.environment : 0);
    bindTex3D(2, o.curve);
    // slot 3: the shadow map through the compare sampler (unread without a shadow: any depth-less handle will do)
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 3, dkMakeTextureHandle(shadow ? sh.map : g_white, shadow ? kShadowSampler : 0));
    // slot 12 (after the app programs' 4..11): the point / spot shadow atlas
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 4 + kMeshShaderTextures,
                        dkMakeTextureHandle(tiles ? v.localShadowMap : g_white, tiles ? kShadowSampler : 0));
    fullScissor();
    g_boundValid = false;

    if (v.sky) {
        DkShader const* shaders[] = {&g_skyVsh, &g_skyFsh};
        dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
        dkCmdBufBindVtxAttribState(g_cmd, nullptr, 0);
        DkRasterizerState rs;
        dkRasterizerStateDefaults(&rs);
        rs.cullMode = DkFace_None;
        dkCmdBufBindRasterizerState(g_cmd, &rs);
        DkDepthStencilState ds;
        dkDepthStencilStateDefaults(&ds);
        ds.depthTestEnable = 0;
        ds.depthWriteEnable = 0;
        dkCmdBufBindDepthStencilState(g_cmd, &ds);
        bindBlend(Blend::None, 0xF);
        dkCmdBufDraw(g_cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
        g_stats.drawCalls++;
    }
    if (envMap) bindTex3D(1, v.environmentMap);  // the meshes read the filtered map, the sky the panorama
    bindMeshPipeline();
}

// the Draw UBO + the pipeline state of one draw (pipe: bindMeshShaders)
static void prepareDraw(const Draw3D& d, int pipe) {
    const float* M = d.model;
    // normal matrix: cofactors of the upper 3 x 3 (inverse transpose up to the determinant's scale)
    float c[9] = {
        M[5] * M[10] - M[6] * M[9], M[6] * M[8] - M[4] * M[10], M[4] * M[9] - M[5] * M[8],
        M[2] * M[9] - M[1] * M[10], M[0] * M[10] - M[2] * M[8], M[1] * M[8] - M[0] * M[9],
        M[1] * M[6] - M[2] * M[5], M[2] * M[4] - M[0] * M[6], M[0] * M[5] - M[1] * M[4],
    };
    float det = M[0] * c[0] + M[1] * c[1] + M[2] * c[2];
    float sgn = det < 0 ? -1.0f : 1.0f;
    DrawUbo u;
    memcpy(u.model, M, sizeof u.model);
    // column j of the normal matrix = cofactor row j
    for (int j = 0; j < 3; j++) {
        u.normal[j * 4] = c[j * 3] * sgn;
        u.normal[j * 4 + 1] = c[j * 3 + 1] * sgn;
        u.normal[j * 4 + 2] = c[j * 3 + 2] * sgn;
        u.normal[j * 4 + 3] = 0;
    }
    memcpy(u.color, d.color, sizeof u.color);
    set3(u.emission, d.emission, d.unlit ? 1.0f : 0.0f);
    u.surface[0] = d.metallic;
    u.surface[1] = d.roughness;
    u.surface[2] = d.alphaCutoff;
    u.surface[3] = d.texture ? 1.0f : 0.0f;
    memcpy(u.uvTransform, d.uvTransform, sizeof u.uvTransform);
    u.extra[0] = d.receiveShadows ? 1.0f : 0.0f;
    u.extra[1] = u.extra[2] = u.extra[3] = 0;
    memset(u.aux0, 0, sizeof u.aux0);
    memset(u.aux1, 0, sizeof u.aux1);
    if (pipe == 3 && g_grassParams) {
        const Grass3D& g = *g_grassParams;
        u.extra[1] = 1;      // lit like the ground: no back-face flip
        u.extra[2] = 0.85f;  // three's grass keeps 15 % of the specular
        u.extra[3] = g.billboard ? 1.0f : 0.0f;
        u.aux0[0] = g.windSpeed, u.aux0[1] = g.windStrength, u.aux0[2] = g.windAmount, u.aux0[3] = g.distance > 1 ? g.distance : 1;
        set3(u.aux1, g.windTint, g.time);
    }
    if (pipe == 4 && g_treeParams) {
        const Trees3D& t = *g_treeParams;
        u.extra[1] = 2;
        u.extra[2] = 0.75f;  // leaf cards scatter their highlights: a quarter of the specular
        set3(u.uvTransform, t.camera, 0);
        u.aux0[0] = t.radius, u.aux0[1] = t.bottom, u.aux0[2] = t.top, u.aux0[3] = (float)t.views;
        u.aux1[0] = t.start, u.aux1[1] = t.fade, u.aux1[2] = t.distance;
    }
    u.maps[0] = d.normalScale;
    u.maps[1] = d.normalMap ? 1.0f : 0.0f;
    u.maps[2] = d.metallicMap ? (d.metallicLayout ? 2.0f : 1.0f) : 0.0f;
    u.maps[3] = d.emissionMap ? 1.0f : 0.0f;
    u.maps2[0] = d.occlusionStrength;
    u.maps2[1] = d.occlusionChannel ? 1.0f : 0.0f;
    u.maps2[2] = d.occlusionMap ? 1.0f : 0.0f;
    u.maps2[3] = 0;
    if (!pipe || pipe == 2) u.aux1[0] = g_drawUv1 ? 1.0f : 0.0f;
    if (!pipe && d.lightMap) {
        u.maps2[3] = 1;
        memcpy(u.aux0, d.lightMapTransform, sizeof u.aux0);
    }
    const auto probeOk = [](int i) { return i >= 0 && i < g_probeCount && g_probeMaps[i] != 0; };
    const bool probe1 = probeOk(d.probe), probe2 = probe1 && d.probeWeight < 0.999f && probeOk(d.probe2);
    u.probe[0] = probe1 ? (float)d.probe : -1.0f;
    u.probe[1] = probe2 ? (float)d.probe2 : -1.0f;
    u.probe[2] = !probe1 ? 1.0f : d.probeWeight < 0 ? 0.0f : d.probeWeight > 1 ? 1.0f : d.probeWeight;
    u.probe[3] = d.blend == Blend::None ? 1.0f : 0.0f;  // opaque: alpha 1

    uint32_t used = (uint32_t)offsetof(DrawUbo, sh) + 16;
    u.sh[0][3] = 0;
    if (d.lightProbe) {
        for (int i = 0; i < 9; i++) set3(u.sh[i], d.lightProbe + i * 3, 0);
        u.sh[0][3] = d.lightProbeIntensity > 0 ? d.lightProbeIntensity : 1e-6f;
        used = sizeof u;
    }

    // mirrored transforms turn the winding around (the front face changes, not the cull side: gl_FrontFacing stays right)
    const Cull cull = d.cull;
    const bool mirrored = det < 0;
    State3D& s = g_s3;
    if (!s.valid || s.cull != cull || s.mirrored != mirrored) {
        DkRasterizerState rs;
        dkRasterizerStateDefaults(&rs);
        rs.cullMode = cull == Cull::Back ? DkFace_Back : cull == Cull::Front ? DkFace_Front : DkFace_None;
        rs.frontFace = mirrored ? DkFrontFace_CW : DkFrontFace_CCW;
        dkCmdBufBindRasterizerState(g_cmd, &rs);
        s.cull = cull;
        s.mirrored = mirrored;
    }
    const Stencil3D st = g_targetHasStencil && (d.stencilBits || d.stencil == Stencil3D::Off) ? d.stencil : Stencil3D::Off;
    const bool writeMask = d.stencil == Stencil3D::Write;  // no color even without a stencil buffer
    if (!s.valid || s.depthWrite != d.depthWrite || s.depthTest != d.depthTest || s.stencil != st || (st != Stencil3D::Off && s.stencilBits != d.stencilBits)) {
        DkDepthStencilState ds;
        dkDepthStencilStateDefaults(&ds);
        ds.depthTestEnable = d.depthTest;
        ds.depthWriteEnable = d.depthWrite;
        ds.depthCompareOp = DkCompareOp_Lequal;
        ds.stencilTestEnable = st != Stencil3D::Off;
        ds.stencilFrontFailOp = ds.stencilBackFailOp = DkStencilOp_Keep;
        ds.stencilFrontDepthFailOp = ds.stencilBackDepthFailOp = DkStencilOp_Keep;
        ds.stencilFrontPassOp = ds.stencilBackPassOp = st == Stencil3D::Write ? DkStencilOp_Replace : DkStencilOp_Keep;
        ds.stencilFrontCompareOp = ds.stencilBackCompareOp = st == Stencil3D::Write ? DkCompareOp_Always
                                                             : st == Stencil3D::Inside ? DkCompareOp_NotEqual
                                                                                       : DkCompareOp_Equal;
        dkCmdBufBindDepthStencilState(g_cmd, &ds);
        // Write: ref = write mask = the bits; Inside / Outside: (stencil & bits) compared with 0
        if (st == Stencil3D::Write) dkCmdBufSetStencil(g_cmd, DkFace_FrontAndBack, d.stencilBits, d.stencilBits, 0xFF);
        else if (st != Stencil3D::Off) dkCmdBufSetStencil(g_cmd, DkFace_FrontAndBack, 0, 0, d.stencilBits);
        s.depthWrite = d.depthWrite;
        s.depthTest = d.depthTest;
        s.stencil = st;
        s.stencilBits = d.stencilBits;
    }
    if (!s.valid || s.blend != d.blend || s.noColor != writeMask) {
        bindBlend(d.blend, writeMask ? 0 : 0xF);
        s.blend = d.blend;
        s.noColor = writeMask;
    }
    const bool repeat = d.textureRepeat >> 31 != 0;
    if (!s.valid || s.tex != d.texture || s.texRepeat != repeat) {
        bindTex3D(0, d.texture, repeat);
        s.tex = d.texture;
        s.texRepeat = repeat;
    }
    const MeshShaderId program = d.shader && d.shader <= g_meshShaders.size() && (!pipe || (pipe == 2 && g_meshShaders[d.shader - 1].instanced)) ? d.shader : 0;
    // the built-in program's material maps: slots 4..7 (the app programs' slots; they bind their own per draw)
    if (!program && (d.normalMap || d.metallicMap || d.occlusionMap || d.emissionMap)) {
        if (d.normalMap) bindTex3D(4, d.normalMap, repeat);
        if (d.metallicMap) bindTex3D(5, d.metallicMap, repeat);
        if (d.occlusionMap) bindTex3D(6, d.occlusionMap, repeat);
        if (d.emissionMap) bindTex3D(7, d.emissionMap, repeat);
    }
    if (!pipe && d.lightMap) bindTex3D(13, d.lightMap);
    if (probe1) bindTex3D(14, g_probeMaps[d.probe]);
    if (probe2) bindTex3D(15, g_probeMaps[d.probe2]);
    if (s.pipe != pipe || s.program != program) {
        bindMeshShaders(pipe, program);
        s.pipe = pipe;
        s.program = program;
    }
    s.valid = true;
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize, kDrawUboSize, 0, used, &u);
    if (program) {
        // the app program's block and textures (slots 4.., both stages)
        const uint32_t bytes = d.shaderData ? (d.shaderBytes < kMeshShaderData ? d.shaderBytes : kMeshShaderData) : 0;
        if (bytes) dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_meshShaderUbo), kMeshShaderData, 0, alignUp(bytes, 4), d.shaderData);
        const int nt = d.shaderTextures ? (d.shaderTextureCount < 0 ? 0 : d.shaderTextureCount > kMeshShaderTextures ? kMeshShaderTextures : d.shaderTextureCount) : 0;
        for (int i = 0; i < nt; i++) {
            TextureId id = d.shaderTextures[i];
            if (!id || id > g_tex.size() || !g_tex[id - 1].used) id = g_white;
            const Tex& t = g_tex[id - 1];
            const DkResHandle h = dkMakeTextureHandle(d.shaderTextureSrgb >> i & 1 ? id + kSrgbViews : id, samplerOf(t, d.textureRepeat >> i & 1));
            dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 4 + i, h);
            dkCmdBufBindTexture(g_cmd, DkStage_Vertex, 4 + i, h);
        }
    }
}

MeshShaderId createMeshShader(const void* vsh, uint32_t vshSize, const void* fsh, uint32_t fshSize, const void* instVsh, uint32_t instVshSize) {
    if (!g_dev || !vsh || !fsh || vshSize < 64 || fshSize < 64) return 0;
    if (!instVsh || instVshSize < 64) instVshSize = 0;
    MeshShader sh;
    const uint32_t fshAt = alignUp(vshSize, DK_SHADER_CODE_ALIGNMENT), ivshAt = alignUp(fshAt + fshSize, DK_SHADER_CODE_ALIGNMENT);
    sh.mem = makeBlock(alignUp(ivshAt + instVshSize + DK_SHADER_CODE_UNUSABLE_SIZE, DK_MEMBLOCK_ALIGNMENT), DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code);
    if (!sh.mem) return 0;
    uint8_t* cpu = (uint8_t*)dkMemBlockGetCpuAddr(sh.mem);
    memcpy(cpu, vsh, vshSize);
    memcpy(cpu + fshAt, fsh, fshSize);
    if (instVshSize) memcpy(cpu + ivshAt, instVsh, instVshSize);
    DkShaderMaker m;
    dkShaderMakerDefaults(&m, sh.mem, 0);
    dkShaderInitialize(&sh.vsh, &m);
    dkShaderMakerDefaults(&m, sh.mem, fshAt);
    dkShaderInitialize(&sh.fsh, &m);
    if (!dkShaderIsValid(&sh.vsh) || dkShaderGetStage(&sh.vsh) != DkStage_Vertex || !dkShaderIsValid(&sh.fsh) || dkShaderGetStage(&sh.fsh) != DkStage_Fragment) {
        dkMemBlockDestroy(sh.mem);
        return 0;
    }
    if (instVshSize) {
        dkShaderMakerDefaults(&m, sh.mem, ivshAt);
        dkShaderInitialize(&sh.ivsh, &m);
        sh.instanced = dkShaderIsValid(&sh.ivsh) && dkShaderGetStage(&sh.ivsh) == DkStage_Vertex;
    }
    g_meshShaders.push_back(sh);
    return (MeshShaderId)g_meshShaders.size();
}

bool meshShaderInstanced(MeshShaderId id) { return id && id <= g_meshShaders.size() && g_meshShaders[id - 1].instanced; }

void drawMesh(MeshId id, const Draw3D& d) {
    const IndexRange all = {0, ~0u};
    drawMeshRanges(id, d, &all, 1);
}

void drawMeshRanges(MeshId id, const Draw3D& d, const IndexRange* ranges, uint32_t rangeCount) {
    if (!g_in3D || !ranges || !rangeCount || !id || id > g_meshes.size() || !g_meshes[id - 1].mem) return;
    const Mesh& m = g_meshes[id - 1];
    g_drawUv1 = m.uv1Offset != 0;
    if (d.lightMap && !m.uv1Offset) {  // no uv1: drawn without the lightmap
        Draw3D dn = d;
        dn.lightMap = 0;
        prepareDraw(dn, 0);
    } else {
        prepareDraw(d, 0);
    }
    DkGpuAddr base = dkMemBlockGetGpuAddr(m.mem);
    bindMeshStreams(m, d.vertexColors || d.shader);
    dkCmdBufBindIdxBuffer(g_cmd, DkIdxFormat_Uint32, base + m.indexOffset);
    for (uint32_t i = 0; i < rangeCount; i++) {
        const uint32_t first = ranges[i].first < m.indexCount ? ranges[i].first : m.indexCount;
        const uint32_t count = ranges[i].count < m.indexCount - first ? ranges[i].count : m.indexCount - first;
        if (!count) continue;
        dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, count, 1, first, 0, 0);
        g_stats.drawCalls++;
        g_stats.indices += count;
        g_stats.vertices += count == m.indexCount ? m.vertexCount : count;
    }
}

static void writeInstances(float* dst, const float* matrices, const float* colors, uint32_t count) {
    for (uint32_t i = 0; i < count; i++, dst += kInstanceBytes / 4) {
        memcpy(dst, matrices + (size_t)i * 16, 64);
        if (colors) memcpy(dst + 16, colors + (size_t)i * 4, 16);
        else dst[16] = dst[17] = dst[18] = dst[19] = 1.0f;
    }
}

InstancesId createInstances(const float* matrices, const float* colors, uint32_t count) {
    if (!g_dev || !matrices || !count) return 0;
    InstanceBuf b;
    b.run.count = count;
    b.bytes = alignUp(count * kInstanceBytes, DK_MEMBLOCK_ALIGNMENT);
    b.mem = makeBlock(b.bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    if (!b.mem) return 0;
    writeInstances((float*)dkMemBlockGetCpuAddr(b.mem), matrices, colors, count);
    g_meshBytes += b.bytes;
    size_t i = 0;
    while (i < g_instBufs.size() && g_instBufs[i].mem) i++;
    if (i == g_instBufs.size()) g_instBufs.push_back(b);
    else g_instBufs[i] = b;
    return (InstancesId)(i + 1) | kStaticInstances;
}

void destroyInstances(InstancesId id) {
    const uint32_t i = id & ~kStaticInstances;
    if (!(id & kStaticInstances) || !i || i > g_instBufs.size() || !g_instBufs[i - 1].mem) return;
    g_meshBytes -= g_instBufs[i - 1].bytes;
    g_grassRetired[g_ring].push_back(g_instBufs[i - 1].mem);
    g_instBufs[i - 1] = InstanceBuf();
}

InstancesId uploadInstances(const float* matrices, const float* colors, uint32_t count) {
    if (!g_inFrame || !matrices || !count) return 0;
    if (!g_instMem) {
        g_instSlice = alignUp(g_cfg.instanceBytes ? g_cfg.instanceBytes : (4u << 20), DK_MEMBLOCK_ALIGNMENT);
        g_instMem = makeBlock(kFrames * g_instSlice, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
        if (!g_instMem) return 0;
    }
    if (g_instUsed + count * kInstanceBytes > g_instSlice) return 0;  // ring full: dropped
    float* dst = (float*)((uint8_t*)dkMemBlockGetCpuAddr(g_instMem) + (size_t)g_ring * g_instSlice + g_instUsed);
    writeInstances(dst, matrices, colors, count);
    g_instRuns.push_back({g_instUsed, count});
    g_instUsed += count * kInstanceBytes;
    return (InstancesId)g_instRuns.size();
}

static const InstanceRun* instanceRun(uint32_t id) {
    if (id & kStaticInstances) {
        const uint32_t i = id & ~kStaticInstances;
        return i && i <= g_instBufs.size() && g_instBufs[i - 1].mem ? &g_instBufs[i - 1].run : nullptr;
    }
    return id && id <= g_instRuns.size() ? &g_instRuns[id - 1] : nullptr;
}

static DkGpuAddr instanceAddr(uint32_t id, const InstanceRun& r) {
    if (id & kStaticInstances) return dkMemBlockGetGpuAddr(g_instBufs[(id & ~kStaticInstances) - 1].mem);
    return dkMemBlockGetGpuAddr(g_instMem) + (DkGpuAddr)g_ring * g_instSlice + r.offset;
}

void drawMeshInstanced(MeshId id, const Draw3D& d, InstancesId instances) {
    const InstanceRun* r = instanceRun(instances);
    if (!g_in3D || !r || !id || id > g_meshes.size() || !g_meshes[id - 1].mem) return;
    const Mesh& m = g_meshes[id - 1];
    Draw3D di = d;
    for (int i = 0; i < 16; i++) di.model[i] = i % 5 == 0 ? 1.0f : 0.0f;  // the normal matrix of prepareDraw: unused
    g_drawUv1 = m.uv1Offset != 0;
    prepareDraw(di, 2);
    DkGpuAddr base = dkMemBlockGetGpuAddr(m.mem);
    bindMeshStreams(m, d.vertexColors || meshShaderInstanced(d.shader), instanceAddr(instances, *r), r->count * kInstanceBytes);
    dkCmdBufBindIdxBuffer(g_cmd, DkIdxFormat_Uint32, base + m.indexOffset);
    dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, m.indexCount, r->count, 0, 0, 0);
    g_stats.drawCalls++;
    g_stats.vertices += m.vertexCount * r->count;
    g_stats.indices += m.indexCount * r->count;
}

GrassId createGrass(const GrassInstance3D* instances, uint32_t count) {
    if (!g_dev || !instances || !count) return 0;
    GrassBuf b;
    b.count = count;
    b.bytes = alignUp(count * (uint32_t)sizeof(GrassInstance3D), DK_MEMBLOCK_ALIGNMENT);
    b.mem = makeBlock(b.bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    if (!b.mem) return 0;
    memcpy(dkMemBlockGetCpuAddr(b.mem), instances, count * sizeof(GrassInstance3D));
    g_meshBytes += b.bytes;
    for (size_t i = 0; i < g_grass.size(); i++)
        if (!g_grass[i].mem) {
            g_grass[i] = b;
            return (GrassId)(i + 1);
        }
    g_grass.push_back(b);
    return (GrassId)g_grass.size();
}

void destroyGrass(GrassId id) {
    if (!id || id > g_grass.size() || !g_grass[id - 1].mem) return;
    // the GPU may still read it: freed when this frame's slot comes round again (no wait: patches come and go as the
    // camera moves)
    g_meshBytes -= g_grass[id - 1].bytes;
    g_grassRetired[g_ring].push_back(g_grass[id - 1].mem);
    g_grass[id - 1] = GrassBuf();
}

uint32_t grassCount(GrassId id) { return id && id <= g_grass.size() ? g_grass[id - 1].count : 0; }

void drawGrass(MeshId blade, const Draw3D& d, GrassId grass, const Grass3D& params) {
    if (!g_in3D || !blade || blade > g_meshes.size() || !g_meshes[blade - 1].mem || !grass || grass > g_grass.size() || !g_grass[grass - 1].mem) return;
    const Mesh& m = g_meshes[blade - 1];
    const GrassBuf& gb = g_grass[grass - 1];
    Draw3D di = d;
    di.shader = 0;
    g_grassParams = &params;
    prepareDraw(di, 3);
    g_grassParams = nullptr;
    DkGpuAddr base = dkMemBlockGetGpuAddr(m.mem);
    dkCmdBufBindVtxBuffer(g_cmd, 0, base + (m.dynamic ? (DkGpuAddr)g_ring * m.vertexBytes : 0), m.vertexBytes);
    dkCmdBufBindVtxBuffer(g_cmd, 1, dkMemBlockGetGpuAddr(gb.mem), gb.count * (uint32_t)sizeof(GrassInstance3D));
    dkCmdBufBindIdxBuffer(g_cmd, DkIdxFormat_Uint32, base + m.indexOffset);
    dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, m.indexCount, gb.count, 0, 0, 0);
    g_stats.drawCalls++;
    g_stats.vertices += m.vertexCount * gb.count;
    g_stats.indices += m.indexCount * gb.count;
}

static GrassBuf* treeBuf(GrassId id) { return id && id <= g_grass.size() && g_grass[id - 1].mem ? &g_grass[id - 1] : nullptr; }

void drawTrees(const Draw3D& d, GrassId trees, const Trees3D& params) {
    const GrassBuf* b = treeBuf(trees);
    if (!g_in3D || !b) return;
    Draw3D di = d;
    di.shader = 0;
    di.cull = Cull::None;
    g_treeParams = &params;
    prepareDraw(di, 4);
    g_treeParams = nullptr;
    dkCmdBufBindVtxBuffer(g_cmd, 0, dkMemBlockGetGpuAddr(b->mem), b->count * (uint32_t)sizeof(GrassInstance3D));
    dkCmdBufDraw(g_cmd, DkPrimitive_TriangleStrip, 4, b->count, 0, 0);
    g_stats.drawCalls++;
    g_stats.vertices += 4 * b->count;
}

void drawColored(const VertexColor3D* vertices, uint32_t vertexCount, const uint16_t* indices, uint32_t indexCount, const Draw3D& d) {
    if (!g_in3D || !vertices || !indices || !vertexCount || !indexCount) return;
    // the 2D stream's space (its batch is empty during a 3D pass): whole Vertex slots, 4-byte aligned
    const uint32_t slots = (vertexCount * (uint32_t)sizeof(VertexColor3D) + sizeof(Vertex) - 1) / sizeof(Vertex);
    if (g_vtxUsed + slots > g_vtxCap || g_idxUsed + indexCount > g_idxCap) return;  // stream full: dropped
    prepareDraw(d, 1);
    const uint32_t vtxOff = g_vtxUsed * (uint32_t)sizeof(Vertex);
    memcpy(g_vtx + g_vtxUsed, vertices, vertexCount * sizeof(VertexColor3D));
    memcpy(g_idx + g_idxUsed, indices, indexCount * sizeof(uint16_t));
    dkCmdBufBindVtxBuffer(g_cmd, 0, g_streamGpu + vtxOff, vertexCount * (uint32_t)sizeof(VertexColor3D));
    dkCmdBufBindIdxBuffer(g_cmd, DkIdxFormat_Uint16, g_streamGpu + g_streamVtxBytes);
    dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, indexCount, 1, g_idxUsed, 0, 0);
    g_vtxUsed += slots;
    g_idxUsed += indexCount;
    g_stats.drawCalls++;
    g_stats.vertices += vertexCount;
    g_stats.indices += indexCount;
}

void end3D() {
    if (!g_in3D) return;
    g_in3D = false;
    // streamed colored draws moved the stream: the next 2D batch starts after them
    g_batchVertex = g_vtxUsed;
    g_batchIndex = g_idxUsed;
    bind2D();
    g_stencil = StencilMode::Off;
    bindStencil();
    g_boundValid = false;
    g_fragMode = g_fragCutoff = -1;
}

// ---------------------------------------------------------------- shadow maps

TextureId createShadowMap(int width, int height) {
    if (height <= 0) height = width;
    if (!g_dev || width <= 0) return 0;
    TextureId id = allocId();
    if (!id) return 0;
    Tex& t = g_tex[id - 1];
    t = Tex();
    DkImageLayout layout;
    layoutFor(&layout, width, height, DkImageFormat_ZF32, DkImageFlags_UsageRender);
    if (!makeImage(&t.image, &t.mem, layout)) return 0;
    t.used = true;
    t.depth = true;
    t.w = width;
    t.h = height;
    t.bytes = (uint32_t)dkImageLayoutGetSize(&layout);
    g_texBytes += t.bytes;
    markDescriptor(id);
    return id;
}

void beginShadowPass(TextureId map, const float viewProjection[16], float slopeBias, float constantBias) {
    ShadowPass3D p;
    p.slopeBias = slopeBias;
    p.constantBias = constantBias;
    beginShadowPass(map, viewProjection, p);
}

void beginShadowPass(TextureId map, const float viewProjection[16], const ShadowPass3D& pass) {
    if (!g_inFrame || !map || map > g_tex.size() || !g_tex[map - 1].used || !g_tex[map - 1].depth) return;
    if (g_in3D) end3D();
    if (g_inShadow) endShadowPass();
    flush();
    Tex& t = g_tex[map - 1];
    dkCmdBufBarrier(g_cmd, DkBarrier_Fragments, DkInvalidateFlags_Image);
    DkImageView ds;
    dkImageViewDefaults(&ds, &t.image);
    dkCmdBufBindRenderTargets(g_cmd, nullptr, 0, &ds);
    g_targetW = t.w;
    g_targetH = t.h;
    fullScissor();
    if (pass.clear) dkCmdBufClearDepthStencil(g_cmd, true, 1.0f, 0, 0);
    const bool tile = pass.viewport[2] > 0 && pass.viewport[3] > 0;
    DkViewport vp = {0.0f, 0.0f, (float)t.w, (float)t.h, 0.0f, 1.0f};
    if (tile) vp = {(float)pass.viewport[0], (float)pass.viewport[1], (float)pass.viewport[2], (float)pass.viewport[3], 0.0f, 1.0f};
    dkCmdBufSetViewports(g_cmd, 0, &vp, 1);
    if (tile) {
        DkScissor sc = {(uint32_t)pass.viewport[0], (uint32_t)pass.viewport[1], (uint32_t)pass.viewport[2], (uint32_t)pass.viewport[3]};
        dkCmdBufSetScissors(g_cmd, 0, &sc, 1);
    }
    DkDepthStencilState dss;
    dkDepthStencilStateDefaults(&dss);
    dss.depthTestEnable = 1;
    dss.depthWriteEnable = 1;
    dss.depthCompareOp = DkCompareOp_Lequal;
    dss.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(g_cmd, &dss);
    dkCmdBufSetDepthBias(g_cmd, pass.constantBias, 0.0f, pass.slopeBias);
    DkGpuAddr ubo = dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize;
    dkCmdBufPushConstants(g_cmd, ubo, kShadowUboSize, 0, 64, viewProjection);
    static const float kUv[4] = {1, 1, 0, 0};
    dkCmdBufPushConstants(g_cmd, ubo, kShadowUboSize, 128, 16, kUv);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Vertex, 0, ubo, kShadowUboSize);
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Fragment, 0, ubo, kShadowUboSize);
    g_inShadow = true;
    g_shadowShaders = -1;  // bound by the first caster
    g_shadowCut = false;
    g_shadowClamp = pass.depthClamp;
    g_shadowCull = (Cull)0xFF;  // rasterizer state bound by the first caster
}

// shadow_vsh / shadowi_vsh (+ the instance matrix) with shadow_fsh / shadowa_fsh (cutout)
static void bindShadowShaders(bool instanced) {
    const int key = (instanced ? 1 : 0) | (g_shadowCut ? 2 : 0);
    if (g_shadowShaders == key) return;
    const bool layout = g_shadowShaders < 0 || g_shadowShaders > 3 || (g_shadowShaders & 1) != (key & 1);
    g_shadowShaders = key;
    DkShader const* shaders[] = {instanced ? &g_shadowiVsh : &g_shadowVsh, g_shadowCut ? &g_shadowaFsh : &g_shadowFsh};
    dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
    if (!layout) return;
    DkVtxAttribState attribs[6] = {};
    attribs[0].bufferId = 0; attribs[0].offset = 0; attribs[0].size = DkVtxAttribSize_3x32; attribs[0].type = DkVtxAttribType_Float;
    attribs[1].bufferId = 0; attribs[1].offset = 24; attribs[1].size = DkVtxAttribSize_2x32; attribs[1].type = DkVtxAttribType_Float;
    for (int k = 0; k < 4; k++) {
        attribs[2 + k].bufferId = 1; attribs[2 + k].offset = 16 * k; attribs[2 + k].size = DkVtxAttribSize_4x32; attribs[2 + k].type = DkVtxAttribType_Float;
    }
    dkCmdBufBindVtxAttribState(g_cmd, attribs, instanced ? 6 : 2);
    DkVtxBufferState vbs[2] = {{(uint32_t)sizeof(Vertex3D), 0}, {kInstanceBytes, 1}};
    dkCmdBufBindVtxBufferState(g_cmd, vbs, instanced ? 2 : 1);
}

static DkGpuAddr shadowUbo() { return dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize; }

void setShadowCutout(TextureId texture, float cutoff, const float uvTransform[4], float alpha) {
    if (!g_inShadow) return;
    g_shadowCut = texture && cutoff > 0;
    if (!g_shadowCut) return;
    const float u[8] = {uvTransform[0], uvTransform[1], uvTransform[2], uvTransform[3], cutoff, alpha, 0, 0};
    dkCmdBufPushConstants(g_cmd, shadowUbo(), kShadowUboSize, 128, sizeof u, u);
    bindTex3D(0, texture, uvTransform[0] != 1 || uvTransform[1] != 1 || uvTransform[2] != 0 || uvTransform[3] != 0);
}

static void bindShadowCull(Cull cull) {
    if (cull == g_shadowCull) return;
    DkRasterizerState rs;
    dkRasterizerStateDefaults(&rs);
    rs.cullMode = cull == Cull::Back ? DkFace_Back : cull == Cull::Front ? DkFace_Front : DkFace_None;
    rs.frontFace = DkFrontFace_CCW;
    rs.depthClampEnable = g_shadowClamp ? 1 : 0;  // casters in front of the light's near plane still occlude (pancaking)
    rs.depthBiasEnableMask = DkPolygonFlag_Fill;
    dkCmdBufBindRasterizerState(g_cmd, &rs);
    g_shadowCull = cull;
}

void drawShadowCasterInstanced(MeshId id, uint32_t instances, Cull cull) {
    const InstanceRun* r = instanceRun(instances);
    if (!g_inShadow || !r || !id || id > g_meshes.size() || !g_meshes[id - 1].mem) return;
    const Mesh& m = g_meshes[id - 1];
    bindShadowShaders(true);
    bindShadowCull(cull);
    DkGpuAddr base = dkMemBlockGetGpuAddr(m.mem);
    dkCmdBufBindVtxBuffer(g_cmd, 0, base + (m.dynamic ? (DkGpuAddr)g_ring * m.vertexBytes : 0), m.vertexBytes);
    dkCmdBufBindVtxBuffer(g_cmd, 1, instanceAddr(instances, *r), r->count * kInstanceBytes);
    dkCmdBufBindIdxBuffer(g_cmd, DkIdxFormat_Uint32, base + m.indexOffset);
    dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, m.indexCount, r->count, 0, 0, 0);
    g_stats.drawCalls++;
}

void drawShadowTrees(TextureId atlas, float cutoff, const float model[16], GrassId trees, const Trees3D& t, const float light[4]) {
    const GrassBuf* b = treeBuf(trees);
    if (!g_inShadow || !b || !atlas) return;
    if (g_shadowShaders != 4) {
        g_shadowShaders = 4;
        DkShader const* shaders[] = {&g_shadowtVsh, &g_shadowtFsh};
        dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
        bindTreeAttribs(false);
    }
    bindShadowCull(Cull::None);
    // the light in the terrain's space (rows of the inverse: the axes over their squared lengths)
    const float* M = model;
    float l[4] = {light[0], light[1], light[2], light[3]};
    if (light[3] < 0.5f)
        for (int k = 0; k < 3; k++) l[k] -= M[12 + k];
    float u[20] = {cutoff, 1, 0, 0, t.radius, t.bottom, t.top, (float)t.views, t.start, t.fade, t.distance, 0, t.camera[0], t.camera[1], t.camera[2], 0, 0, 0, 0, light[3]};
    for (int k = 0; k < 3; k++) {
        const float* a = M + k * 4;
        const float n = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
        u[16 + k] = n > 0 ? (a[0] * l[0] + a[1] * l[1] + a[2] * l[2]) / n : 0;
    }
    dkCmdBufPushConstants(g_cmd, shadowUbo(), kShadowUboSize, 64, 64, model);
    dkCmdBufPushConstants(g_cmd, shadowUbo(), kShadowUboSize, 144, sizeof u, u);
    bindTex3D(0, atlas);
    dkCmdBufBindVtxBuffer(g_cmd, 0, dkMemBlockGetGpuAddr(b->mem), b->count * (uint32_t)sizeof(GrassInstance3D));
    dkCmdBufDraw(g_cmd, DkPrimitive_TriangleStrip, 4, b->count, 0, 0);
    g_stats.drawCalls++;
}

void drawShadowCaster(MeshId id, const float model[16], Cull cull) {
    const IndexRange all = {0, ~0u};
    drawShadowCasterRanges(id, model, &all, 1, cull);
}

void drawShadowCasterRanges(MeshId id, const float model[16], const IndexRange* ranges, uint32_t rangeCount, Cull cull) {
    if (!g_inShadow || !ranges || !rangeCount || !id || id > g_meshes.size() || !g_meshes[id - 1].mem) return;
    const Mesh& m = g_meshes[id - 1];
    bindShadowShaders(false);
    const float* M = model;
    float det = M[0] * (M[5] * M[10] - M[6] * M[9]) - M[4] * (M[1] * M[10] - M[2] * M[9]) + M[8] * (M[1] * M[6] - M[2] * M[5]);
    if (det < 0 && cull != Cull::None) cull = cull == Cull::Back ? Cull::Front : Cull::Back;
    bindShadowCull(cull);
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize, kShadowUboSize, 64, 64, model);
    DkGpuAddr base = dkMemBlockGetGpuAddr(m.mem);
    dkCmdBufBindVtxBuffer(g_cmd, 0, base + (m.dynamic ? (DkGpuAddr)g_ring * m.vertexBytes : 0), m.vertexBytes);
    dkCmdBufBindIdxBuffer(g_cmd, DkIdxFormat_Uint32, base + m.indexOffset);
    for (uint32_t i = 0; i < rangeCount; i++) {
        const uint32_t first = ranges[i].first < m.indexCount ? ranges[i].first : m.indexCount;
        const uint32_t count = ranges[i].count < m.indexCount - first ? ranges[i].count : m.indexCount - first;
        if (!count) continue;
        dkCmdBufDrawIndexed(g_cmd, DkPrimitive_Triangles, count, 1, first, 0, 0);
        g_stats.drawCalls++;
    }
}

void endShadowPass() {
    if (!g_inShadow) return;
    g_inShadow = false;
    bind2D();  // the render target stays the map until the caller's beginTarget
    g_boundValid = false;
    g_fragMode = g_fragCutoff = -1;
}

// ---------------------------------------------------------------- HDR post-processing

namespace {

// binds `id` (a render texture, 0 = the screen) as the only color target of a post pass
void bindPostTarget(TextureId id, int w, int h, bool withDs = true) {
    dkCmdBufBarrier(g_cmd, DkBarrier_Fragments, DkInvalidateFlags_Image);
    DkImageView color, ds;
    bool hasDs = false;
    if (id) {
        Tex& t = g_tex[id - 1];
        dkImageViewDefaults(&color, &t.image);
        if (t.dsMem && withDs) dkImageViewDefaults(&ds, &t.ds), hasDs = true;
    } else {
        dkImageViewDefaults(&color, &g_fb[g_fbSlot]);
        dkImageViewDefaults(&ds, &g_ds);
        hasDs = true;
    }
    dkCmdBufBindRenderTarget(g_cmd, &color, hasDs ? &ds : nullptr);
    DkViewport vp = {0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};
    dkCmdBufSetViewports(g_cmd, 0, &vp, 1);
    DkScissor sc = {0, 0, (uint32_t)w, (uint32_t)h};
    dkCmdBufSetScissors(g_cmd, 0, &sc, 1);
}

void postPass(TextureId target, int w, int h, TextureId src, TextureId second, PostUbo& u, float mode, bool withDs = true) {
    bindPostTarget(target, w, h, withDs);
    const Tex& s = g_tex[src - 1];
    u.texel[0] = 1.0f / (float)s.w;
    u.texel[1] = 1.0f / (float)s.h;
    u.texel[2] = mode;
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize + kShadowUboSize, kPostUboSize, 0, sizeof u, &u);
    const uint32_t lin = samplerIndex(Filter::Linear, Wrap::Clamp);
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 0, dkMakeTextureHandle(src, lin));
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 1, dkMakeTextureHandle(second ? second : g_white, lin));
    dkCmdBufDraw(g_cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    g_stats.drawCalls++;
}

// a texture view of the HDR image's depth (Z24S8 sampled as depth), shared by the fog and the passes
TextureId hdrDepthView(TextureId hdr, int w, int h) {
    if (g_tex[hdr - 1].depthView) return g_tex[hdr - 1].depthView;
    if (!g_tex[hdr - 1].dsMem) return 0;
    TextureId a = allocId();
    if (!a) return 0;
    Tex& t = g_tex[a - 1];
    t = Tex();
    t.used = t.alias = t.depth = true;
    t.image = g_tex[hdr - 1].ds;
    t.w = w, t.h = h;
    t.filter = Filter::Nearest;
    g_tex[hdr - 1].depthView = a;
    markDescriptor(a);
    return a;
}

// the fog blend: destination x source alpha + source color (fog: transmittance + in-scattered light; SSAO: 0 + ao)
void bindTransmittanceBlend() {
    DkBlendState bs;
    dkBlendStateDefaults(&bs);
    dkBlendStateSetOps(&bs, DkBlendOp_Add, DkBlendOp_Add);
    dkBlendStateSetFactors(&bs, DkBlendFactor_One, DkBlendFactor_SrcAlpha, DkBlendFactor_Zero, DkBlendFactor_One);
    DkColorState cs;
    dkColorStateDefaults(&cs);
    dkColorStateSetBlendEnable(&cs, 0, true);
    dkCmdBufBindColorState(g_cmd, &cs);
    dkCmdBufBindBlendState(g_cmd, 0, &bs);
}

// volumetric fog (postProcess): march (half resolution) -> temporal -> blended into the HDR image (depth-aware upsample)
void volumetricFog(TextureId hdr, int srcW, int srcH, const View3D& v, const VolumetricFog3D& f, PostUbo& u) {
    FogChain& F = cam().fog;
    const int fw = (srcW + 1) / 2, fh = (srcH + 1) / 2;
    if (F.w != fw || F.h != fh || !F.march) {
        if (F.march) destroyTexture(F.march);
        for (TextureId& t : F.hist)
            if (t) destroyTexture(t), t = 0;
        F.march = makeRenderTexture(fw, fh, Filter::Linear, Format::RGBA16F, false);
        for (TextureId& t : F.hist) t = makeRenderTexture(fw, fh, Filter::Linear, Format::RGBA16F, false);
        F.w = fw, F.h = fh, F.valid = false;
    }
    if (!F.march || !F.hist[0] || !F.hist[1]) return;
    const TextureId depth = hdrDepthView(hdr, srcW, srcH);
    if (!depth) return;
    float vp[16];
    mul4(v.projection, v.view, vp);
    if (!invert4(vp, u.invViewProj)) return;
    if (!F.valid) memcpy(F.prevViewProj, vp, sizeof vp);
    memcpy(u.prevViewProj, F.prevViewProj, sizeof vp);
    const Shadow3D& sh = v.shadow;
    const bool shadow = f.shadowed && sh.map && sh.map <= g_tex.size() && g_tex[sh.map - 1].used && g_tex[sh.map - 1].depth;
    const int cascades = !shadow ? 0 : sh.cascadeCount < 1 ? 1 : sh.cascadeCount > kMaxShadowCascades3D ? kMaxShadowCascades3D : sh.cascadeCount;
    for (int i = 0; i < cascades; i++) {
        memcpy(u.shadowMatrix[i], sh.cascades[i].matrix, sizeof u.shadowMatrix[i]);
        memcpy(u.cascadeRect[i], sh.cascades[i].rect, sizeof u.cascadeRect[i]);
        u.cascadeBias[i] = sh.cascades[i].depthBias;
    }
    u.fog[0] = f.density > 0 ? f.density : 0;
    u.fog[1] = f.baseHeight;
    u.fog[2] = 0.69314718f / (f.heightFalloff > 0.01f ? f.heightFalloff : 0.01f);
    u.fog[3] = f.maxDistance > 1 ? f.maxDistance : 1;
    u.fog2[0] = f.anisotropy < -0.95f ? -0.95f : f.anisotropy > 0.95f ? 0.95f : f.anisotropy;
    u.fog2[1] = f.lightIntensity > 0 ? f.lightIntensity : 0;
    u.fog2[2] = (float)(f.steps < 1 ? 1 : f.steps > 64 ? 64 : f.steps);
    u.fog2[3] = f.temporal ? (float)(F.frame++ & 1023) : 0;
    set3(u.fogAlbedo, f.albedo, shadow ? sh.strength : 0);
    set3(u.fogAmbient, f.ambient, (float)cascades);
    set3(u.fogLight, f.lightDirection, 0);
    set3(u.fogLightColor, f.lightColor, F.valid && f.temporal ? 1.0f : 0.0f);
    u.fogTexel[0] = 1.0f / (float)fw, u.fogTexel[1] = 1.0f / (float)fh, u.fogTexel[2] = (float)fw, u.fogTexel[3] = (float)fh;
    const bool ortho = v.projection[15] > 0.5f;
    u.zParams[0] = v.projection[10], u.zParams[1] = v.projection[14], u.zParams[2] = ortho ? 1.0f : 0.0f;
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 4, dkMakeTextureHandle(depth, samplerIndex(Filter::Nearest, Wrap::Clamp)));
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 5, dkMakeTextureHandle(shadow ? sh.map : g_white, shadow ? kShadowSampler : 0));
    postPass(F.march, fw, fh, hdr, 0, u, 8);
    const TextureId prev = F.hist[F.read], next = F.hist[F.read ^ 1];
    postPass(next, fw, fh, F.march, prev, u, 9);
    F.read ^= 1;
    F.valid = true;
    memcpy(F.prevViewProj, vp, sizeof vp);
    // into the HDR image: color x transmittance + in-scattered light (src One, dst SrcAlpha), its depth only sampled
    bindTransmittanceBlend();
    postPass(hdr, srcW, srcH, next, 0, u, 10, false);
    bindBlend(Blend::None, 0xF);
}

// the view's matrices and depth for the passes (u.invViewProj, viewProj, zParams; depth view in slot 4)
bool bindViewDepth(TextureId hdr, int srcW, int srcH, const View3D& v, PostUbo& u) {
    const TextureId dv = hdrDepthView(hdr, srcW, srcH);
    if (!dv) return false;
    mul4(v.projection, v.view, u.viewProj);
    if (!invert4(u.viewProj, u.invViewProj)) return false;
    const bool ortho = v.projection[15] > 0.5f;
    u.zParams[0] = v.projection[10], u.zParams[1] = v.projection[14], u.zParams[2] = ortho ? 1.0f : 0.0f;
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 4, dkMakeTextureHandle(dv, samplerIndex(Filter::Nearest, Wrap::Clamp)));
    return true;
}

void ensurePassImages(int w, int h, bool half) {
    PassChain& P = cam().passes;
    if (P.w != w || P.h != h) {
        for (TextureId* t : {&P.full[0], &P.full[1], &P.half[0], &P.half[1]})
            if (*t) destroyTexture(*t), *t = 0;
        P.w = w, P.h = h;
    }
    for (TextureId& t : P.full)
        if (!t) t = makeRenderTexture(w, h, Filter::Linear, Format::RGBA16F, false);
    if (half)
        for (TextureId& t : P.half)
            if (!t) t = makeRenderTexture(w / 2 > 0 ? w / 2 : 1, h / 2 > 0 ? h / 2 : 1, Filter::Linear, Format::RGBA16F, false);
}

// screen space ambient occlusion (URP's SSAO feature): AO image, then multiplied into the HDR image (3 x 3 blur)
void ambientOcclusion(TextureId hdr, int srcW, int srcH, const Ssao3D& s, PostUbo& u) {
    PassChain& P = cam().passes;
    const int aw = s.downsample ? (srcW / 2 > 0 ? srcW / 2 : 1) : srcW, ah = s.downsample ? (srcH / 2 > 0 ? srcH / 2 : 1) : srcH;
    if (P.ao && (P.aoW != aw || P.aoH != ah)) destroyTexture(P.ao), P.ao = 0;
    if (!P.ao) P.ao = makeRenderTexture(aw, ah, Filter::Linear, Format::RGBA8, false), P.aoW = aw, P.aoH = ah;
    if (!P.ao) return;
    u.ssao[0] = s.intensity;
    u.ssao[1] = s.radius > 1e-4f ? s.radius : 1e-4f;
    u.ssao[2] = (float)(s.samples < 1 ? 1 : s.samples > 16 ? 16 : s.samples);
    u.ssao[3] = s.falloffDistance > 1e-3f ? s.falloffDistance : 1e-3f;
    u.ssaoTexel[0] = 1.0f / (float)srcW, u.ssaoTexel[1] = 1.0f / (float)srcH, u.ssaoTexel[2] = (float)aw, u.ssaoTexel[3] = (float)ah;
    postPass(P.ao, aw, ah, hdr, 0, u, 11);
    bindTransmittanceBlend();
    postPass(hdr, srcW, srcH, P.ao, 0, u, 12, false);
    bindBlend(Blend::None, 0xF);
}

// depth of field (Gaussian / Bokeh like com.pia.urp's): half-resolution blur of `src`, composited into `dst`
void depthOfField(TextureId src, TextureId dst, int w, int h, const DepthOfField3D& d, PostUbo& u) {
    PassChain& P = cam().passes;
    const int hw = w / 2 > 0 ? w / 2 : 1, hh = h / 2 > 0 ? h / 2 : 1;
    if (d.mode == 1) {
        u.dof[0] = d.gaussianStart, u.dof[1] = d.gaussianEnd, u.dof[2] = d.gaussianMaxRadius, u.dof[3] = 0;
        postPass(P.half[0], hw, hh, src, 0, u, 13);
        const float r = d.gaussianMaxRadius * (hh / 540.0f > 1 ? hh / 540.0f : 1) * 1.5f;
        u.dofDir[0] = r / (float)hw, u.dofDir[1] = 0, u.dofDir[2] = d.highQualitySampling ? 1.0f : 0.0f;
        postPass(P.half[1], hw, hh, P.half[0], 0, u, 14);
        u.dofDir[0] = 0, u.dofDir[1] = r / (float)hh;
        postPass(P.half[0], hw, hh, P.half[1], 0, u, 14);
        postPass(dst, w, h, src, P.half[0], u, 15);
    } else {
        // thin lens: CoC of an object at infinity on a 24 mm sensor (radius, fraction of the height)
        const float f = d.focalLength, focusMm = d.focusDistance * 1000;
        const float Pm = focusMm > f + 1 ? focusMm : f + 1;
        u.dof[0] = d.focusDistance, u.dof[1] = f * f / ((d.aperture > 0.1f ? d.aperture : 0.1f) * (Pm - f)) / 24 / 2;
        u.dof[2] = 0.02f, u.dof[3] = (float)h / (float)w;
        u.bokeh[0] = (float)(d.bladeCount < 3 ? 3 : d.bladeCount), u.bokeh[1] = d.bladeRotation * 0.017453293f, u.bokeh[2] = d.bladeCurvature;
        postPass(P.half[0], hw, hh, src, 0, u, 16);
        postPass(P.half[1], hw, hh, P.half[0], 0, u, 17);
        postPass(dst, w, h, src, P.half[1], u, 18);
    }
}
void ensureBloomChain(int w, int h) {
    BloomChain& B = cam().bloom;
    if (B.w == w && B.h == h && B.levels) return;
    for (int i = 0; i < B.levels; i++) {
        destroyTexture(B.down[i]);
        if (B.up[i]) destroyTexture(B.up[i]);
    }
    B = BloomChain();
    B.w = w;
    B.h = h;
    int lw = w / 2, lh = h / 2;
    while (B.levels < 8 && lw >= 8 && lh >= 8) {
        int i = B.levels++;
        B.down[i] = makeRenderTexture(lw, lh, Filter::Linear, Format::RGBA16F, false);
        B.up[i] = makeRenderTexture(lw, lh, Filter::Linear, Format::RGBA16F, false);
        lw /= 2;
        lh /= 2;
    }
}

}  // namespace

void useHistory(uint32_t camera) {
    g_cam = nullptr;
    for (CameraImages* c : g_cameras)
        if (c->camera == camera) g_cam = c;
    if (!g_cam) {
        g_cameras.push_back(g_cam = new CameraImages());
        g_cam->camera = camera;
    }
    g_cam->lastFrame = g_frame;
}

void resetHistories() {
    for (CameraImages* c : g_cameras) c->exposure.valid = c->fog.valid = c->passes.motionValid = c->image.ssrValid = c->image.taaValid = false;
}

void postProcess(TextureId hdr, const OutputTransform& o, const Bloom3D& bloom, bool fxaa, const Exposure3D* ex, const View3D* view,
                 const VolumetricFog3D* fog, const PostPasses3D* passes) {
    if (!g_inFrame || !hdr || hdr > g_tex.size() || !g_tex[hdr - 1].used) return;
    if (g_in3D) end3D();
    if (g_inShadow) return;
    flush();
    const TextureId target = g_target;
    const int tw = g_targetW, th = g_targetH;
    PostUbo u;
    memset(&u, 0, sizeof u);
    u.outParams[0] = o.saturation;
    u.outParams[1] = o.curve ? 1.0f : 0.0f;
    u.outParams[2] = o.vignette * 3.0f;  // URP: intensity x 3
    u.outParams[3] = o.vignetteSmoothness;
    set3(u.colorFilter, o.colorFilter, o.vignetteRounded ? 1.0f : 0.0f);
    set3(u.vignetteColor, o.vignetteColor, th > 0 ? (float)tw / (float)th : 1.0f);
    u.viewportInfo[0] = o.vignetteCenter[0];
    u.viewportInfo[1] = 1.0f - o.vignetteCenter[1];
    u.viewportInfo[2] = tw > 0 ? 1.0f / (float)tw : 0;
    u.viewportInfo[3] = th > 0 ? 1.0f / (float)th : 0;
    const float knee = bloom.threshold * bloom.knee;
    u.bloomParams[0] = bloom.threshold;
    u.bloomParams[1] = knee > 1e-4f ? knee : 1e-4f;
    u.bloomParams[2] = bloom.clamp;
    u.bloomParams[3] = bloom.scatter < 0 ? 0 : bloom.scatter > 1 ? 1 : bloom.scatter;
    for (int i = 0; i < 3; i++) u.bloomTint[i] = bloom.tint[i] * bloom.intensity;
    const bool lut = o.lut && o.lut <= g_tex.size() && g_tex[o.lut - 1].used && o.lutSize > 1;
    u.grade[0] = o.display ? (lut ? 2.0f : 3.0f) : lut ? 1.0f : 0.0f;
    u.grade[1] = (float)o.lutSize;
    u.grade[2] = o.time;
    u.grade[3] = (float)th;
    u.chroma[0] = o.chromaticAberration;
    memcpy(u.distortion, o.distortion, sizeof u.distortion);
    memcpy(u.distortionCenter, o.distortionCenter, sizeof u.distortionCenter);
    u.grain[0] = o.grain[0];
    u.grain[1] = o.grain[1];
    u.grain[2] = o.grain[2] > 0.5f ? o.grain[2] : 0.5f;

    // fixed state of every post pass: no vertices, no depth / stencil, no blending, the post shaders
    DkShader const* shaders[] = {&g_postVsh, &g_postFsh};
    dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
    dkCmdBufBindVtxAttribState(g_cmd, nullptr, 0);
    DkRasterizerState rs;
    dkRasterizerStateDefaults(&rs);
    rs.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(g_cmd, &rs);
    DkDepthStencilState dss;
    dkDepthStencilStateDefaults(&dss);
    dss.depthTestEnable = 0;
    dss.depthWriteEnable = 0;
    dss.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(g_cmd, &dss);
    g_stencil = StencilMode::Off;
    bindBlend(Blend::None, 0xF);
    DkGpuAddr ubo = dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize + kShadowUboSize;
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Fragment, 0, ubo, kPostUboSize);
    bindTex3D(2, o.curve);
    if (lut) dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 6, dkMakeTextureHandle(o.lut, samplerIndex(Filter::Linear, Wrap::Clamp)));
    else bindTex3D(6, g_white);

    // (no Tex reference: creating textures below may grow g_tex)
    const int srcW = g_tex[hdr - 1].w, srcH = g_tex[hdr - 1].h;
    // passes reading the depth: AO into the image (before the fog), then full-resolution copies (`cur`)
    TextureId cur = hdr;
    const bool hasDepth = view && g_tex[hdr - 1].dsMem;
    const PostPasses3D* pp = passes && hasDepth ? passes : nullptr;
    const bool dof = pp && (pp->depthOfField.mode == 1 || pp->depthOfField.mode == 2);
    const bool motion = pp && pp->motionBlur.intensity > 0;
    const bool panini = pp && pp->panini.distance > 0 && view->projection[15] < 0.5f;
    if (!motion) cam().passes.motionValid = false;
    if (pp && (pp->ssao.enabled || dof || motion) && !bindViewDepth(hdr, srcW, srcH, *view, u)) pp = nullptr;
    if (pp && pp->ssao.enabled) ambientOcclusion(hdr, srcW, srcH, pp->ssao, u);
    if (fog && fog->enabled && hasDepth) volumetricFog(hdr, srcW, srcH, *view, *fog, u);
    if (pp && (dof || motion || panini)) {
        if (fog && fog->enabled) bindViewDepth(hdr, srcW, srcH, *view, u);  // the fog left its own matrices
        ensurePassImages(srcW, srcH, dof);
        PassChain& P = cam().passes;
        int next = 0;
        auto out = [&]() { return P.full[next]; };
        if (dof && P.full[0] && P.half[0] && P.half[1]) {
            depthOfField(cur, out(), srcW, srcH, pp->depthOfField, u);
            cur = out(), next ^= 1;
        }
        if (motion && P.full[0]) {
            const MotionBlur3D& m = pp->motionBlur;
            if (!P.motionValid || m.reset) memcpy(P.prevViewProj, u.viewProj, sizeof P.prevViewProj);
            memcpy(u.prevViewProj, P.prevViewProj, sizeof u.prevViewProj);
            u.motion[0] = m.intensity, u.motion[1] = m.clamp, u.motion[2] = (float)(m.samples < 1 ? 1 : m.samples > 12 ? 12 : m.samples);
            postPass(out(), srcW, srcH, cur, 0, u, 19);
            cur = out(), next ^= 1;
            memcpy(P.prevViewProj, u.viewProj, sizeof P.prevViewProj);
            P.motionValid = true;
        }
        if (panini && P.full[0]) {
            // URP's Panini parameters: view extents, distance, crop-to-fit scale
            const float extY = 1.0f / view->projection[5], extX = 1.0f / view->projection[0];
            const float d = pp->panini.distance, viewDist = 1 + d;
            const float cylDistMinusD = 1.0f / sqrtf(extX * extX + 1), cylDist = cylDistMinusD + d;
            const float cropX = extX * cylDistMinusD * (viewDist / cylDist), cropY = extY * cylDistMinusD * (viewDist / cylDist);
            float scaleF = cropX / extX < cropY / extY ? cropX / extX : cropY / extY;
            scaleF = scaleF < 0 ? 0 : scaleF > 1 ? 1 : scaleF;
            u.panini[0] = extX, u.panini[1] = extY, u.panini[2] = d, u.panini[3] = 1 + (scaleF - 1) * pp->panini.cropToFit;
            postPass(out(), srcW, srcH, cur, 0, u, 20);
            cur = out(), next ^= 1;
        }
    }
    if (ex && ex->enabled) {
        ExposureChain& E = cam().exposure;
        static const int kSizes[4] = {64, 16, 4, 1};
        if (!E.lum[0]) {
            for (int i = 0; i < 4; i++) E.lum[i] = makeRenderTexture(kSizes[i], kSizes[i], Filter::Linear, Format::RGBA16F, false);
            for (int i = 0; i < 2; i++) E.hist[i] = makeRenderTexture(1, 1, Filter::Nearest, Format::RGBA16F, false);
            E.valid = false;
        }
        bindTex3D(3, g_white);
        u.exposureParams[0] = ex->centerWeighted ? 1.0f : 0.0f;
        u.exposureParams[1] = srcH > 0 ? (float)srcW / (float)srcH : 1.0f;
        postPass(E.lum[0], 64, 64, cur, 0, u, 5);
        for (int i = 1; i < 4; i++) postPass(E.lum[i], kSizes[i], kSizes[i], E.lum[i - 1], 0, u, 6);
        const float lo = ex->limitMin < ex->limitMax ? ex->limitMin : ex->limitMax;
        const float hi = ex->limitMin < ex->limitMax ? ex->limitMax : ex->limitMin;
        u.exposureParams[0] = -2.4739312f;  // log2(0.18)
        u.exposureParams[1] = ex->compensation;
        u.exposureParams[2] = lo;
        u.exposureParams[3] = hi;
        u.exposureAdapt[0] = ex->deltaTime < 0 ? 0 : ex->deltaTime > 0.25f ? 0.25f : ex->deltaTime;
        u.exposureAdapt[1] = ex->speedDarkToLight > 0.01f ? ex->speedDarkToLight : 0.01f;
        u.exposureAdapt[2] = ex->speedLightToDark > 0.01f ? ex->speedLightToDark : 0.01f;
        u.exposureAdapt[3] = E.valid && !ex->reset ? 1.0f : 0.0f;
        const TextureId prev = E.hist[E.read], next = E.hist[E.read ^ 1];
        postPass(next, 1, 1, E.lum[3], prev, u, 7);
        E.read ^= 1;
        E.valid = true;
        dkCmdBufBarrier(g_cmd, DkBarrier_Fragments, DkInvalidateFlags_Image);
        dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 3, dkMakeTextureHandle(next, samplerIndex(Filter::Nearest, Wrap::Clamp)));
        u.exposureOn[0] = 1;
    } else {
        bindTex3D(3, g_white);
    }

    TextureId bloomTex = 0;
    if (bloom.intensity > 0) ensureBloomChain(srcW, srcH);
    if (bloom.intensity > 0 && cam().bloom.levels > 0) {
        const BloomChain& B = cam().bloom;
        auto size = [&](int i, int& w, int& hh) { w = g_tex[B.down[i] - 1].w, hh = g_tex[B.down[i] - 1].h; };
        int w, hh;
        size(0, w, hh);
        postPass(B.down[0], w, hh, cur, 0, u, 0);
        for (int i = 1; i < B.levels; i++) {
            size(i, w, hh);
            postPass(B.down[i], w, hh, B.down[i - 1], 0, u, 1);
        }
        TextureId lower = B.down[B.levels - 1];
        for (int i = B.levels - 2; i >= 0; i--) {
            size(i, w, hh);
            postPass(B.up[i], w, hh, lower, B.down[i], u, 2);
            lower = B.up[i];
        }
        bloomTex = lower;
        u.bloomTint[3] = 1;
    }
    TextureId& fxaaRT = cam().fxaa;
    if (fxaa) {
        if (fxaaRT && (g_tex[fxaaRT - 1].w != tw || g_tex[fxaaRT - 1].h != th)) destroyTexture(fxaaRT), fxaaRT = 0;
        if (!fxaaRT) fxaaRT = makeRenderTexture(tw, th, Filter::Linear, Format::RGBA8, false);
    }
    if (fxaa && fxaaRT) {
        postPass(fxaaRT, tw, th, cur, bloomTex, u, 3);
        postPass(target, tw, th, fxaaRT, 0, u, 4);
    } else {
        postPass(target, tw, th, cur, bloomTex, u, 3);
    }

    // back to the caller's target in 2D state
    g_targetW = tw;
    g_targetH = th;
    bind2D();
    bindStencil();
    g_boundValid = false;
    g_fragMode = g_fragCutoff = -1;
}

// ---------------------------------------------------------------- reflection probe maps, image passes

namespace {

void dropImages(TextureId* t, int n) {
    for (int i = 0; i < n; i++)
        if (t[i]) destroyTexture(t[i]), t[i] = 0;
}

CameraImages& cam() {
    if (!g_cam) useHistory(0);
    g_cam->lastFrame = g_frame;
    return *g_cam;
}

// images of cameras that drew no pass for ~5 s (beginFrame)
void dropUnusedHistories() {
    for (size_t i = 0; i < g_cameras.size();) {
        CameraImages* c = g_cameras[i];
        if (g_frame - c->lastFrame < 300) {
            i++;
            continue;
        }
        dropImages(c->bloom.down, 8), dropImages(c->bloom.up, 8), dropImages(&c->fxaa, 1), dropImages(&c->upscaled, 1);
        dropImages(c->exposure.lum, 4), dropImages(c->exposure.hist, 2);
        dropImages(&c->fog.march, 1), dropImages(c->fog.hist, 2);
        dropImages(c->passes.full, 2), dropImages(c->passes.half, 2), dropImages(&c->passes.ao, 1);
        dropImages(&c->image.trace, 1), dropImages(c->image.ssr, 2), dropImages(c->image.taa, 2);
        if (g_cam == c) g_cam = nullptr;
        delete c;
        g_cameras.erase(g_cameras.begin() + (long)i);
    }
}

void bindPassShaders(const DkShader& fsh) {
    DkShader const* shaders[] = {&g_postVsh, &fsh};
    dkCmdBufBindShaders(g_cmd, DkStageFlag_GraphicsMask, shaders, 2);
}
// the fixed state of post passes outside postProcess (probe maps, imagePasses): post shaders, no vertices / depth / blending
void beginProbePasses() {
    if (g_in3D) end3D();
    flush();
    bindPassShaders(g_postFsh);
    dkCmdBufBindVtxAttribState(g_cmd, nullptr, 0);
    DkRasterizerState rs;
    dkRasterizerStateDefaults(&rs);
    rs.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(g_cmd, &rs);
    DkDepthStencilState dss;
    dkDepthStencilStateDefaults(&dss);
    dss.depthTestEnable = 0;
    dss.depthWriteEnable = 0;
    dss.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(g_cmd, &dss);
    g_stencil = StencilMode::Off;
    bindBlend(Blend::None, 0xF);
    DkGpuAddr ubo = dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize + kShadowUboSize;
    dkCmdBufBindUniformBuffer(g_cmd, DkStage_Fragment, 0, ubo, kPostUboSize);
}
void endProbePasses() {
    bind2D();
    bindStencil();
    g_boundValid = false;
    g_fragMode = g_fragCutoff = -1;
}
} // namespace

void resolveMultisample() {
    if (g_msActive < 0) return;
    const MsImage m = g_msImages[(size_t)g_msActive];
    g_msActive = -1;
    beginProbePasses();
    bindPassShaders(g_resolveFsh);
    bindMultisample(1);
    DkDepthStencilState dss;
    dkDepthStencilStateDefaults(&dss);
    dss.depthTestEnable = 1;
    dss.depthWriteEnable = 1;
    dss.depthCompareOp = DkCompareOp_Always;
    dss.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(g_cmd, &dss);
    bindPostTarget(g_msTarget, m.w, m.h);
    const float u[4] = {(float)m.w, (float)m.h, (float)m.samples, 0};
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize + kShadowUboSize, kPostUboSize, 0, sizeof u, u);
    const uint32_t near = samplerIndex(Filter::Nearest, Wrap::Clamp);
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 0, dkMakeTextureHandle(m.color, near));
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 1, dkMakeTextureHandle(m.depth, near));
    dkCmdBufDraw(g_cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    g_stats.drawCalls++;
    endProbePasses();
    beginTarget(g_msTarget, m.w, m.h, g_msView);
}

namespace {

void dropMsImages() {
    for (size_t i = 0; i < g_msImages.size();) {
        if (g_frame - g_msImages[i].lastFrame < 300) {
            i++;
            continue;
        }
        destroyTexture(g_msImages[i].color);  // (with its depth alias)
        g_msImages.erase(g_msImages.begin() + (long)i);
    }
}

// one pass into level k's rect of the probe map
void probePass(TextureId probe, int level, TextureId src, PostUbo& u, float mode) {
    const int W = g_tex[probe - 1].w;
    const int w = W >> level, h = w / 2, y = W - 2 * h;
    bindPostTarget(probe, W, W, false);
    DkViewport vp = {0.0f, (float)y, (float)w, (float)h, 0.0f, 1.0f};
    dkCmdBufSetViewports(g_cmd, 0, &vp, 1);
    DkScissor sc = {0, (uint32_t)y, (uint32_t)w, (uint32_t)h};
    dkCmdBufSetScissors(g_cmd, 0, &sc, 1);
    u.texel[2] = mode;
    u.probeInfo[0] = (float)level;
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize + kShadowUboSize, kPostUboSize, 0, sizeof u, &u);
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 0, dkMakeTextureHandle(src, samplerIndex(Filter::Linear, Wrap::Clamp)));
    dkCmdBufDraw(g_cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    g_stats.drawCalls++;
}
bool probeMapOk(TextureId t) { return t && t <= g_tex.size() && g_tex[t - 1].used && g_tex[t - 1].render && g_tex[t - 1].w >= 64; }

// forward / up of the cube faces +X -X +Y -Y +Z -Z
const float kFaceAxes[6][2][3] = {
    {{1, 0, 0}, {0, 1, 0}}, {{-1, 0, 0}, {0, 1, 0}}, {{0, 1, 0}, {0, 0, 1}},
    {{0, -1, 0}, {0, 0, -1}}, {{0, 0, 1}, {0, 1, 0}}, {{0, 0, -1}, {0, 1, 0}},
};

void imagePass(TextureId target, int w, int h, TextureId src, TextureId second, ImageUbo& u, float mode, bool blend) {
    bindPostTarget(target, w, h, false);
    if (blend) bindTransmittanceBlend();
    u.zParams[3] = mode;
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize + kShadowUboSize, kPostUboSize, 0, sizeof u, &u);
    const uint32_t lin = samplerIndex(Filter::Linear, Wrap::Clamp);
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 0, dkMakeTextureHandle(src ? src : g_white, lin));
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 1, dkMakeTextureHandle(second ? second : g_white, lin));
    dkCmdBufDraw(g_cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    g_stats.drawCalls++;
    if (blend) bindBlend(Blend::None, 0xF);
}
}  // namespace

void bakeGradingLut(TextureId target, int n, const GradingLut& g) {
    if (!g_inFrame || g_inShadow || n < 2 || !target || target > g_tex.size() || !g_tex[target - 1].used || !g_tex[target - 1].render) return;
    struct LutUbo {  // lut_fsh.glsl Grade
        float size[4], params[4], balance[4], filter[4], mixer[3][4], shadows[4], midtones[4], highlights[4], limits[4];
        float lift[4], gamma[4], gain[4], splitShadows[4], splitHighlights[4], modes[4], lookup[4];
    } u;
    static_assert(sizeof(LutUbo) <= kPostUboSize, "LUT UBO");
    memset(&u, 0, sizeof u);
    u.size[0] = (float)n, u.size[1] = g.display ? 1 : 0;
    u.params[0] = g.exposure, u.params[1] = g.contrast, u.params[2] = g.saturation, u.params[3] = g.hueShift;
    set3(u.balance, g.balance, g.whiteBalance ? 1 : 0);
    set3(u.filter, g.filter, 1);
    for (int i = 0; i < 3; i++) set3(u.mixer[i], g.mixer[i], 0);
    set3(u.shadows, g.shadows, g.tones ? 1 : 0), set3(u.midtones, g.midtones, 0), set3(u.highlights, g.highlights, 0);
    memcpy(u.limits, g.limits, sizeof u.limits);
    set3(u.lift, g.lift, 0), set3(u.gamma, g.gamma, 0), set3(u.gain, g.gain, 0);
    set3(u.splitShadows, g.splitShadows, g.split ? 1 : 0), set3(u.splitHighlights, g.splitHighlights, g.splitBalance);
    u.modes[0] = (float)g.tonemapping, u.modes[1] = g.curves && g.rgbCurves ? 1 : 0, u.modes[2] = g.curves && g.hueCurves ? 1 : 0;
    u.lookup[0] = g.lookupContribution, u.lookup[1] = g.lookup && g.lookupWidth > 0 && g.lookupHeight > 1 ? 1 : 0;
    if (u.lookup[1] > 0) u.lookup[2] = 1.0f / (float)g.lookupWidth, u.lookup[3] = 1.0f / (float)g.lookupHeight;
    beginProbePasses();
    bindPassShaders(g_lutFsh);
    bindPostTarget(target, n * n, n, false);
    dkCmdBufPushConstants(g_cmd, dkMemBlockGetGpuAddr(g_ubo3dMem) + kFrameUboSize + kDrawUboSize + kShadowUboSize, kPostUboSize, 0, sizeof u, &u);
    const uint32_t lin = samplerIndex(Filter::Linear, Wrap::Clamp);
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 0, dkMakeTextureHandle(g.curves ? g.curves : g_white, lin));
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 1, dkMakeTextureHandle(g.lookup ? g.lookup : g_white, lin));
    dkCmdBufDraw(g_cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
    g_stats.drawCalls++;
    dkCmdBufBarrier(g_cmd, DkBarrier_Fragments, DkInvalidateFlags_Image);
    endProbePasses();
}

void imagePasses(TextureId hdr, const View3D& view, const ImagePasses3D& p) {
    if (!g_inFrame || g_inShadow || !hdr || hdr > g_tex.size() || !g_tex[hdr - 1].used || !g_tex[hdr - 1].dsMem) return;
    const int w = g_tex[hdr - 1].w, h = g_tex[hdr - 1].h;
    const bool ssr = p.reflections.enabled && p.reflections.intensity > 0, taa = p.taa.enabled;
    const bool contact = p.contactShadows.enabled && p.contactShadows.opacity > 0;
    const bool fog = p.fog && p.fog->enabled;
    if (!ssr && !taa && !contact && !fog && !p.ssao.enabled && p.decalCount <= 0) return;
    beginProbePasses();
    PostUbo post;
    memset(&post, 0, sizeof post);
    if (!bindViewDepth(hdr, w, h, view, post)) return endProbePasses();
    ImageUbo u;
    memset(&u, 0, sizeof u);
    memcpy(u.viewProj, post.viewProj, sizeof u.viewProj);
    memcpy(u.invViewProj, post.invViewProj, sizeof u.invViewProj);
    memcpy(u.zParams, post.zParams, sizeof u.zParams);
    u.size[0] = 1.0f / (float)w, u.size[1] = 1.0f / (float)h, u.size[2] = (float)w, u.size[3] = (float)h;
    ImageChain& C = cam().image;
    if (C.w != w || C.h != h) {
        dropImages(&C.trace, 1), dropImages(C.ssr, 2), dropImages(C.taa, 2);
        C.w = w, C.h = h, C.ssrValid = C.taaValid = false;
    }
    if (p.reset) C.ssrValid = C.taaValid = false;
    if (!ssr) C.ssrValid = false;
    if (!taa) C.taaValid = false;

    if (p.decalCount > 0) {
        bindPassShaders(g_imageFsh);
        for (int i = 0; i < p.decalCount; i++) {
            const Decal3D& d = p.decals[i];
            bindTex3D(2, d.texture);
            memcpy(u.p[0], d.rows, sizeof d.rows);
            set3(u.p[3], d.forward, d.linearTexture ? 1.0f : 0.0f);
            u.p[4][0] = d.angleStart, u.p[4][1] = d.angleEnd, u.p[4][2] = d.opacity;
            u.p[5][0] = d.uvScale[0], u.p[5][1] = d.uvScale[1], u.p[5][2] = d.uvOffset[0], u.p[5][3] = d.uvOffset[1];
            memcpy(u.p[6], d.color, sizeof d.color);
            imagePass(hdr, w, h, 0, 0, u, 0, true);
        }
    }
    if (p.ssao.enabled) {
        bindPassShaders(g_postFsh);
        ambientOcclusion(hdr, w, h, p.ssao, post);
    }
    if (contact) {
        const ContactShadows3D& c = p.contactShadows;
        bindPassShaders(g_imageFsh);
        u.p[0][0] = c.length > 0 ? c.length : 0, u.p[0][1] = c.opacity < 1 ? c.opacity : 1, u.p[0][2] = c.thickness > 1e-3f ? c.thickness : 1e-3f;
        u.p[0][3] = (float)(c.samples < 1 ? 1 : c.samples > 64 ? 64 : c.samples);
        set3(u.p[1], c.lightDirection, 0);
        u.p[2][0] = c.maxDistance > 0 ? c.maxDistance : 0, u.p[2][1] = c.fadeDistance > 1e-3f ? c.fadeDistance : 1e-3f;
        imagePass(hdr, w, h, 0, 0, u, 1, true);
    }
    if (ssr) {
        const ScreenSpaceReflections3D& s = p.reflections;
        if (!C.trace) C.trace = makeRenderTexture(w, h, Filter::Linear, Format::RGBA16F, false);
        for (TextureId& t : C.ssr)
            if (!t) t = makeRenderTexture(w, h, Filter::Linear, Format::RGBA16F, false), C.ssrValid = false;
        if (C.trace && C.ssr[0] && C.ssr[1]) {
            const float keep = s.accumulation < 0 ? 0 : s.accumulation > 0.98f ? 0.98f : s.accumulation;
            const float intensity = s.intensity < 1 ? s.intensity : 1;
            bindPassShaders(g_imageFsh);
            u.p[0][0] = intensity, u.p[0][1] = s.maxDistance > 0.1f ? s.maxDistance : 0.1f;
            u.p[0][2] = (float)(s.steps < 1 ? 1 : s.steps > 64 ? 64 : s.steps), u.p[0][3] = s.thickness > 1e-3f ? s.thickness : 1e-3f;
            u.p[1][0] = s.minSurfaceUp, u.p[1][1] = s.fresnelPower > 0 ? s.fresnelPower : 0, u.p[1][2] = s.edgeFade > 0 ? s.edgeFade : 0;
            u.p[1][3] = keep > 0 ? (float)(C.frame++ & 63) : 0;
            imagePass(C.trace, w, h, hdr, 0, u, 2, false);
            memcpy(u.prevViewProj, C.prevViewProj, sizeof u.prevViewProj);
            u.p[0][0] = keep, u.p[0][1] = C.ssrValid && keep > 0 ? 1.0f : 0.0f;
            const TextureId next = C.ssr[C.ssrRead ^ 1];
            imagePass(next, w, h, C.trace, C.ssr[C.ssrRead], u, 3, false);
            C.ssrRead ^= 1;
            C.ssrValid = true;
            u.p[0][0] = intensity;
            imagePass(hdr, w, h, next, 0, u, 4, true);
        }
    }
    if (fog) {
        bindPassShaders(g_postFsh);
        bindTex3D(3, g_white);
        volumetricFog(hdr, w, h, view, *p.fog, post);
        bindViewDepth(hdr, w, h, view, post);
    }
    const float jitter[2] = {p.taa.jitter[0] * 0.5f, p.taa.jitter[1] * -0.5f};  // uv, y down
    if (taa) {
        for (TextureId& t : C.taa)
            if (!t) t = makeRenderTexture(w, h, Filter::Linear, Format::RGBA16F, false), C.taaValid = false;
        if (C.taa[0] && C.taa[1]) {
            bindPassShaders(g_imageFsh);
            memcpy(u.prevViewProj, C.prevViewProj, sizeof u.prevViewProj);
            u.p[0][0] = p.taa.blend < 0 ? 0 : p.taa.blend > 0.98f ? 0.98f : p.taa.blend;
            u.p[0][1] = p.taa.varianceClamp > 0.1f ? p.taa.varianceClamp : 0.1f, u.p[0][3] = C.taaValid ? 1.0f : 0.0f;
            u.p[1][0] = jitter[0], u.p[1][1] = jitter[1], u.p[1][2] = C.prevJitter[0], u.p[1][3] = C.prevJitter[1];
            const TextureId next = C.taa[C.taaRead ^ 1];
            imagePass(next, w, h, hdr, C.taa[C.taaRead], u, 5, false);
            C.taaRead ^= 1;
            C.taaValid = true;
            // back into the image (Unity's linear sharpness -> stops (0 .. 2.5) -> 2^-stops)
            const float s = p.taa.sharpening;
            u.p[0][0] = s > 0 ? powf(2, -(1 - (s < 1 ? s : 1)) * 2.5f) : 0;
            imagePass(hdr, w, h, next, 0, u, 6, false);
        }
    }
    memcpy(C.prevViewProj, u.viewProj, sizeof C.prevViewProj);
    C.prevJitter[0] = taa ? jitter[0] : 0, C.prevJitter[1] = taa ? jitter[1] : 0;
    endProbePasses();
}

void upscale(TextureId source, UpscaleFilter filter, float sharpness) {
    if (!g_inFrame || g_inShadow || !source || source > g_tex.size() || !g_tex[source - 1].used) return;
    const TextureId target = g_target;
    const int tw = g_targetW, th = g_targetH, w = g_tex[source - 1].w, h = g_tex[source - 1].h;
    const TextureId src = g_tex[source - 1].rgba8 ? source + kSrgbViews : source;  // filtered as linear colors
    beginProbePasses();
    bindPassShaders(g_imageFsh);
    ImageUbo u;
    memset(&u, 0, sizeof u);
    u.size[0] = 1.0f / (float)w, u.size[1] = 1.0f / (float)h, u.size[2] = (float)w, u.size[3] = (float)h;
    const float encode = target == 0 || g_tex[target - 1].rgba8 ? 1.0f : 0.0f;
    TextureId& big = cam().upscaled;
    if (filter == UpscaleFilter::FSR) {
        if (big && (g_tex[big - 1].w != tw || g_tex[big - 1].h != th)) dropImages(&big, 1);
        if (!big) big = makeRenderTexture(tw, th, Filter::Linear, Format::RGBA8_sRGB, false);
    }
    if (filter == UpscaleFilter::FSR && big) {
        imagePass(big, tw, th, src, 0, u, 9, false);
        u.size[0] = 1.0f / (float)tw, u.size[1] = 1.0f / (float)th, u.size[2] = (float)tw, u.size[3] = (float)th;
        u.p[0][0] = powf(2, -(1 - (sharpness < 0 ? 0 : sharpness > 1 ? 1 : sharpness)) * 2.5f);
        u.p[1][0] = encode;
        imagePass(target, tw, th, big, 0, u, 6, false);
    } else {
        u.p[1][0] = encode;
        imagePass(target, tw, th, src, 0, u, filter == UpscaleFilter::Point ? 8 : 7, false);
    }
    g_targetW = tw, g_targetH = th;
    endProbePasses();
}

TextureId createProbeMap(int size) {
    int s = size < 64 ? 64 : size > 512 ? 512 : size;
    s &= ~31;  // kProbeLevels3D levels halving down to 2 rows
    return makeRenderTexture(2 * s, 2 * s, Filter::Linear, Format::RGBA16F, false);
}

void probeFaceView(int face, const float position[3], float view[16]) {
    const float* f = kFaceAxes[face < 0 ? 0 : face > 5 ? 5 : face][0];
    const float* up = kFaceAxes[face < 0 ? 0 : face > 5 ? 5 : face][1];
    const float r[3] = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
    // rows: right, up, -forward (views look along -z)
    for (int c = 0; c < 3; c++) view[c * 4] = r[c], view[c * 4 + 1] = up[c], view[c * 4 + 2] = -f[c], view[c * 4 + 3] = 0;
    view[12] = -(r[0] * position[0] + r[1] * position[1] + r[2] * position[2]);
    view[13] = -(up[0] * position[0] + up[1] * position[1] + up[2] * position[2]);
    view[14] = f[0] * position[0] + f[1] * position[1] + f[2] * position[2];
    view[15] = 1;
}

void probeStoreFace(TextureId probe, int face, TextureId faceTexture) {
    if (!g_inFrame || g_inShadow || !probeMapOk(probe) || !faceTexture || faceTexture > g_tex.size() || !g_tex[faceTexture - 1].used) return;
    beginProbePasses();
    PostUbo u;
    memset(&u, 0, sizeof u);
    const float origin[3] = {0, 0, 0};
    float view[16], proj[16];
    probeFaceView(face, origin, view);
    perspective(1.5707963f, 1, 0.1f, 100, proj);
    mul4(proj, view, u.viewProj);
    probePass(probe, 0, faceTexture, u, 21);
    endProbePasses();
}

void probeStoreCube(TextureId probe, TextureId cube) {
    if (!g_inFrame || g_inShadow || !probeMapOk(probe) || !isCubeTexture(cube)) return;
    beginProbePasses();
    dkCmdBufBindTexture(g_cmd, DkStage_Fragment, 7, dkMakeTextureHandle(cube, kCubeSampler));
    PostUbo u;
    memset(&u, 0, sizeof u);
    // the cube's level whose texels match the panorama's (a 90 degree face = a quarter of its width)
    const float lod = log2f((float)g_tex[cube - 1].w / ((float)g_tex[probe - 1].w / 4));
    u.probeInfo[1] = lod > 0 ? lod : 0;
    probePass(probe, 0, g_white, u, 24);
    endProbePasses();
}

void probeStorePanorama(TextureId probe, TextureId panorama) {
    if (!g_inFrame || g_inShadow || !probeMapOk(probe) || !panorama || panorama > g_tex.size() || !g_tex[panorama - 1].used) return;
    const Tex& t = g_tex[panorama - 1];
    beginProbePasses();
    PostUbo u;
    memset(&u, 0, sizeof u);
    u.probeInfo[1] = t.half ? 1.0f : 0.0f;
    u.probeInfo[2] = (float)t.w / (float)g_tex[probe - 1].w;  // source texels per map texel
    probePass(probe, 0, panorama, u, 25);
    endProbePasses();
}

void probeFilter(TextureId probe) {
    if (!g_inFrame || g_inShadow || !probeMapOk(probe)) return;
    beginProbePasses();
    PostUbo u;
    memset(&u, 0, sizeof u);
    for (int k = 1; k < kProbeLevels3D - 1; k++) probePass(probe, k, probe, u, 22);
    probePass(probe, kProbeLevels3D - 1, probe, u, 23);
    endProbePasses();
}

}  // namespace gfx
}  // namespace nxk
