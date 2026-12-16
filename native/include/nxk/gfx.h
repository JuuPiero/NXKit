// NXKit - 2D GPU layer on deko3d: one screen (the swapchain), textures, render textures, a streamed
// triangle batcher with blend modes, scissor and stencil masks, and framebuffer read-back.
//
// Coordinates: target pixels, origin top-left, y down. Texture rows are stored top-down (row 0 =
// v 0). Colors are premultiplied RGBA bytes (0xAABBGGRR in memory order R, G, B, A).
#pragma once
#include <cstddef>
#include <cstdint>

namespace nxk {
namespace gfx {

struct Vertex {
    float x, y, u, v;
    uint32_t color;  // bytes R, G, B, A (premultiplied)
};
static_assert(sizeof(Vertex) == 20, "vertex layout");

enum class Blend : uint8_t { Normal, Add, Multiply, Screen, None, Min, Max, Subtract, Erase };
enum class Filter : uint8_t { Nearest, Linear };
enum class Wrap : uint8_t { Clamp, Repeat, Mirror };
enum class StencilMode : uint8_t { Off, Test, WriteIncr, WriteDecr };
// render textures: RGBA16F = HDR (linear values above 1), RGBA8_sRGB = linear colors clamped to 0..1 (stored as sRGB bytes)
enum class Format : uint8_t { RGBA8, RGBA16F, RGBA8_sRGB };

using TextureId = uint32_t;  // 0 = none (draws the white texture)

struct Config {
    int width = 1280, height = 720;  // framebuffer size
    uint32_t vertexBytes = 4u << 20;   // stream space per frame in flight
    uint32_t indexBytes = 1u << 20;
    uint32_t commandBytes = 1u << 20;
    uint32_t instanceBytes = 4u << 20;  // gfx3d.h uploadInstances, per frame in flight (80 bytes per instance; allocated at the first upload)
};

bool init(const Config& c = {});
void shutdown();
int screenWidth();
int screenHeight();

// textures: RGBA8 pixels, rows top-down; `premultiplied` = colors already multiplied by alpha. `levels` > 1: `rgba` goes
// on with the mip levels (each side halved, rounded down, at least 1), sampled trilinear with 4x anisotropy
TextureId createTexture(int w, int h, const void* rgba, bool premultiplied, Filter f = Filter::Linear, Wrap wrap = Wrap::Clamp, int levels = 1);
// half floats (RGBA16F, linear colors, rows top-down): HDR images
TextureId createHalfTexture(int w, int h, const void* rgba16f, Filter f = Filter::Linear, Wrap wrap = Wrap::Clamp);
void updateTexture(TextureId t, const void* rgba);  // whole image (every level), same size
// cube texture for samplerCube (faces +X -X +Y -Y +Z -Z of a right-handed direction, rows top-down = GL's t from 0).
// `data`: every mip level from size x size down, the 6 faces of each (levels <= 1 + log2(size); level sizes halve,
// rounded down). RGBA8: `srgb` = the sampler returns linear values; RGBA16F = half floats (linear). Trilinear, clamped
TextureId createCubeTexture(int size, int levels, Format format, bool srgb, const void* data);
void updateCubeTexture(TextureId t, const void* data);  // every level again, same size
size_t cubeTextureBytes(int size, int levels, Format format);  // what `data` holds
bool isCubeTexture(TextureId t);
void setSampler(TextureId t, Filter f, Wrap wrap);
TextureId createRenderTexture(int w, int h, Filter f = Filter::Linear, Format format = Format::RGBA8);
void destroyTexture(TextureId t);
int textureWidth(TextureId t);
int textureHeight(TextureId t);
size_t textureBytes();

// the pixels (x, y, w, h: rows top-down) of a texture / render texture, 0 = the screen (inside a frame: what was drawn
// so far, else the last frame presented) as RGBA8 into `out` (w * h * 4 bytes; half floats are encoded to sRGB). Waits
// for the GPU. False for cube / depth textures or a rectangle outside the image
bool readTexture(TextureId t, int x, int y, int w, int h, void* out);
// the same as 4 floats per pixel: the stored values (RGBA16F: linear light; RGBA8: 0..1)
bool readTextureFloat(TextureId t, int x, int y, int w, int h, float* out);
// the whole image of `from` (0 = the screen) into the render texture `to` (same size and format), inside a frame
bool copyTexture(TextureId from, TextureId to);
bool isHalfTexture(TextureId t);  // RGBA16F: linear colors
bool isLinearTexture(TextureId t);  // RGBA16F or RGBA8_sRGB: samples read as linear colors

// frame
void setSwapInterval(int vblanks);  // each image is shown for this many vertical blanks (1 = 60 fps)
void beginFrame();
// target: 0 = the screen. `view` = world rectangle shown in the w x h viewport (x, y, w, h; y down)
void beginTarget(TextureId target, int w, int h, const float view[4]);
// beginTarget with multisampling (samples 2 / 4 / 8): draws go to a shared multisampled color + depth image of the
// target's format until resolveMultisample() averages it into the target (the whole image: clear it first, the target's
// old content is lost) and begins the target again; its depth = the first sample's. false = the target was begun without
bool beginMultisample(TextureId target, int w, int h, const float view[4], int samples);
void resolveMultisample();
void clear(float r, float g, float b, float a, bool stencil);
void clearDepth();  // depth to 1, stencil to 0 (the color stays)
void setScissor(const int* rect /* x, y, w, h in target pixels, null = off */);
void setStencil(StencilMode mode, uint8_t ref);
// texels whose alpha x vertex alpha is below `cutoff` are discarded (0 = off): shaped stencil masks
void setAlphaCutoff(float cutoff);
// triangles: `indices` index into `vertices` (copied into the stream)
void draw(const Vertex* vertices, uint32_t vertexCount, const uint16_t* indices, uint32_t indexCount,
          TextureId texture, Blend blend, uint8_t colorMask = 0xF);
void endFrame();  // submits and presents

// ---- app fragment shaders for 2D batches
using SpriteShaderId = uint32_t;  // 0 = the built-in sprite shader
// a fragment shader compiled by uam (its bytes, copied). Inputs: location 0 = the vertex uv, 1 = the vertex color
// (premultiplied), 2 = the position in target pixels (origin top-left), 3 = the same as 0..1 of the target.
// Samplers at bindings 0..7 (0 = the draw's texture), its uniforms in one std140 block at binding 1. Output
// premultiplied. 0 when the bytes aren't a shader.
SpriteShaderId createSpriteShader(const void* code, uint32_t size);
// the shader of the following draws (0 = built-in) with its block data (copied, at most 4096 bytes) and the textures
// of bindings 1..; every call starts a new batch
void setSpriteShader(SpriteShaderId shader, const void* data = nullptr, uint32_t bytes = 0, const TextureId* textures = nullptr, int textureCount = 0);
// triangles whose quads each show their own sprite of the texture (tile maps drawn with an app shader): the app
// fragment shader also gets location 4 = the vertex's frame. Drawn at once (not batched); ignored without an app shader
struct VertexFramed {
    float x, y;
    float u, v;        // 0..1 over the quad's sprite (the app's convention)
    uint32_t color;    // bytes R, G, B, A (passed as is)
    float frame[4];    // the sprite in the texture: x, y of its top-left corner, width, height (0..1, v down)
};
static_assert(sizeof(VertexFramed) == 36, "vertex layout");
void drawFramed(const VertexFramed* vertices, uint32_t vertexCount, const uint16_t* indices, uint32_t indexCount,
                TextureId texture, Blend blend, uint8_t colorMask = 0xF);

// test screenshots: the screen as presented by the next endFrame, saved as a 24-bit BMP
void requestScreenshot(const char* path);

struct Stats {
    uint32_t drawCalls = 0, vertices = 0, indices = 0;
    float gpuWaitMs = 0;
};
const Stats& lastFrameStats();

}  // namespace gfx
}  // namespace nxk
