// NXKit - 3D layer of nxk::gfx (deko3d): static GPU meshes drawn with depth test inside a frame of gfx.h.
//
// A 3D pass sits between gfx::beginTarget and the 2D draws that follow it:
//   gfx::beginTarget(...); gfx::clear(..., true);   // also clears depth
//   gfx::begin3D(view);                              // optional sky, then meshes
//   gfx::drawMesh(mesh, draw); ...
//   gfx::end3D();                                    // 2D state restored (gfx::draw works again)
//
// Conventions: right-handed world, column-major 4 x 4 matrices (m[col * 4 + row]), clip z in [0, 1]
// (the device uses DepthZeroToOne: build projections with perspective() / orthographic()). Counter-
// clockwise triangles are front faces. Colors are linear; lighting is a metallic / roughness model with
// GGX specular (lights given as radiance: what reaches a surface facing the light, before the 1 / pi of
// the Lambert term). The image is written through the view's output transform (an optional per-channel
// curve texture, else the sRGB encoding), so 2D drawn afterwards is in display values as usual.
#pragma once
#include <nxk/gfx.h>

namespace nxk {
namespace gfx {

struct Vertex3D {
    float x, y, z;
    float nx, ny, nz;
    float u, v;  // multiplied by Draw3D::uvTransform; v 0 = the first row of the texture
};
static_assert(sizeof(Vertex3D) == 32, "vertex layout");

// colored triangles streamed per draw (drawColored): sprites, texts, package meshes in a 3D view
struct VertexColor3D {
    float x, y, z;
    float u, v;      // multiplied by Draw3D::uvTransform
    uint32_t color;  // bytes R, G, B, A: sRGB, straight alpha (multiplies Draw3D::color, linearized)
};
static_assert(sizeof(VertexColor3D) == 24, "vertex layout");

using MeshId = uint32_t;  // 0 = none

// a static mesh in GPU memory (copied: the arrays can be freed). Optional streams: `uv1` (vertexCount x 2 floats) = a
// second uv set (lightmapped draws, Draw3D::lightMap; app programs: inUv1), `colors` (vertexCount x 4 floats, linear) =
// vertex colors multiplying the material color (Draw3D::vertexColors; app programs: inColor)
MeshId createMesh(const Vertex3D* vertices, uint32_t vertexCount, const uint32_t* indices, uint32_t indexCount, const float* uv1 = nullptr, const float* colors = nullptr);
// a mesh whose vertices change every frame (CPU skinning, morphing): one vertex copy per frame in flight, written
// by updateMesh between gfx::beginFrame and the draws that use it; indices and uv1 fixed, colors written again by
// updateMesh when given (a mesh created with colors)
MeshId createDynamicMesh(uint32_t vertexCount, const uint32_t* indices, uint32_t indexCount, const float* uv1 = nullptr, const float* colors = nullptr);
void updateMesh(MeshId m, const Vertex3D* vertices, const float* colors = nullptr);
void destroyMesh(MeshId m);
size_t meshBytes();

enum class LightType : uint8_t { Directional, Point, Spot };

struct Light3D {
    LightType type = LightType::Directional;
    float position[3] = {0, 0, 0};
    float direction[3] = {0, 0, -1};  // where the light points (directional, spot)
    float color[3] = {1, 1, 1};       // radiance, linear
    float range = 10;                 // point / spot: 0 = unlimited
    float decay = 2;                  // point / spot: distance falloff exponent
    float spotOuter = 0.5f;           // spot: half angle of the cone (radians)
    float spotInner = 0.4f;           // spot: half angle of the full-intensity core
    // point / spot shadows: first tile of View3D::localShadowTiles (spot: 1 tile, point: 6 = faces +X -X +Y -Y +Z -Z),
    // -1 = none
    int shadowTile = -1;
};
constexpr int kMaxLights3D = 16;

// one cascade of the directional shadow: a part of the map covering a part of the view
struct ShadowCascade3D {
    float matrix[16];             // world -> the cascade's clip space (the shadow pass's viewProjection)
    float rect[4] = {0, 0, 1, 1}; // where it is in the map: x, y, width, height (0..1, y down like the viewport)
    float normalBias = 0.05f;     // receiver offset along its normal (world units)
    float depthBias = 0.0005f;    // compared depth offset (clip z)
    float penumbra = 0;           // quality 2: penumbra texels per unit of map depth (clip z): depth span x 2 tan(sun angle / 2) / texel
};
constexpr int kMaxShadowCascades3D = 4;

struct Shadow3D {
    TextureId map = 0;         // createShadowMap texture, 0 = no shadows
    int light = 0;             // index into View3D::lights of the light it darkens
    float strength = 1;        // 0..1
    bool soft = true;          // filtered (see quality), else one tap
    int quality = 0;           // soft filter: 0 = 3 x 3 taps, 1 = 16 Vogel taps (3 texels), 2 = contact hardening (PCSS-like)
    int cascadeCount = 1;      // smallest first: a point is shadowed by the first cascade holding it
    ShadowCascade3D cascades[kMaxShadowCascades3D];
};

// one tile of the point / spot shadow atlas (View3D::localShadowMap)
struct ShadowTile3D {
    float matrix[16];             // world -> the tile's clip space (the shadow pass's viewProjection)
    float rect[4] = {0, 0, 1, 1}; // where the tile is in the atlas: x, y, width, height (0..1, y down like the viewport)
    float strength = 1;           // 0..1
    float normalBias = 0.05f;     // receiver offset along its normal (world units)
    float depthBias = 0.02f;      // receiver offset towards the light (world units)
    bool soft = true;             // 3 x 3 filtered taps, else one
};
constexpr int kMaxShadowTiles3D = 16;

// ---- reflection probes: environments captured at a point. A probe map (createProbeMap) is one RGBA16F atlas: the
// equirectangular panorama (2 size x size, View3D::environment's layout: row 0 = up) and below it kProbeLevels3D - 1
// copies at half the size each, blurred for rough surfaces; the last level holds the irradiance / pi (what multiplies
// the albedo). Capture: for each face, render the scene from probeFaceView into an RGBA16F render texture of size x
// size with View3D::hdr (linear), then probeStoreFace; after the 6 faces, probeFilter. Both run between targets
// (call beginTarget afterwards). Views list their probes (View3D::probes), draws pick up to two (Draw3D::probe)
constexpr int kMaxProbes3D = 8;
constexpr int kProbeLevels3D = 6;
struct Probe3D {
    TextureId map = 0;  // createProbeMap
    float boxMin[3] = {0, 0, 0}, boxMax[3] = {0, 0, 0};  // the box of influence (world)
    float position[3] = {0, 0, 0};                      // where it was captured
    bool boxProjection = false;  // reflections found on the box walls (rooms) instead of infinitely far
    float intensity = 1;
};

// how the final linear color becomes display values
struct OutputTransform {
    TextureId curve = 0;           // 256 x 1 texture: x = linear value 0..1 -> display value per channel (0: sRGB encoding)
    float colorFilter[3] = {1, 1, 1};  // after the curve
    float saturation = 1;
    float vignette = 0;            // URP intensity (0 = off; the radius scale is 3 x this)
    float vignetteSmoothness = 0.2f;
    float vignetteCenter[2] = {0.5f, 0.5f};
    float vignetteColor[3] = {0, 0, 0};
    bool vignetteRounded = false;
    // ---- postProcess only (the HDR composite; mesh_fsh's direct output ignores them)
    // grading LUT: a strip of lutSize slices (lutSize² x lutSize RGBA8: red along x inside a slice, green along y
    // from row 0, blue = slice) indexed by the ARRI LogC encoding of the linear color (exposure and bloom applied),
    // texels = the graded linear color sRGB-encoded. Replaces the curve, color filter and saturation
    TextureId lut = 0;
    int lutSize = 32;
    // the image holds display values (2D scenes): no sRGB encoding anywhere, no curve / color filter / saturation; the
    // LUT is indexed by x <= 1 ? 24 x / 31 : (31 - 7 / x) / 31 per channel and holds display values
    bool display = false;
    float chromaticAberration = 0;              // URP intensity (0 = off)
    float distortion[4] = {1, 1, 1, 0};         // URP lens distortion: theta (or 1 / theta), sigma, 1 / scale, intensity x 100 (0 = off)
    float distortionCenter[4] = {0, 0, 1, 1};   // center x 2 - 1 (y up), x / y multipliers
    float grain[3] = {0, 0.8f, 1};              // film grain: intensity (0 = off), response, cell size in pixels
    float time = 0;                             // seconds (grain animation)
};

struct View3D {
    float view[16];        // world -> view
    float projection[16];  // view -> clip (perspective() / orthographic())
    float cameraPosition[3];
    bool orthographic = false;
    // ambient: hemisphere irradiance (linear) from the sky above / the ground below
    float ambientSky[3] = {0, 0, 0}, ambientGround[3] = {0, 0, 0};
    // environment (reflections, sky): an equirectangular texture (u = atan2(x, -z) / 2pi + 0.5, v = acos(y) / pi,
    // texels in sRGB); 0 = the ambient colors stand for it
    // (createTexture = sRGB colors, createHalfTexture = linear HDR)
    TextureId environment = 0;
    // the environment filtered for lighting (createProbeMap + probeStorePanorama + probeFilter): reflections blurred by
    // roughness and the ambient light come from it; 0 = `environment` blurred towards the ambient colors (rough)
    TextureId environmentMap = 0;
    float environmentIntensity = 1;
    // sky: 0 = none (keep the clear color), 1 = the environment texture (or the gradient below when there is none)
    int sky = 0;
    float skyTop[3] = {0.1f, 0.2f, 0.5f}, skyHorizon[3] = {0.6f, 0.7f, 0.8f}, skyGround[3] = {0.1f, 0.1f, 0.1f};
    bool fog = false;
    float fogColor[3] = {0.5f, 0.5f, 0.5f};
    float fogNear = 0, fogFar = 100;  // linear fog over the view depth
    OutputTransform output;
    bool hdr = false;  // write linear color (an RGBA16F target for postProcess) instead of the output transform
    Shadow3D shadow;
    // point / spot shadows: one atlas (createShadowMap) of tiles rendered by shadow passes with a viewport
    // (ShadowPass3D::viewport); lights name their first tile (Light3D::shadowTile)
    TextureId localShadowMap = 0;
    int localShadowTileCount = 0;
    ShadowTile3D localShadowTiles[kMaxShadowTiles3D];
    int lightCount = 0;
    Light3D lights[kMaxLights3D];
    // reflection probes the draws may name (Draw3D::probe)
    int probeCount = 0;
    Probe3D probes[kMaxProbes3D];
};

enum class Cull : uint8_t { Back, Front, None };

// ---- app programs for meshes (drawMesh): a vertex + fragment shader pair compiled by uam (gfx.h tools: uamCompile),
// composed from the kit's native/shaders/mesh_vsh.glsl / mesh_fsh.glsl (everything above `void main`: the Frame /
// Draw blocks, the inputs / outputs, and in the fragment stage the lighting `shade(base, N, metallic, roughness)`
// and `finish(color, alpha)` = fog + output transform, premultiplied) + the app's code and mains. Their own block is
// binding 2 of both stages (Draw3D::shaderData, at most 4096 bytes), their textures bindings 4.. of both stages
// (Draw3D::shaderTextures, at most kMeshShaderTextures). Extra varyings start at location 4.
using MeshShaderId = uint32_t;  // 0 = the built-in mesh program
constexpr int kMeshShaderTextures = 8;
// the shaders' bytes are copied; 0 when they aren't a vertex and a fragment shader. `instVsh` (optional) = the vertex
// shader of drawMeshInstanced, with the same varyings: the attributes of meshi_vsh.glsl (locations 3 - 6 = the
// instance's matrix columns, 7 = its color, 8 = the vertex color) + 9 = the mesh's second uv set; the fragment shader
// must not read the Draw block's model / normal matrices then
MeshShaderId createMeshShader(const void* vsh, uint32_t vshSize, const void* fsh, uint32_t fshSize, const void* instVsh = nullptr, uint32_t instVshSize = 0);
bool meshShaderInstanced(MeshShaderId shader);  // created with an instanced vertex shader

// stencil of a 3D draw (shaped masks): Write = no color, the `stencilBits` set where the draw lands (after the alpha
// cutoff); Inside / Outside = drawn only where any / none of `stencilBits` is set. The stencil is cleared with the
// depth (clear / clearDepth); targets without a stencil buffer ignore it
enum class Stencil3D : uint8_t { Off, Write, Inside, Outside };

struct Draw3D {
    float model[16];             // local -> world
    float color[4] = {1, 1, 1, 1};  // linear rgb, alpha
    float emission[3] = {0, 0, 0};
    float metallic = 0, roughness = 0.5f;
    bool unlit = false;
    float alphaCutoff = 0;       // texels below are discarded (0 = off)
    TextureId texture = 0;       // sRGB texels, straight alpha (0 = white)
    float uvTransform[4] = {1, 1, 0, 0};  // uv * xy + zw
    // material maps of the built-in program (app programs ignore them), read at the same uv as `texture`. Normal maps
    // use a tangent frame from screen-space derivatives (three.js without a tangent attribute): no vertex tangents
    TextureId normalMap = 0;       // tangent-space normal, linear texels, green = up in the image
    float normalScale = 1;
    TextureId metallicMap = 0;     // linear texels, multiplying metallic / roughness:
    uint8_t metallicLayout = 0;    // 0 = glTF (G roughness, B metallic), 1 = Unity (R metallic, A smoothness)
    uint8_t occlusionChannel = 0;  // occlusionMap channel: 0 = R (glTF), 1 = G (Unity)
    TextureId occlusionMap = 0;    // ambient occlusion of the indirect light (ambient + environment)
    float occlusionStrength = 1;
    TextureId emissionMap = 0;     // sRGB texels multiplying `emission`
    // baked lightmap (built-in program, meshes created with uv1): replaces the ambient light (hemisphere + environment
    // diffuse; reflections stay). Texels = RGBM of the irradiance over pi (what multiplies the albedo): L = rgb² x a x 16
    // (a = the range, rgb with a square-root curve); sampled at uv1 * xy + zw (v 0 = the image's first row)
    TextureId lightMap = 0;
    float lightMapTransform[4] = {1, 1, 0, 0};
    // reflection probe (View3D::probes index, -1 = the sky): replaces the environment of the reflections and the
    // ambient light (not a lightmap's); blended with probe2 (-1 = the sky) by 1 - probeWeight
    int8_t probe = -1, probe2 = -1;
    float probeWeight = 1;
    // light probe: the ambient light (irradiance) around the draw as 9 RGB spherical harmonics (L2; three.js order), 27
    // floats read during the call; replaces the diffuse part of the sky / reflection probes, not of a lightmap
    const float* lightProbe = nullptr;
    float lightProbeIntensity = 1;
    Blend blend = Blend::None;   // None = opaque; Normal / Add / Multiply...: color x alpha blended
    Cull cull = Cull::Back;
    bool depthWrite = true;
    bool depthTest = true;
    bool receiveShadows = true;
    Stencil3D stencil = Stencil3D::Off;
    uint8_t stencilBits = 0;
    // drawMesh with an app program (createMeshShader; drawColored ignores it): its block data (copied) and textures
    MeshShaderId shader = 0;
    const void* shaderData = nullptr;
    uint32_t shaderBytes = 0;
    const TextureId* shaderTextures = nullptr;
    int shaderTextureCount = 0;
    bool vertexColors = false;       // the built-in program multiplies by the mesh's colors (app programs always get them)
    uint32_t textureRepeat = 0;      // sampled with Repeat whatever the texture's wrap: bit i = shaderTextures[i], bit 31 =
                                     // texture and the material maps
    uint32_t shaderTextureSrgb = 0;  // bit i: shaderTextures[i] holds sRGB colors, the program samples them linear
};

// ---- shadows: one depth map, rendered by a shadow pass, read by the lit shading of one light (filtered taps)

// a depth texture for shadow passes (width x height texels, height 0 = square; 32-bit float depth)
TextureId createShadowMap(int width, int height = 0);

// draws depth only into `map`; the caller begins its next target afterwards (gfx::beginTarget)
void beginShadowPass(TextureId map, const float viewProjection[16], float slopeBias = 2.0f, float constantBias = 2.0f);
// a pass into part of the map (atlas tiles of point / spot lights)
struct ShadowPass3D {
    int viewport[4] = {0, 0, 0, 0};  // x, y, width, height in texels (y down); width 0 = the whole map
    bool clear = true;               // clears the WHOLE map first (give it to the first tile of a frame only)
    bool depthClamp = true;          // casters before the near plane flattened onto it (directional maps); off for perspective
    float slopeBias = 2.0f, constantBias = 2.0f;
};
void beginShadowPass(TextureId map, const float viewProjection[16], const ShadowPass3D& pass);
void drawShadowCaster(MeshId mesh, const float model[16], Cull cull = Cull::Back);
// parts of a mesh's index buffer (static batches: many objects in one world-space mesh, the visible ones drawn)
struct IndexRange {
    uint32_t first, count;
};
void drawShadowCasterRanges(MeshId mesh, const float model[16], const IndexRange* ranges, uint32_t rangeCount, Cull cull = Cull::Back);
// every instance of an uploadInstances id (instancing below)
void drawShadowCasterInstanced(MeshId mesh, uint32_t instances, Cull cull = Cull::Back);
// the following casters of this pass are cut out where texture alpha x color alpha < cutoff (cutoff <= 0: solid again)
void setShadowCutout(TextureId texture, float cutoff, const float uvTransform[4], float alpha = 1);
void endShadowPass();

// ---- HDR + bloom: render a camera into an RGBA16F render texture with View3D::hdr, then postProcess() it into
// the current target (bloom chain + the output transform)

struct Bloom3D {
    float intensity = 0;     // 0 = off
    float threshold = 0.9f;  // linear
    float knee = 0.5f;       // soft threshold (fraction of the threshold)
    float scatter = 0.7f;    // 0..1: how far the glow spreads
    float tint[3] = {1, 1, 1};
    float clamp = 65000;     // brightest value entering the chain
};

// automatic exposure (eye adaptation): the image's log luminance (64 x 64, optionally center weighted) reduced to 1 x 1
// on the GPU, then moved toward key - average + compensation (stops, clamped to the limits) from the previous frame's
// value at the given speeds; the result multiplies the image before bloom and the output transform. Nothing is read back
struct Exposure3D {
    bool enabled = false;
    bool centerWeighted = true;
    float compensation = 0;                  // stops over middle gray (0.18)
    float limitMin = -3, limitMax = 3;       // stops
    float speedDarkToLight = 3, speedLightToDark = 1;
    float deltaTime = 1.0f / 60;             // seconds since the last postProcess
    bool reset = false;                      // start from the target (scene change, first frame)
};

// volumetric fog: light scattered by a height fog, marched at half resolution from the camera to the depth of `hdr`
// (its depth-stencil buffer) through the view's shadow map (light shafts), accumulated over frames (reprojected with
// the previous frame's view-projection) and blended into `hdr` (depth-aware upsampling) before bloom and exposure.
// Needs postProcess's `view` (the camera's View3D: matrices, shadow)
struct VolumetricFog3D {
    bool enabled = false;
    float density = 1.0f / 60;      // extinction at baseHeight (1 / attenuation distance)
    float baseHeight = 0;           // full density below
    float heightFalloff = 6;        // the density halves every this many units above baseHeight
    float maxDistance = 80;         // marched up to this distance
    float anisotropy = 0.6f;        // Henyey-Greenstein g
    float lightIntensity = 1;       // multiplier of the light's contribution
    int steps = 32;                 // per pixel (at most 64)
    float albedo[3] = {1, 1, 1};    // linear
    float ambient[3] = {0.08f, 0.12f, 0.19f};  // linear light received from everywhere
    float lightDirection[3] = {0, 1, 0};       // towards the light
    float lightColor[3] = {0, 0, 0};           // linear color x intensity
    bool shadowed = false;          // the light is View3D::shadow's (the map darkens it)
    bool temporal = true;           // blend with the previous frames
};

// passes reading the HDR image's depth (URP's names and defaults; need postProcess's `view`), in this order:
// ambient occlusion (multiplied into the image, before the fog), then depth of field, camera motion blur, Panini
// projection (full-resolution copies of the image, before exposure / bloom)
struct Ssao3D {
    bool enabled = false;
    float intensity = 3;            // exponent of the visibility
    float radius = 0.035f;          // world units
    float falloffDistance = 100;    // fades out up to this eye distance
    int samples = 8;                // per pixel (at most 16)
    bool downsample = false;        // half resolution
};
struct DepthOfField3D {
    int mode = 0;                   // 0 off, 1 Gaussian (far blur from start to end), 2 Bokeh (thin lens)
    float gaussianStart = 10, gaussianEnd = 30, gaussianMaxRadius = 1;
    bool highQualitySampling = false;
    float focusDistance = 10, focalLength = 50, aperture = 5.6f;  // Bokeh: units, mm, f-stop
    int bladeCount = 5;
    float bladeCurvature = 1, bladeRotation = 0;                    // 0..1, degrees
};
struct MotionBlur3D {
    float intensity = 0;            // 0 = off: blur along the camera's motion since the previous postProcess
    float clamp = 0.05f;            // longest blur (fraction of the screen)
    int samples = 4;                // 4 / 8 / 12
    bool reset = false;             // no previous frame (scene change, camera cut)
};
struct Panini3D {
    float distance = 0;             // 0 = off (perspective views only)
    float cropToFit = 1;
};
struct PostPasses3D {
    Ssao3D ssao;
    DepthOfField3D depthOfField;
    MotionBlur3D motionBlur;
    Panini3D panini;
};

// passes over a camera's image before its overlays and post-processing, all reading its depth and written back into it (URP's
// / com.pia.urp's names and defaults), in this order: decals, ambient occlusion, contact shadows, screen space
// reflections, volumetric fog, temporal anti-aliasing
struct Decal3D {
    TextureId texture = 0;          // 0 = white; sampled with its own wrap / filter
    bool linearTexture = false;     // else sRGB bytes
    float color[4] = {1, 1, 1, 1};  // linear
    float rows[3][4] = {};          // world -> box space (inside: -0.5 .. 0.5), three rows
    float forward[3] = {0, 0, 1};   // projection direction
    float angleStart = 180, angleEnd = 180;  // degrees: fades on surfaces turned away (end >= 180 = no fade)
    float opacity = 1;
    float uvScale[2] = {1, 1}, uvOffset[2] = {0, 0};
};
struct ContactShadows3D {
    bool enabled = false;
    float length = 0.15f, opacity = 1, thickness = 0.15f;
    int samples = 10;               // at most 64
    float maxDistance = 50, fadeDistance = 5;
    float lightDirection[3] = {0, 1, 0};  // towards the light
};
struct ScreenSpaceReflections3D {
    bool enabled = false;
    float intensity = 1, maxDistance = 20;
    int steps = 32;                 // at most 64
    float thickness = 0.3f, minSurfaceUp = 0.7f, fresnelPower = 1, edgeFade = 0.1f;
    float accumulation = 0.9f;      // weight of the previous frames (0 = this frame only)
};
struct TemporalAA3D {
    bool enabled = false;
    float blend = 0.875f, varianceClamp = 0.9f;
    float sharpening = 0;           // 0..1
    float jitter[2] = {0, 0};       // the view's projection jitter (ndc, y up: x = ndc offset of the image)
};
struct ImagePasses3D {
    const Decal3D* decals = nullptr;
    int decalCount = 0;
    Ssao3D ssao;
    ContactShadows3D contactShadows;
    ScreenSpaceReflections3D reflections;
    const VolumetricFog3D* fog = nullptr;
    TemporalAA3D taa;
    bool reset = false;             // no previous frames (camera cut)
};
// The images and histories of postProcess / imagePasses (adapted exposure, fog, motion blur, reflections, temporal AA) are kept
// per camera: name the camera the next calls draw for (any key; 0 until the first call). Unused ones are freed
void useHistory(uint32_t camera);
void resetHistories();              // scene change: every camera starts over
// a smaller image enlarged onto the current target (beginTarget; whole target, outside 3D), filtered as linear colors: bilinear,
// nearest neighbour, or FSR 1-like (Lanczos-2 without ringing, then contrast-adaptive sharpening 0..1)
enum class UpscaleFilter : uint8_t { Bilinear, Point, FSR };
void upscale(TextureId source, UpscaleFilter filter, float sharpness = 0.92f);
// Color grading baked on the GPU into a LUT for OutputTransform::lut (URP's Uber grading steps in order; colors linear unless
// `display`). `target` = createRenderTexture(n * n, n), `lutSize` = n. Call it inside a frame, outside 3D; the caller's
// target is bound again by its next beginTarget.
struct GradingLut {
    bool display = false;                    // the image holds display values (OutputTransform::display)
    float exposure = 1, contrast = 1, saturation = 1;  // factors
    float hueShift = 0;                      // turns
    bool whiteBalance = false;
    float balance[3] = {1, 1, 1};            // LMS factors
    float filter[3] = {1, 1, 1};
    float mixer[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // rows = output red, green, blue
    bool tones = false;                      // shadows / midtones / highlights factors, limits (start, end, start, end)
    float shadows[3] = {1, 1, 1}, midtones[3] = {1, 1, 1}, highlights[3] = {1, 1, 1}, limits[4] = {0, 0.3f, 0.55f, 1};
    float lift[3] = {0, 0, 0}, gamma[3] = {1, 1, 1}, gain[3] = {1, 1, 1};
    bool split = false;                      // split toning
    float splitShadows[3] = {0.5f, 0.5f, 0.5f}, splitHighlights[3] = {0.5f, 0.5f, 0.5f}, splitBalance = 0;
    int tonemapping = 0;                     // 0 none, 1 Neutral, 2 ACES, 3 AgX
    TextureId curves = 0;                    // 128 x 8 rows: master, red, green, blue, hue/hue, hue/sat, sat/sat, lum/sat
    bool rgbCurves = false, hueCurves = false;
    TextureId lookup = 0;                    // strip LUT image (n * n x n, sRGB values), its size
    int lookupWidth = 0, lookupHeight = 0;
    float lookupContribution = 1;
};
void bakeGradingLut(TextureId target, int lutSize, const GradingLut& g);

// `hdr`: the RGBA16F render texture `view` was drawn into (its current target or not); leaves `hdr` bound by the caller's
// next beginTarget
void imagePasses(TextureId hdr, const View3D& view, const ImagePasses3D& passes);

// `hdr`: RGBA16F render texture of linear color; draws every pixel of the current target. `fxaa`: the result goes
// through an LDR texture and FXAA (edge smoothing) on its way to the target
void postProcess(TextureId hdr, const OutputTransform& output, const Bloom3D& bloom, bool fxaa = false,
                 const Exposure3D* exposure = nullptr, const View3D* view = nullptr, const VolumetricFog3D* fog = nullptr,
                 const PostPasses3D* passes = nullptr);

// reflection probe maps (see kMaxProbes3D): size = the faces' size (clamped to 64..512); 0 on failure
TextureId createProbeMap(int size);
// face 0..5 = +X -X +Y -Y +Z -Z seen from position (rendered with perspective(pi / 2, 1, near, far))
void probeFaceView(int face, const float position[3], float view[16]);
// stores a face rendered into `faceTexture` (RGBA16F, linear) into the probe's panorama
void probeStoreFace(TextureId probe, int face, TextureId faceTexture);
// stores a cube texture (gfx.h createCubeTexture) as the probe's panorama, instead of the 6 faces
void probeStoreCube(TextureId probe, TextureId cube);
// ... or an equirectangular texture (View3D::environment's layout and colors)
void probeStorePanorama(TextureId probe, TextureId panorama);
// the blurred levels and the irradiance level, once the 6 faces are stored
void probeFilter(TextureId probe);

// projection matrices for clip z in [0, 1] (fovY in radians)
void perspective(float fovY, float aspect, float zNear, float zFar, float out[16]);
void orthographic(float halfWidth, float halfHeight, float zNear, float zFar, float out[16]);

// ---- instancing: one mesh drawn many times in one call (ECS renderers, Graphics.drawMeshInstanced-like APIs)

// this frame's instance data (copied into a per-frame ring, between gfx::beginFrame and the frame's end): per
// instance 16 floats of local -> world matrix (column-major) and 4 floats of linear color multiplying
// Draw3D::color (`colors` null = white). The id is usable by every instanced draw of the frame (the shadow pass
// and the cameras share one upload); 0 = nothing uploaded (count 0, or the ring is full: Config::instanceBytes)
using InstancesId = uint32_t;
InstancesId uploadInstances(const float* matrices, const float* colors, uint32_t count);

// the same kept until destroyInstances (objects that don't move: no copy per frame); usable by every instanced draw.
// Destroying is safe at any time: the memory is freed once the GPU is done with it
InstancesId createInstances(const float* matrices, const float* colors, uint32_t count);
void destroyInstances(InstancesId instances);

// ---- terrain grass: blades scattered once into a static instance buffer, drawn with wind (grass_vsh.glsl)

// one blade: terrain-local root, size, angle around Y (crossed quads), wind phase, the terrain-local normal it is lit
// with (both faces alike), its sRGB tint (RGBA8, red in the lowest byte)
struct GrassInstance3D {
    float root[3];
    float width, height, angle, phase;
    float normal[3];
    uint32_t color;
};
static_assert(sizeof(GrassInstance3D) == 44, "grass instance layout");
// drawGrass settings: wind (speed, strength, amount), blades shrink out between 72 % and 100 % of the distance from the
// camera, waving tint (linear), time in seconds, billboards (quads facing the view plane) or crossed quads
struct Grass3D {
    float windSpeed = 0.5f, windStrength = 0.5f, windAmount = 0.5f;
    float distance = 80;
    float windTint[3] = {0.45f, 0.31f, 0.21f};
    float time = 0;
    bool billboard = false;
};
using GrassId = uint32_t;
GrassId createGrass(const GrassInstance3D* instances, uint32_t count);  // 0 = none
void destroyGrass(GrassId grass);
uint32_t grassCount(GrassId grass);

// drawTrees settings: an atlas of `views` side views around the vertical axis (view k = seen from azimuth k / views of a turn:
// (sin, 0, cos)), one tree `radius` to the left / right of its root and bottom..top high; trees are quads from `start`
// (dithered in over `fade`) to `distance`, measured from `camera`
struct Trees3D {
    float radius = 1, bottom = 0, top = 1;
    int views = 8;
    float start = 50, fade = 5, distance = 2000;
    float camera[3] = {0, 0, 0};
};

void begin3D(const View3D& view);
void drawMesh(MeshId mesh, const Draw3D& draw);
// only these index ranges of the mesh: one state setup, one draw per range (give neighbours merged)
void drawMeshRanges(MeshId mesh, const Draw3D& draw, const IndexRange* ranges, uint32_t rangeCount);
// every blade of `grass` as `blade` (a Vertex3D mesh: x / z in [-0.5, 0.5], y in [0, 1]) with `draw`'s material
// (model = the terrain's matrix; texture + alphaCutoff for the cutout). Lit without the back-face flip, specular
// mostly removed (Pia's grass)
void drawGrass(MeshId blade, const Draw3D& draw, GrassId grass, const Grass3D& params);
// every instance of `instances` with `draw`'s material (Draw3D::model is not used; app programs only when
// meshShaderInstanced, the others draw built-in: draw them per instance with drawMesh); mirrored instances keep `draw.cull` (give them Cull::None)
void drawMeshInstanced(MeshId mesh, const Draw3D& draw, InstancesId instances);
// far trees: every instance of a createGrass buffer (root, width, height, angle, color) as a camera-facing quad of
// `draw`.texture (the atlas) with a rounded crown's lighting; model = the terrain's matrix
void drawTrees(const Draw3D& draw, GrassId trees, const Trees3D& params);
// their shadows (inside a shadow pass): quads facing the light (towards it, w = 1; or its position, w = 0; world space)
void drawShadowTrees(TextureId atlas, float cutoff, const float model[16], GrassId trees, const Trees3D& params, const float light[4]);
// triangles copied into this frame's stream (between begin3D and end3D; dropped when the stream is full). Shaded like
// drawMesh; lit draws have no normals: use unlit
void drawColored(const VertexColor3D* vertices, uint32_t vertexCount, const uint16_t* indices, uint32_t indexCount, const Draw3D& draw);
void end3D();

}  // namespace gfx
}  // namespace nxk
