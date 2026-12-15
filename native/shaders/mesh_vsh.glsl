#version 460
// NXKit 3D meshes: world position, normal and uv for mesh_fsh (gfx3d.h). App programs (createMeshShader) are composed
// from this file: everything above the built-in material section (`void main` and the lightmap varyings) + their own
// code and main (their varyings start at location 4).

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUv;
layout (location = 3) in vec2 inUv1;    // the mesh's second uv set (createMesh uv1: lightmap uvs; 0 without one)
layout (location = 4) in vec4 inColor;  // linear vertex color (createMesh colors; white without)

layout (location = 0) out vec3 vWorld;
layout (location = 1) out vec3 vNormal;
layout (location = 2) out vec2 vUv;
layout (location = 3) out vec4 vColor;  // the vertex color

struct Light {
    vec4 position;   // xyz, w = type (0 directional, 1 point, 2 spot)
    vec4 color;      // radiance, w = range (0 = unlimited)
    vec4 direction;  // where it points, w = cos(outer half angle)
    vec4 params;     // x = cos(inner half angle), y = decay
};
layout (std140, binding = 0) uniform Frame {
    mat4 viewProj;
    mat4 invViewProj;
    vec4 cameraPos;     // w = 1 orthographic
    vec4 cameraDir;
    vec4 ambientSky;    // w = environment intensity
    vec4 ambientGround; // w = 1 environment texture bound
    vec4 fogColor;      // w = 1 fog
    vec4 fogParams;     // near, far
    vec4 outParams;     // saturation, curve on, vignette intensity, vignette smoothness
    vec4 colorFilter;   // w = vignette rounded
    vec4 vignetteColor; // w = viewport aspect
    vec4 viewportInfo;  // vignette center xy, 1 / viewport size zw
    vec4 skyTop, skyHorizon, skyGround;
    vec4 counts;        // x = lights
    Light lights[16];
    mat4 shadowMatrix[4];
    vec4 shadowParams;
    vec4 shadowParams2;
    vec4 cascadeRect[4];
    vec4 cascadeBias[4];
    mat4 frameView;       // world -> view
    mat4 frameProjection; // view -> clip
};
layout (std140, binding = 1) uniform Draw {
    mat4 model;
    vec4 normal0, normal1, normal2;  // normal matrix columns
    vec4 color;
    vec4 emission;      // w = 1 unlit
    vec4 surface;       // metallic, roughness, alpha cutoff, texture bound
    vec4 uvTransform;
    vec4 extra;
    vec4 maps;
    vec4 maps2;         // w = 1 lightmap
    vec4 aux0;          // lightmap: uv1 * xy + zw
    vec4 aux1;          // x = 1: the mesh has uv1
};

// ---- built-in material (app programs are composed from the text above this line: location 4 is theirs)
layout (location = 4) out vec2 vUv1;  // lightmap uv (Draw.maps2.w = 1)

void main() {
    vec4 w = model * vec4(inPos, 1.0);
    vWorld = w.xyz;
    vNormal = mat3(normal0.xyz, normal1.xyz, normal2.xyz) * inNormal;
    vUv = inUv * uvTransform.xy + uvTransform.zw;
    vColor = inColor;
    vUv1 = inUv1 * aux0.xy + aux0.zw;
    gl_Position = viewProj * w;
}
