#version 460
// NXKit instanced 3D meshes (gfx3d.h drawMeshInstanced): mesh_vsh with the local -> world matrix and a color per
// instance (instance-rate attributes of uploadInstances); Draw.model is not used.

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUv;
layout (location = 3) in vec4 inModel0;  // instance: matrix columns
layout (location = 4) in vec4 inModel1;
layout (location = 5) in vec4 inModel2;
layout (location = 6) in vec4 inModel3;
layout (location = 7) in vec4 inColor;   // instance: linear color x Draw.color
layout (location = 8) in vec4 inVertexColor;

layout (location = 0) out vec3 vWorld;
layout (location = 1) out vec3 vNormal;
layout (location = 2) out vec2 vUv;
layout (location = 3) out vec4 vColor;  // instance color x vertex color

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
};

void main() {
    mat4 M = mat4(inModel0, inModel1, inModel2, inModel3);
    vec4 w = M * vec4(inPos, 1.0);
    vWorld = w.xyz;
    // normal matrix = inverse transpose of the upper 3 x 3 up to its scale: the cofactors (mesh_fsh normalizes; the
    // determinant's sign keeps mirrored instances' normals outward)
    vec3 a = inModel0.xyz, b = inModel1.xyz, c = inModel2.xyz;
    vNormal = mat3(cross(b, c), cross(c, a), cross(a, b)) * (dot(a, cross(b, c)) < 0.0 ? -inNormal : inNormal);
    vUv = inUv * uvTransform.xy + uvTransform.zw;
    vColor = inColor * inVertexColor;
    gl_Position = viewProj * w;
}
