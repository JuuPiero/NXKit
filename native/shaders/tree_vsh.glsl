#version 460
// NXKit far trees (gfx3d.h drawTrees): camera-facing quads of an impostor atlas (side views of the tree around its
// vertical axis, the two nearest blended) — a port of Pia's render-three treeImpostors.ts. Pairs with mesh_fsh
// (Draw.extra.y = 2: both views, the dithered fade; no back-face normal flip).

layout (location = 0) in vec3 inRoot;    // GrassInstance3D: terrain-local root
layout (location = 1) in vec4 inParams;  // width, height, angle
layout (location = 2) in vec4 inColor;   // sRGB tint
// (no mesh: the four corners come from gl_VertexID)

layout (location = 0) out vec3 vWorld;
layout (location = 1) out vec3 vNormal;
layout (location = 2) out vec2 vUv;
layout (location = 3) out vec4 vColor;
layout (location = 4) out vec2 vUv1;   // the second view
layout (location = 5) out vec2 vTree;  // blend of the views, fade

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
    vec4 emission;
    vec4 surface;
    vec4 lodCamera;     // world position the trees are chosen for
    vec4 extra;
    vec4 maps;
    vec4 maps2;
    vec4 bill;          // half width, bottom, top (prototype units), views
    vec4 fade;          // billboard start, fade length, farthest distance (world units)
};

vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }

void main() {
    vec2 q = vec2((gl_VertexID & 1) == 0 ? -1.0 : 1.0, gl_VertexID < 2 ? 0.0 : 1.0);
    vec3 rootW = (model * vec4(inRoot, 1.0)).xyz;
    // towards the camera, in the terrain's space (rigid + scale: the transpose is the inverse rotation up to the length)
    vec3 tw = cameraPos.w > 0.5 ? vec3(frameView[0][2], frameView[1][2], frameView[2][2]) : cameraPos.xyz - rootW;
    vec3 t = vec3(dot(model[0].xyz, tw) / dot(model[0].xyz, model[0].xyz), 0.0, dot(model[2].xyz, tw) / dot(model[2].xyz, model[2].xyz));
    float tl = length(t);
    t = tl > 1e-5 ? t / tl : vec3(0.0, 0.0, 1.0);
    vec3 right = vec3(t.z, 0.0, -t.x);
    // the view of the camera's azimuth in the tree's own frame (rotation about +Y)
    float c = cos(inParams.z), s = sin(inParams.z);
    float f = atan(t.x * c - t.z * s, t.x * s + t.z * c) / 6.28318530718 * bill.w;
    f = mod(f + bill.w, bill.w);
    float f0 = floor(f);
    float u = q.x * 0.5 + 0.5;
    vUv = vec2((f0 + u) / bill.w, 1.0 - q.y);
    vUv1 = vec2((mod(f0 + 1.0, bill.w) + u) / bill.w, 1.0 - q.y);
    float d = distance(lodCamera.xyz, rootW);
    float k = fade.y > 0.0 ? clamp((d - fade.x) / fade.y, 0.0, 1.0) : step(fade.x, d);
    vTree = vec2(f - f0, k);
    vColor = vec4(toLinear(inColor.rgb), 1.0);
    // a rounded crown: the normal leans towards the quad's sides and top
    mat3 N = mat3(normal0.xyz, normal1.xyz, normal2.xyz);
    vNormal = normalize(N * right) * (q.x * 0.8) + normalize(N * vec3(0.0, 1.0, 0.0)) * ((q.y - 0.45) * 0.9) + normalize(N * t) * 0.6;
    vec3 p = inRoot + right * (q.x * bill.x * inParams.x) + vec3(0.0, mix(bill.y, bill.z, q.y) * inParams.y, 0.0);
    vWorld = (model * vec4(p, 1.0)).xyz;
    gl_Position = k <= 0.0 || d >= fade.z ? vec4(2.0, 2.0, 2.0, 1.0) : viewProj * vec4(vWorld, 1.0);  // else a mesh, or too far
}
