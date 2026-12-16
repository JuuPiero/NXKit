#version 460
// NXKit shadow pass of tree billboards (gfx3d.h drawShadowTrees): tree_vsh's quads turned towards the light and moved
// behind the crown (away from the light, 1.25 x its half width): the camera-facing quad of the same tree is then never
// behind it, its shadow on everything else stays the same.

layout (location = 0) in vec3 inRoot;    // GrassInstance3D: terrain-local root
layout (location = 1) in vec4 inParams;  // width, height, angle
// (no mesh: the four corners come from gl_VertexID)

layout (location = 0) out vec4 vUv;    // both views
layout (location = 1) out vec2 vTree;  // blend of the views, fade

layout (std140, binding = 0) uniform Shadow {
    mat4 viewProj;
    mat4 model;        // the terrain's
    vec4 uvTransform;
    vec4 cut;
    vec4 bill;         // half width, bottom, top, views
    vec4 fade;         // billboard start, fade length, farthest distance
    vec4 lodCamera;
    vec4 light;        // towards the light (w = 1) or its position (w = 0), terrain-local
};

void main() {
    vec2 q = vec2((gl_VertexID & 1) == 0 ? -1.0 : 1.0, gl_VertexID < 2 ? 0.0 : 1.0);
    vec3 t = light.w > 0.5 ? light.xyz : light.xyz - inRoot;
    t.y = 0.0;
    float tl = length(t);
    t = tl > 1e-5 ? t / tl : vec3(0.0, 0.0, 1.0);
    vec3 right = vec3(t.z, 0.0, -t.x);
    float c = cos(inParams.z), s = sin(inParams.z);
    float f = atan(t.x * c - t.z * s, t.x * s + t.z * c) / 6.28318530718 * bill.w;
    f = mod(f + bill.w, bill.w);
    float f0 = floor(f);
    float u = q.x * 0.5 + 0.5;
    vUv = vec4((f0 + u) / bill.w, 1.0 - q.y, (mod(f0 + 1.0, bill.w) + u) / bill.w, 1.0 - q.y);
    float d = distance(lodCamera.xyz, (model * vec4(inRoot, 1.0)).xyz);
    float k = fade.y > 0.0 ? clamp((d - fade.x) / fade.y, 0.0, 1.0) : step(fade.x, d);
    vTree = vec2(f - f0, k);
    vec3 p = inRoot + right * (q.x * bill.x * inParams.x) + vec3(0.0, mix(bill.y, bill.z, q.y) * inParams.y, 0.0) - t * (bill.x * inParams.x * 1.25);
    // (no early return: Eden never finished compiling it)
    gl_Position = k <= 0.0 || d >= fade.z ? vec4(2.0, 2.0, 2.0, 1.0) : viewProj * (model * vec4(p, 1.0));  // else a mesh, or too far
}
