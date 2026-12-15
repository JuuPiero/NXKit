#version 460
// NXKit terrain grass (gfx3d.h drawGrass): blades of a static instance buffer (createGrass) — a port of Pia's
// render-three grass shader (terrain.ts GRASS_BEGIN): wind sway growing with the blade's height squared, blades
// shrinking out before the detail distance, crossed quads turned / scaled per instance or (Draw.extra.w = 1)
// billboards facing the view plane. Pairs with mesh_fsh (Draw.extra.y = 1: no back-face normal flip).

layout (location = 0) in vec3 inPos;     // blade: x / z in [-0.5, 0.5], y in [0, 1]
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUv;
layout (location = 3) in vec3 inRoot;    // instance: terrain-local root
layout (location = 4) in vec4 inParams;  // width, height, angle, phase
layout (location = 5) in vec3 inGround;  // terrain-local normal of the blade (lit like the ground)
layout (location = 6) in vec4 inColor;   // sRGB tint

layout (location = 0) out vec3 vWorld;
layout (location = 1) out vec3 vNormal;
layout (location = 2) out vec2 vUv;
layout (location = 3) out vec4 vColor;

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
    vec4 uvTransform;
    vec4 extra;         // w = 1 billboards
    vec4 maps;
    vec4 maps2;
    vec4 grassWind;     // speed, strength, amount, detail distance
    vec4 grassTint;     // linear waving tint, w = time (s)
};

vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }

void main() {
    vec3 rootW = (model * vec4(inRoot, 1.0)).xyz;
    float gFade = 1.0 - smoothstep(grassWind.w * 0.72, grassWind.w, distance(rootW, cameraPos.xyz));
    float gTop = inPos.y;
    float gT = grassTint.w * (0.6 + grassWind.x * 2.6);
    float gPh = inParams.w + dot(rootW.xz, vec2(0.21, 0.13));
    float gSway = (sin(gT + gPh) * 0.65 + sin(gT * 2.17 + gPh * 1.7) * 0.35) * (0.25 + grassWind.y);
    vec3 gWind = vec3(0.8, 0.0, 0.6) * gSway * grassWind.z * gTop * gTop * inParams.y * 0.55 * gFade;
    vec3 w;
    if (extra.w > 0.5) {
        // billboard: the root swayed, the quad spread along the view's right / up axes
        w = (model * vec4(inRoot + gWind, 1.0)).xyz;
        vec3 right = vec3(frameView[0][0], frameView[1][0], frameView[2][0]);
        vec3 up = vec3(frameView[0][1], frameView[1][1], frameView[2][1]);
        w += (right * (inPos.x * inParams.x) + up * (inPos.y * inParams.y)) * gFade;
    } else {
        float gc = cos(inParams.z), gs = sin(inParams.z);
        vec3 gp = inPos;
        gp.xz = vec2(gp.x * gc - gp.z * gs, gp.x * gs + gp.z * gc) * inParams.x;
        gp.y *= inParams.y;
        w = (model * vec4(inRoot + gp * gFade + gWind, 1.0)).xyz;
    }
    vWorld = w;
    vNormal = mat3(normal0.xyz, normal1.xyz, normal2.xyz) * inGround;
    vUv = inUv * uvTransform.xy + uvTransform.zw;
    float tint = clamp(gSway * 0.5 + 0.5, 0.0, 1.0) * 0.35 * grassWind.y;
    vColor = vec4(toLinear(inColor.rgb) * mix(0.5, 1.0, gTop) * mix(vec3(1.0), grassTint.rgb * 1.6, tint), 1.0);
    gl_Position = viewProj * vec4(w, 1.0);
}
