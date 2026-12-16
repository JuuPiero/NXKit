#version 460
// NXKit 3D meshes: metallic / roughness shading (Lambert + GGX), hemisphere ambient, environment reflections,
// linear fog, then the output transform (curve or sRGB, color filter, saturation, vignette). Premultiplied output.
// App programs (createMeshShader) are composed from this file: everything above `void main` (shade, finish...) + their
// own code and main.

layout (location = 0) in vec3 vWorld;
layout (location = 1) in vec3 vNormal;
layout (location = 2) in vec2 vUv;
layout (location = 3) in vec4 vColor;

layout (location = 0) out vec4 outColor;

layout (binding = 0) uniform sampler2D baseMap;
layout (binding = 1) uniform sampler2D envTex;
layout (binding = 2) uniform sampler2D curveTex;
layout (binding = 3) uniform sampler2DShadow shadowTex;
layout (binding = 12) uniform sampler2DShadow localShadowTex;  // point / spot shadow atlas (after app textures 4..11)
layout (binding = 14) uniform sampler2D probeTex1;  // reflection probe maps of the draw (Draw probe.x / .y)
layout (binding = 15) uniform sampler2D probeTex2;

struct Light {
    vec4 position;
    vec4 color;
    vec4 direction;
    vec4 params;
};
layout (std140, binding = 0) uniform Frame {
    mat4 viewProj;
    mat4 invViewProj;
    vec4 cameraPos;
    vec4 cameraDir;
    vec4 ambientSky;
    vec4 ambientGround;
    vec4 fogColor;
    vec4 fogParams;
    vec4 outParams;
    vec4 colorFilter;
    vec4 vignetteColor;
    vec4 viewportInfo;
    vec4 skyTop, skyHorizon, skyGround;
    vec4 counts;
    Light lights[16];
    mat4 shadowMatrix[4]; // world -> each shadow cascade's clip space (smallest first)
    vec4 shadowParams;  // light index (-1 = none), strength, 1 / map width, 1 / map height
    vec4 shadowParams2; // cascade count
    vec4 cascadeRect[4];  // where each cascade is in the map: x, y, width, height (uv)
    vec4 cascadeBias[4];  // normal bias, depth bias, filter mode (0 hard, 1 3 x 3 taps, 2 Vogel taps, < 0 contact hardening)
    mat4 frameView;       // world -> view
    mat4 frameProjection; // view -> clip
    vec4 localShadowInfo; // 1 / atlas size, tile count
    mat4 tileMatrix[16];  // world -> clip of each atlas tile
    vec4 tileRect[16];    // atlas uv rect: x, y, width, height
    vec4 tileParams[16];  // strength, normal bias, depth bias (towards the light), soft
    vec4 probeMin[8];     // reflection probes: box min, w = box projection
    vec4 probeMax[8];     // box max, w = intensity
    vec4 probePos[8];     // capture position, w = atlas width (textureSize of these samplers reads 0 in Eden)
};
layout (std140, binding = 1) uniform Draw {
    mat4 model;
    vec4 normal0, normal1, normal2;
    vec4 color;
    vec4 emission;
    vec4 surface;
    vec4 uvTransform;
    vec4 extra;         // x = receives shadows, y = 1 no back-face normal flip, z = specular reduction (grass: 0.85)
    vec4 maps;          // normal scale, normal map, metallic map (1 glTF, 2 Unity), emission map
    vec4 maps2;         // occlusion strength, occlusion channel (1 = G), occlusion map
    vec4 aux0, aux1;    // (vertex stages: lightmap uv1 transform, grass wind)
    vec4 probe;         // reflection probes: first, second (-1 = the sky), weight of the first (x < 0 = none)
    vec4 probeSH[9];         // light probe (L2 spherical harmonics, rgb); probeSH[0].w = intensity, 0 = none
};

const float PI = 3.14159265;

vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 toSrgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }

vec2 panoUv(vec3 d) { return vec2(atan(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI); }

vec3 hemisphere(vec3 n) { return mix(ambientGround.rgb, ambientSky.rgb, n.y * 0.5 + 0.5); }

// reflection probe maps (gfx3d.h createProbeMap): level k of an atlas of width W = rect (0, W (1 - 2^-k), W / 2^k,
// W / 2^(k + 1)); 0 = the panorama, 1..4 blurred, 5 = irradiance / pi
const float PROBE_LEVELS = 6.0;
vec3 probeLevel(sampler2D t, float W, vec2 uv, float k) {
    float w = W / exp2(k), h = w * 0.5, y0 = W - 2.0 * h;
    float x = fract(uv.x) * w, y = (clamp(uv.y * h, 0.5, h - 0.5) + y0) / W;
    if (x >= 0.5 && x <= w - 0.5) return textureLod(t, vec2(x / W, y), 0.0).rgb;
    // across the seam (u = 0 / 1): the last column blended into the first
    float f = x < 0.5 ? x + 0.5 : x - (w - 0.5);
    return mix(textureLod(t, vec2((w - 0.5) / W, y), 0.0).rgb, textureLod(t, vec2(0.5 / W, y), 0.0).rgb, f);
}
// radiance along d for this roughness: the level whose blur matches twice the GGX lobe (~ texel angle x 2^k), the
// irradiance level beyond the last blurred one
vec3 probeRadiance(sampler2D t, float W, vec3 d, float rough) {
    vec2 uv = panoUv(d);
    float a = rough * rough;
    float texel = 2.0 * PI / W;
    float lod = clamp(log2(max(4.0 * atan(0.64 * a) / texel, 1.0)), 0.0, PROBE_LEVELS - 1.0);  // (x 2: like three's PMREM)
    float k = floor(lod), f = lod - k;
    vec3 c = probeLevel(t, W, uv, k);
    return f > 0.0 ? mix(c, probeLevel(t, W, uv, k + 1.0), f) : c;
}
// the sky's radiance along direction d for this roughness: its filtered map (cameraDir.w = the map's width), else the
// panorama blurred towards the ambient colors
vec3 environment(vec3 d, float rough) {
    if (cameraDir.w > 0.5) return probeRadiance(envTex, cameraDir.w, d, rough) * ambientSky.w;
    vec3 amb = hemisphere(d) / PI;
    if (ambientGround.w < 0.5) return amb;
    vec3 e = texture(envTex, panoUv(d)).rgb;
    if (ambientGround.w < 1.5) e = toLinear(e);
    return mix(e * ambientSky.w, amb, clamp(rough * 1.2, 0.0, 1.0));
}
// the sky's ambient light on a surface facing n (irradiance / pi)
vec3 skyIrradiance(vec3 n) {
    return cameraDir.w > 0.5 ? probeLevel(envTex, cameraDir.w, panoUv(n), PROBE_LEVELS - 1.0) * ambientSky.w : hemisphere(n) / PI;
}
// Unity's Box Projection: the reflected point on the box walls, seen from the capture position
vec3 probeDir(int i, vec3 R) {
    if (probeMin[i].w < 0.5) return R;
    vec3 t = max((probeMax[i].xyz - vWorld) / R, (probeMin[i].xyz - vWorld) / R);
    float d = min(min(t.x, t.y), t.z);
    return normalize(vWorld + R * d - probePos[i].xyz);
}

float ggx(float NdH, float a) {
    float a2 = a * a;
    float d = NdH * NdH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
float visibility(float NdL, float NdV, float a) {
    float a2 = a * a;
    float gv = NdL * sqrt(a2 + (1.0 - a2) * NdV * NdV);
    float gl = NdV * sqrt(a2 + (1.0 - a2) * NdL * NdL);
    return 0.5 / max(gv + gl, 1e-5);
}
vec3 fresnel(vec3 f0, float VdH) { return f0 + (1.0 - f0) * pow(1.0 - VdH, 5.0); }
// split-sum environment BRDF, analytic fit (Karis)
vec2 envDfg(float rough, float NdV) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = rough * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NdV)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}
// light scattered once / several times between the microfacets (Fdez-Aguera, three.js computeMultiscattering)
void scattering(vec2 ab, vec3 f0, out vec3 single, out vec3 multi) {
    single = f0 * ab.x + ab.y;
    float ems = 1.0 - (ab.x + ab.y);
    vec3 favg = f0 + (1.0 - f0) * 0.047619;
    multi = single * favg / (1.0 - ems * favg) * ems;
}

vec3 outputTransform(vec3 c) {
    c = max(c, vec3(0.0));
    if (outParams.y > 1.5) return min(c, vec3(60000.0));  // HDR target: linear, transformed by postProcess
    if (outParams.y > 0.5) {
        vec3 x = clamp(c, 0.0, 1.0) * (255.0 / 256.0) + 0.5 / 256.0;
        c = vec3(texture(curveTex, vec2(x.r, 0.5)).r, texture(curveTex, vec2(x.g, 0.5)).r, texture(curveTex, vec2(x.b, 0.5)).r);
    } else {
        c = toSrgb(clamp(c, 0.0, 1.0));
    }
    c *= colorFilter.rgb;
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(l), c, outParams.x);
    if (outParams.z > 0.0) {
        vec2 uv = gl_FragCoord.xy * viewportInfo.zw;
        vec2 d = abs(uv - viewportInfo.xy) * outParams.z;
        if (colorFilter.w > 0.5) d.x *= vignetteColor.w;
        float f = pow(clamp(1.0 - dot(d, d), 0.0, 1.0), outParams.w * 5.0 + 1e-4);
        c *= mix(vignetteColor.rgb, vec3(1.0), f);
    }
    return clamp(c, 0.0, 1.0);
}

// soft filters of the directional shadow (PiaEngine render-three shadows.ts piaFilterShadow): Vogel disk taps rotated
// per pixel; contact hardening = blocker search by depth thresholds (a compared map can't be read raw): F(d) =
// shadowed fraction at z - d over the penumbra d would cast, mean blocker distance = integral of F / F(0)
float shadowIgn() { return fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))); }
// (radii in texels; box = the cascade's part of the map: taps never read its neighbours)
float shadowTaps(vec3 c, vec4 box, float radius, float phi, int n) {
    float s = 0.0;
    for (int i = 0; i < n; i++) {
        float r = sqrt((float(i) + 0.5) / float(n)), th = float(i) * 2.39996323 + phi;
        s += texture(shadowTex, vec3(clamp(c.xy + vec2(cos(th), sin(th)) * r * radius * shadowParams.zw, box.xy, box.zw), c.z));
    }
    return s / float(n);
}
float filterShadow(vec3 c, vec4 box, float mode) {
    float phi = shadowIgn() * 6.2831853;
    if (mode > 1.5) return shadowTaps(c, box, 3.0, phi, 16);
    float k = -mode;
    const float P0 = 2.0, P1 = 6.0, P2 = 16.0, P3 = 48.0;
    float f0 = 1.0 - shadowTaps(c, box, 1.0, phi, 4);
    float f1 = 1.0 - shadowTaps(vec3(c.xy, c.z - P0 / k), box, 0.5 * P1, phi + 1.3, 6);
    float f2 = 1.0 - shadowTaps(vec3(c.xy, c.z - P1 / k), box, 0.5 * P2, phi + 2.6, 6);
    float f3 = 1.0 - shadowTaps(vec3(c.xy, c.z - P2 / k), box, 0.5 * P3, phi + 3.9, 6);
    float fMax = max(max(f0, f1), max(f2, f3));
    if (fMax <= 0.0) return 1.0;
    float area = (f0 + f1) * 0.5 * P0 + (f1 + f2) * 0.5 * (P1 - P0) + (f2 + f3) * 0.5 * (P2 - P1) + f3 * (P3 - P2);
    return shadowTaps(c, box, 0.5 * clamp(area / fMax, 1.0, P3), phi, 16);
}

// 1 = lit, 0 = in shadow: the first (smallest) cascade holding the point, 2 texels from its border but for the last one
float shadowFactor(vec3 N) {
    int count = int(shadowParams2.x), k = 0;
    vec3 p = vec3(2.0);
    vec4 rect = vec4(0.0), bias = vec4(0.0);
    for (; k < count; k++) {
        rect = cascadeRect[k];
        bias = cascadeBias[k];
        p = (shadowMatrix[k] * vec4(vWorld + N * bias.x, 1.0)).xyz;
        vec2 border = k + 1 < count ? 1.0 - 4.0 * shadowParams.zw / rect.zw : vec2(1.0);
        if (p.z > 0.0 && p.z < 1.0 && abs(p.x) < border.x && abs(p.y) < border.y) break;
    }
    if (k >= count) return 1.0;
    vec2 uv = rect.xy + vec2(p.x * 0.5 + 0.5, 0.5 - 0.5 * p.y) * rect.zw;
    vec4 box = vec4(rect.xy + 0.5 * shadowParams.zw, rect.xy + rect.zw - 0.5 * shadowParams.zw);
    float z = p.z - bias.y;
    float s;
    if (bias.z > 1.5 || bias.z < 0.0) {
        s = filterShadow(vec3(uv, z), box, bias.z);
    } else if (bias.z > 0.5) {
        s = 0.0;
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) s += texture(shadowTex, vec3(clamp(uv + vec2(x, y) * shadowParams.zw, box.xy, box.zw), z));
        s *= 1.0 / 9.0;
    } else {
        s = texture(shadowTex, vec3(uv, z));
    }
    return mix(1.0, s, shadowParams.y);
}

// 1 = lit, 0 = in shadow: a light's atlas tile (point: the cube face of the major axis, faces +X -X +Y -Y
// +Z -Z); L = towards the light
float localShadow(int tile, bool point, vec3 N, vec3 L) {
    if (point) {
        vec3 a = abs(L);
        tile += a.x >= a.y && a.x >= a.z ? (L.x < 0.0 ? 0 : 1) : a.y >= a.z ? (L.y < 0.0 ? 2 : 3) : (L.z < 0.0 ? 4 : 5);
    }
    vec4 prm = tileParams[tile];
    vec4 p = tileMatrix[tile] * vec4(vWorld + N * prm.y + L * prm.z, 1.0);
    if (p.w <= 0.0) return 1.0;
    p.xyz /= p.w;
    if (p.z <= 0.0 || p.z >= 1.0) return 1.0;
    vec4 r = tileRect[tile];
    float texel = localShadowInfo.x;
    // taps stay inside the tile (neighbours hold other views)
    vec2 uv = r.xy + clamp(vec2(p.x * 0.5 + 0.5, 0.5 - 0.5 * p.y), 0.0, 1.0) * r.zw;
    uv = clamp(uv, r.xy + vec2(texel * 1.5), r.xy + r.zw - vec2(texel * 1.5));
    float s;
    if (prm.w > 0.5) {
        s = 0.0;
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) s += texture(localShadowTex, vec3(uv + vec2(x, y) * texel, p.z));
        s *= 1.0 / 9.0;
    } else {
        s = texture(localShadowTex, vec3(uv, p.z));
    }
    return mix(1.0, s, prm.x);
}

// the built-in main's baked lightmap: irradiance / pi replacing the hemisphere ambient (x < 0 = none)
vec3 gLightmap = vec3(-1.0);

// light i at the fragment: direction towards it and its color x falloff x shadow (no N.L). `back`: also where the
// surface faces away (toon ramps)
vec3 lightAt(int i, vec3 N, bool back, out vec3 L) {
    Light li = lights[i];
    float atten = 1.0;
    if (li.position.w < 0.5) {
        L = -li.direction.xyz;
    } else {
        vec3 lv = li.position.xyz - vWorld;
        float d = max(length(lv), 1e-4);
        L = lv / d;
        atten = 1.0 / max(pow(d, li.params.y), 0.01);
        if (li.color.w > 0.0) {
            float r = d / li.color.w;
            float w = clamp(1.0 - r * r * r * r, 0.0, 1.0);
            atten *= w * w;
        }
        if (li.position.w > 1.5) atten *= smoothstep(li.direction.w, li.params.x, dot(-L, li.direction.xyz));
    }
    if (atten <= 0.0 || (!back && dot(N, L) <= 0.0)) return vec3(0.0);
    if (extra.x > 0.5) {
        if (i == int(shadowParams.x)) atten *= shadowFactor(N);
        else if (li.params.z > -0.5) atten *= localShadow(int(li.params.z), li.position.w > 0.5 && li.position.w < 1.5, N, L);
    }
    return li.color.rgb * atten;
}
// irradiance / pi of the light probe (three.js shGetIrradianceAt)
vec3 lightProbeIrradiance(vec3 n) {
    vec3 r = probeSH[0].rgb * 0.886227;
    r += (probeSH[1].rgb * n.y + probeSH[2].rgb * n.z + probeSH[3].rgb * n.x) * (2.0 * 0.511664);
    r += (probeSH[4].rgb * (n.x * n.y) + probeSH[5].rgb * (n.y * n.z) + probeSH[7].rgb * (n.x * n.z)) * (2.0 * 0.429043);
    r += probeSH[6].rgb * (0.743125 * n.z * n.z - 0.247708);
    r += probeSH[8].rgb * (0.429043 * (n.x * n.x - n.y * n.y));
    return max(r, vec3(0.0)) * (probeSH[0].w / PI);
}
// diffuse environment light / pi around N: the draw's light probe, else its reflection probes, else the sky
vec3 indirectDiffuse(vec3 N) {
    if (probeSH[0].w > 0.0) return lightProbeIrradiance(N);
    if (probe.x < 0.0) return skyIrradiance(N);
    int i = int(probe.x);
    vec3 irr = probeLevel(probeTex1, probePos[i].w, panoUv(N), PROBE_LEVELS - 1.0) * probeMax[i].w;
    if (probe.z > 0.999) return irr;
    vec3 irr2;
    if (probe.y >= 0.0) {
        int j = int(probe.y);
        irr2 = probeLevel(probeTex2, probePos[j].w, panoUv(N), PROBE_LEVELS - 1.0) * probeMax[j].w;
    } else {
        irr2 = skyIrradiance(N);
    }
    return mix(irr2, irr, probe.z);
}

// lit color (linear) of a surface: base color, world normal facing the viewer, metallic, roughness, ambient occlusion
// of the indirect light (Lambert + GGX for every light, the shadow of one, hemisphere ambient, environment reflection)
vec3 shadeAO(vec3 baseRgb, vec3 N, float metallic, float roughness, float ao, float indirect) {
    vec3 V = cameraPos.w > 0.5 ? -cameraDir.xyz : normalize(cameraPos.xyz - vWorld);
    // curved surfaces smaller than a pixel: rougher (three.js geometryRoughness)
    vec3 gn = normalize(vNormal);
    vec3 dn = max(abs(dFdx(gn)), abs(dFdy(gn)));
    float rough = min(max(roughness, 0.045) + max(max(dn.x, dn.y), dn.z), 1.0);
    float a = rough * rough;
    vec3 diffuse = baseRgb * (1.0 - metallic);
    vec3 f0 = mix(vec3(0.04), baseRgb, metallic);
    float NdV = max(dot(N, V), 1e-4);
    vec2 ab = envDfg(rough, NdV);
    vec3 energy = 1.0 + f0 * (1.0 / (ab.x + ab.y) - 1.0);  // multiple scattering of the lights' lobe
    vec3 direct = vec3(0.0);
    int n = int(counts.x);
    for (int i = 0; i < n; i++) {
        vec3 L;
        vec3 radiance = lightAt(i, N, false, L) * max(dot(N, L), 0.0);
        float NdL = dot(N, L);
        if (NdL <= 0.0 || dot(radiance, radiance) <= 0.0) continue;
        vec3 H = normalize(L + V);
        float NdH = max(dot(N, H), 0.0), VdH = max(dot(V, H), 0.0);
        vec3 F = fresnel(f0, VdH);
        // URP on half-precision platforms (Switch, mobile) clamps its specular term to 100 (light units without pi)
        vec3 Fd = fresnel(vec3(0.04), VdH);
        direct += radiance * (diffuse / PI * (1.0 - Fd) + F * energy * (min(ggx(NdH, a) * visibility(NdL, NdV, a), 100.0 / PI) * (1.0 - extra.z)));
    }
    vec3 R = reflect(-V, N);
    // indirect light: the sky (hemisphere + environment) or the draw's reflection probes
    vec3 env, irr = indirectDiffuse(N);
    if (probe.x >= 0.0) {
        int i = int(probe.x);
        env = probeRadiance(probeTex1, probePos[i].w, probeDir(i, R), rough) * probeMax[i].w;
        if (probe.z < 0.999) {
            vec3 env2;
            if (probe.y >= 0.0) {
                int j = int(probe.y);
                env2 = probeRadiance(probeTex2, probePos[j].w, probeDir(j, R), rough) * probeMax[j].w;
            } else {
                env2 = environment(R, rough);
            }
            env = mix(env2, env, probe.z);
        }
    } else {
        env = environment(R, rough);
    }
    vec3 diffIrr = irr;
    if (gLightmap.x >= 0.0) diffIrr = gLightmap, irr = vec3(0.0);  // a lightmap replaces the environment's diffuse
    vec3 s0, m0, s1, m1;
    scattering(ab, vec3(0.04), s0, m0);
    scattering(ab, baseRgb, s1, m1);
    vec3 ambient = diffIrr * diffuse * (1.0 - s0 - m0);
    vec3 spec = (env * mix(s0, s1, metallic) + irr * mix(m0, m1, metallic)) * (1.0 - extra.z);
    // specular occlusion (Lagarde, three.js computeSpecularOcclusion)
    float so = ao >= 1.0 ? 1.0 : clamp(pow(NdV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
    return direct + (ambient * ao + spec * so) * indirect;
}
// the same without occlusion. Custom mesh programs (gfx3d.h createMeshShader: everything above the built-in material
// section of this file + the app's code) call it too
vec3 shade(vec3 baseRgb, vec3 N, float metallic, float roughness) { return shadeAO(baseRgb, N, metallic, roughness, 1.0, 1.0); }
// `occlusion` scales all the indirect light alike (surface shaders' o.Occlusion)
vec3 shadeOccluded(vec3 baseRgb, vec3 N, float metallic, float roughness, float occlusion) { return shadeAO(baseRgb, N, metallic, roughness, 1.0, occlusion); }

// fog + the output transform: the premultiplied target color
vec4 finish(vec3 c, float alpha) {
    if (fogColor.w > 0.5) {
        float depth = dot(vWorld - cameraPos.xyz, cameraDir.xyz);
        c = mix(c, fogColor.rgb, smoothstep(fogParams.x, fogParams.y, depth));
    }
    return vec4(outputTransform(c) * alpha, alpha);
}

// ---- built-in material (app programs are composed from the text above this line: they use slots 4.. themselves)
layout (binding = 4) uniform sampler2D normalMap;
layout (binding = 5) uniform sampler2D metallicMap;
layout (binding = 6) uniform sampler2D occlusionMap;
layout (binding = 7) uniform sampler2D emissionMap;
layout (binding = 13) uniform sampler2D lightMapTex;  // Draw3D::lightMap (RGBM: rgb² x a x 16 = irradiance / pi)
layout (location = 4) in vec2 vUv1;
layout (location = 5) in vec2 vTree;  // tree billboards (extra.y = 2): blend of the views, fade

// tangent-space normal -> world, frame from screen derivatives (three.js getTangentFrame; face = -1 on back faces). uvs
// run top-down (v 0 = the first texture row), so the bitangent points down the image and a normal map's green up
vec3 perturbNormal(vec3 N, vec3 mapN, float face) {
    vec3 q0 = dFdx(vWorld), q1 = dFdy(vWorld);
    vec2 st0 = dFdx(vUv), st1 = dFdy(vUv);
    vec3 q1perp = cross(q1, N), q0perp = cross(N, q0);
    vec3 T = q1perp * st0.x + q0perp * st1.x;
    vec3 B = q1perp * st0.y + q0perp * st1.y;
    float det = max(dot(T, T), dot(B, B));
    float s = det == 0.0 ? 0.0 : face * inversesqrt(det);
    mapN.xy *= maps.x;
    return normalize(T * (mapN.x * s) - B * (mapN.y * s) + N * mapN.z);
}

void main() {
    vec4 base = color * vColor;
    if (surface.w > 0.5) {
        vec4 t = texture(baseMap, vUv);
        if (extra.y > 1.5) {
            if (vTree.y < 1.0 && vTree.y <= fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))))) discard;
            t = mix(t, texture(baseMap, vUv1), vTree.x);
        }
        base *= vec4(toLinear(t.rgb), t.a);
    }
    if (surface.z > 0.0 && base.a < surface.z) discard;
    if (probe.w > 0.5) base.a = 1.0;  // not blended: alpha only cuts out
    vec3 c;
    if (emission.w > 0.5) {
        c = base.rgb;
    } else {
        vec3 N = normalize(vNormal);
        float face = gl_FrontFacing || extra.y > 0.5 ? 1.0 : -1.0;
        N *= face;
        if (maps.y > 0.5) N = perturbNormal(N, texture(normalMap, vUv).xyz * 2.0 - 1.0, face);
        float metallic = surface.x, rough = surface.y, ao = 1.0;
        if (maps.z > 0.5) {
            vec4 m = texture(metallicMap, vUv);
            if (maps.z < 1.5) { metallic *= m.b; rough *= m.g; }
            else { metallic *= m.r; rough = 1.0 - (1.0 - rough) * m.a; }
        }
        if (maps2.z > 0.5) {
            vec4 o = texture(occlusionMap, vUv);
            ao = mix(1.0, maps2.y > 0.5 ? o.g : o.r, maps2.x);
        }
        if (maps2.w > 0.5) {
            vec4 l = texture(lightMapTex, vUv1);
            gLightmap = l.rgb * l.rgb * (l.a * 16.0);
        }
        c = shadeAO(base.rgb, N, metallic, rough, ao, 1.0);
    }
    vec3 e = emission.rgb;
    if (maps.w > 0.5) e *= toLinear(texture(emissionMap, vUv).rgb);
    c += e;
    outColor = finish(c, base.a);
}
