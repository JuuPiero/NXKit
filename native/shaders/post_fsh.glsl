#version 460
// NXKit post-processing (gfx3d.h postProcess): bloom chain passes and the final composite.
// mode 0 = prefilter (4 bilinear taps = a 4 x 4 box, clamp, soft-knee threshold), 1 = downsample (dual Kawase),
// 2 = upsample (9-tap tent of the lower level mixed with this level by scatter), 3 = composite (lens distortion,
// chromatic aberration, hdr + bloom,
// then the output transform like mesh_fsh or the grading LUT + vignette + film grain), 4 = FXAA (an LDR image into the target); automatic exposure:
// 5 = log luminance (64 x 64, center weighted), 6 = 4 x 4 average, 7 = adaptation (1 x 1, secondTex = last frame's);
// volumetric fog: 8 = march (half resolution), 9 = temporal (secondTex = history), 10 = composite (blended into the HDR
// image: rgb = in-scattered light, a = transmittance); passes reading the depth (PostPasses3D): 11 = SSAO, 12 = AO
// multiplied into the image, 13-15 = Gaussian depth of field (prefilter, blur, composite), 16-18 = Bokeh, 19 = camera
// motion blur, 20 = Panini projection; reflection probe maps (gfx3d.h createProbeMap, viewport = one level's rect of
// the atlas): 21 = a cube face (srcTex) into the panorama, 22 = blurred level probeInfo.x from the level above,
// 23 = irradiance / pi of the last level.

layout (location = 0) in vec2 vUv;
layout (location = 0) out vec4 outColor;

layout (binding = 0) uniform sampler2D srcTex;
layout (binding = 1) uniform sampler2D secondTex;
layout (binding = 2) uniform sampler2D curveTex;
layout (binding = 3) uniform sampler2D exposureTex;  // 1 x 1: adapted exposure in stops (red)
layout (binding = 4) uniform sampler2D depthTex;     // fog: the HDR image's depth (clip z 0..1)
layout (binding = 5) uniform sampler2DShadow shadowTex;  // fog: the main light's shadow map
layout (binding = 6) uniform sampler2D lutTex;       // composite: grading LUT strip (OutputTransform::lut)

layout (binding = 7) uniform samplerCube cubeTex;     // 24: a cube map to store as a probe's panorama
layout (std140, binding = 0) uniform Post {
    vec4 texel;         // 1 / source size xy, z = mode
    vec4 bloomParams;   // threshold, knee (absolute), clamp, scatter
    vec4 bloomTint;     // tint x intensity, w = 1 bloom on
    vec4 outParams;     // saturation, curve on, vignette intensity, vignette smoothness
    vec4 colorFilter;   // w = vignette rounded
    vec4 vignetteColor; // w = viewport aspect
    vec4 viewportInfo;  // vignette center xy, 1 / viewport size zw
    vec4 exposureParams; // adapt: key log2, compensation, min, max | luminance: center weight, aspect
    vec4 exposureAdapt;  // dt, speed dark -> light, light -> dark, history valid
    vec4 exposureOn;     // x = 1: the image is multiplied by exp2(exposure)
    mat4 invViewProj;    // fog: clip -> world
    mat4 prevViewProj;   // fog: last frame's world -> clip
    vec4 fogParams;      // density, base height, ln 2 / falloff, max distance
    vec4 fogParams2;     // anisotropy, light intensity, steps, frame
    vec4 fogAlbedo;      // w = shadow strength
    vec4 fogAmbient;     // w = shadow cascades (0 = no shadow map)
    vec4 fogLight;       // towards the light
    vec4 fogLightColor;  // w = history valid
    vec4 fogTexel;       // 1 / size, size of the fog image
    vec4 zParams;        // projection [10], [14], 1 = orthographic
    vec4 grade;          // composite: 1 = grading LUT (2 = on display values, 3 = display values without LUT), LUT size, time (s), target height
    vec4 chroma;         // chromatic aberration intensity
    vec4 distortion;     // URP lens distortion: theta (1 / theta), sigma, 1 / scale, intensity x 100
    vec4 distortionCenter;  // center x 2 - 1 (y up), x / y multipliers
    vec4 grain;          // film grain: intensity, response, cell size (px)
    mat4 viewProj;       // passes: world -> clip
    vec4 ssao;           // intensity, radius, samples, falloff distance
    vec4 ssaoTexel;      // 1 / depth size, AO image size
    vec4 dof;            // Gaussian: start, end, max radius | Bokeh: focus distance, max CoC, max radius, 1 / aspect
    vec4 dofDir;         // Gaussian blur step (uv), high quality
    vec4 bokeh;          // blades, rotation, curvature
    vec4 motion;         // intensity, clamp, samples
    vec4 panini;         // view extents, distance, crop scale
    vec4 probeInfo;      // probe passes: target level, cube level (24) / linear source (25), source texels per texel (25)
    mat4 shadowMatrix[4]; // fog: world -> each shadow cascade's clip space
    vec4 cascadeRect[4];  // fog: where each cascade is in the map (uv)
    vec4 cascadeBias;     // fog: depth bias of each cascade
};

// clip y up = texture row 0 (render targets): uv (0, 0) = top left
vec3 worldAt(vec2 uv, float z) {
    vec4 p = invViewProj * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    return p.xyz / p.w;
}
float eyeDepth(float d) { return zParams.z > 0.5 ? (zParams.y - d) / zParams.x : zParams.y / (d + zParams.x); }
float fogShadow(vec3 P) {
    int count = int(fogAmbient.w);
    for (int k = 0; k < count; k++) {
        vec3 c = (shadowMatrix[k] * vec4(P, 1.0)).xyz;
        if (c.z <= 0.0 || c.z >= 1.0 || abs(c.x) >= 0.998 || abs(c.y) >= 0.998) continue;
        vec2 uv = cascadeRect[k].xy + vec2(c.x * 0.5 + 0.5, 0.5 - 0.5 * c.y) * cascadeRect[k].zw;
        return mix(1.0, texture(shadowTex, vec3(uv, c.z - cascadeBias[k])), fogAlbedo.w);
    }
    return 1.0;
}
float fogIgn(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }

float exposureScale() { return exposureOn.x > 0.5 ? exp2(texture(exposureTex, vec2(0.5)).r) : 1.0; }

vec3 toSrgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }

vec3 outputTransform(vec3 c) {
    c = max(c, vec3(0.0));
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

// ---- composite with a grading LUT (OutputTransform::lut) and lens effects (URP's Uber pass order)

// URP's DistortUV on y-up coordinates (uv (0, 0) = top left here)
vec2 lensUv(vec2 uvTop) {
    if (distortion.w == 0.0) return uvTop;
    vec2 uv = vec2(uvTop.x, 1.0 - uvTop.y);
    uv = (uv - 0.5) * distortion.z + 0.5;
    vec2 ruv = distortionCenter.zw * (uv - 0.5 - distortionCenter.xy);
    float ru = max(length(ruv), 1e-5);
    if (distortion.w > 0.0) ru = tan(ru * distortion.x) / (ru * distortion.y);
    else ru = (1.0 / ru) * distortion.x * atan(ru * distortion.y);
    uv = uv + ruv * (ru - 1.0);
    return vec2(uv.x, 1.0 - uv.y);
}
float logC(float x) { return x > 0.011361 ? 0.244161 * log2(5.555556 * x + 0.047996) * 0.30103 + 0.386036 : 5.301883 * x + 0.092819; }
vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
// display values (OutputTransform::display): exact grid up to 1, brighter ones (bloom) squeezed into the last quarter
vec3 displayShaper(vec3 c) { return mix(c * 24.0, 31.0 - 7.0 / max(c, vec3(1e-3)), step(1.0, c)) * (1.0 / 31.0); }
vec3 lutLookup(vec3 c) {
    float n = grade.y;
    vec3 uvw = clamp(grade.x > 1.5 ? displayShaper(c) : vec3(logC(c.r), logC(c.g), logC(c.b)), 0.0, 1.0) * (n - 1.0);
    float slice = floor(uvw.z);
    float f = uvw.z - slice;
    vec2 xy = vec2((uvw.x + 0.5 + slice * n) / (n * n), (uvw.y + 0.5) / n);
    vec3 a = texture(lutTex, xy).rgb;
    vec3 b = texture(lutTex, xy + vec2(1.0 / n, 0.0)).rgb;
    return mix(a, b, f);
}
float grainHash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 gradedOutput(vec3 c) {
    bool display = grade.x > 1.5;
    c = max(c, vec3(0.0));
    if (grade.x < 2.5) c = lutLookup(c);
    if (!display) c = toLinear(c);
    if (outParams.z > 0.0) {
        vec2 uv = gl_FragCoord.xy * viewportInfo.zw;
        vec2 d = abs(uv - viewportInfo.xy) * outParams.z;
        if (colorFilter.w > 0.5) d.x *= vignetteColor.w;
        float f = pow(clamp(1.0 - dot(d, d), 0.0, 1.0), outParams.w * 5.0 + 1e-4);
        c *= mix(vignetteColor.rgb, vec3(1.0), f);
    }
    if (grain.x > 0.0) {
        vec2 g = floor(vec2(gl_FragCoord.x, grade.w - gl_FragCoord.y) / grain.z);
        float n = grainHash(g + fract(grade.z * 7.0) * 113.0) * 2.0 - 1.0;
        float resp = mix(1.0, 1.0 - clamp(dot(clamp(c, 0.0, 1.0), vec3(0.2126729, 0.7151522, 0.072175)), 0.0, 1.0), grain.y);
        c += c * n * grain.x * resp;
    }
    c = clamp(c, 0.0, 1.0);
    return display ? c : toSrgb(c);
}

vec3 tap(vec2 uv) { return texture(srcTex, uv).rgb; }

// ---- passes reading the depth (PostPasses3D; com.pia.urp's shaders on y-down uvs and [0, 1] clip depth)
float rawDepth(vec2 uv) { return texture(depthTex, uv).r; }
vec2 uvOfClip(vec4 c) { return vec2(c.x / c.w * 0.5 + 0.5, 0.5 - 0.5 * c.y / c.w); }
float ssaoHash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
vec3 neighbourAt(vec2 uv) { return worldAt(uv, rawDepth(uv)); }
float ambientVisibility(vec2 uv) {
    float d = rawDepth(uv);
    if (d >= 0.999999) return 1.0;
    vec3 P = worldAt(uv, d);
    // normal from the closer neighbour on each axis (no seams at depth edges)
    vec2 t = ssaoTexel.xy;
    vec3 px = neighbourAt(uv + vec2(t.x, 0.0)) - P, nx = P - neighbourAt(uv - vec2(t.x, 0.0));
    vec3 py = neighbourAt(uv + vec2(0.0, t.y)) - P, ny = P - neighbourAt(uv - vec2(0.0, t.y));
    vec3 dx = dot(px, px) < dot(nx, nx) ? px : nx;
    vec3 dy = dot(py, py) < dot(ny, ny) ? py : ny;
    vec3 N = normalize(cross(dx, dy));
    if (dot(N, worldAt(uv, 0.0) - P) < 0.0) N = -N;
    vec3 up = abs(N.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 T = normalize(cross(up, N));
    vec3 B = cross(N, T);
    float rnd = ssaoHash(uv * ssaoTexel.zw) * 6.2831853;
    float eye0 = eyeDepth(d);
    float occ = 0.0;
    float n = ssao.z;
    for (int i = 0; i < 16; i++) {
        float fi = float(i);
        if (fi >= n) break;
        float r = (fi + 0.5) / n;
        float a = rnd + fi * 2.3999632;
        vec3 dir = (T * cos(a) + B * sin(a)) * sqrt(r) + N * sqrt(1.0 - r);
        vec3 S = P + dir * ssao.y * mix(0.1, 1.0, r * r);
        vec4 c = viewProj * vec4(S, 1.0);
        float sampleEye = eyeDepth(c.z / c.w);
        float sceneEye = eyeDepth(rawDepth(uvOfClip(c)));
        // the scene is in front of the sample (within the radius: no halos around far-apart objects)
        float range = smoothstep(0.0, 1.0, ssao.y / max(abs(eye0 - sceneEye), 1e-4));
        occ += (sceneEye < sampleEye - 0.002 * eye0 ? 1.0 : 0.0) * range;
    }
    float fade = 1.0 - smoothstep(ssao.w * 0.8, ssao.w, eye0);
    return pow(clamp(1.0 - occ / n * fade, 0.0, 1.0), ssao.x);
}
float gaussCoc(vec2 uv) { return clamp((eyeDepth(rawDepth(uv)) - dof.x) / max(dof.y - dof.x, 1e-4), 0.0, 1.0); }
float bokehCoc(vec2 uv) {
    float d = max(eyeDepth(rawDepth(uv)), 1e-4);
    return clamp((1.0 - dof.x / d) * dof.y, -dof.z, dof.z);
}
vec2 paniniGeneric(vec2 viewPos, float d) {
    float viewDist = 1.0 + d;
    float viewHypSq = viewPos.x * viewPos.x + viewDist * viewDist;
    float isectD = viewPos.x * d;
    float isectDiscrim = viewHypSq - isectD * isectD;
    float cylDistMinusD = (-isectD * viewPos.x + viewDist * sqrt(isectDiscrim)) / viewHypSq;
    float cylDist = cylDistMinusD + d;
    vec2 cylPos = viewPos * (cylDist / viewDist);
    return cylPos / (cylDist - d);
}
// ---- reflection probe maps: level k of an atlas of width W = rect (0, W (1 - 2^-k), W / 2^k, W / 2^(k + 1))
const float PROBE_PI = 3.14159265;
// panorama uv (row 0 = up) -> direction (inverse of mesh_fsh panoUv)
vec3 probePanoDir(vec2 uv) {
    float th = uv.y * PROBE_PI, ph = (uv.x - 0.5) * 2.0 * PROBE_PI;
    return vec3(sin(th) * sin(ph), cos(th), -sin(th) * cos(ph));
}
// bilinear read of level k at panorama uv (v clamped inside the level's rect, u wraps)
vec3 probeLevel(sampler2D t, vec2 uv, float k) {
    float W = float(textureSize(t, 0).x);
    float w = W / exp2(k), h = w * 0.5, y0 = W - 2.0 * h;
    float x = fract(uv.x) * w, y = (clamp(uv.y * h, 0.5, h - 0.5) + y0) / W;
    if (x >= 0.5 && x <= w - 0.5) return textureLod(t, vec2(x / W, y), 0.0).rgb;
    // across the seam (u = 0 / 1): the last column blended into the first
    float f = x < 0.5 ? x + 0.5 : x - (w - 0.5);
    return mix(textureLod(t, vec2((w - 0.5) / W, y), 0.0).rgb, textureLod(t, vec2(0.5 / W, y), 0.0).rgb, f);
}
vec4 probePass(int mode) {
    if (mode == 24) return vec4(textureLod(cubeTex, probePanoDir(vUv), probeInfo.y).rgb, 1.0);
    if (mode == 21) {
        // viewProj = the face's projection x rotation: the panorama texels the face covers
        vec4 c = viewProj * vec4(probePanoDir(vUv), 0.0);
        if (c.w <= 1e-6) discard;
        vec2 ndc = c.xy / c.w;
        if (abs(ndc.x) > 1.001 || abs(ndc.y) > 1.001) discard;
        return vec4(textureLod(srcTex, vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), 0.0).rgb, 1.0);
    }
    if (mode == 25) {
        // an equirectangular image resampled: a grid of taps covers the texels under this one
        vec2 px = 1.0 / vec2(textureSize(srcTex, 0));
        float n = clamp(ceil(probeInfo.z), 1.0, 8.0);
        vec3 sum = vec3(0.0);
        for (float j = 0.5; j < n; j += 1.0)
            for (float i = 0.5; i < n; i += 1.0) {
                vec2 o = (vec2(i, j) / n - 0.5) * max(probeInfo.z, 0.0);
                vec3 c = textureLod(srcTex, vec2(fract(vUv.x + o.x * px.x), vUv.y + o.y * px.y), 0.0).rgb;
                sum += probeInfo.y > 0.5 ? c : toLinear(c);
            }
        return vec4(min(sum / (n * n), vec3(60000.0)), 1.0);
    }
    float k = probeInfo.x;
    float W = float(textureSize(srcTex, 0).x);
    if (mode == 22) {
        // 3 x 3 tent of the level above at its texel spacing (wider across u near the poles)
        float sw = W / exp2(k - 1.0), sh = sw * 0.5;
        float s = max(sin(vUv.y * PROBE_PI), 0.15);
        vec2 st = vec2(min(1.0 / (sw * s), 0.25), 1.0 / sh);
        vec3 sum = vec3(0.0);
        for (int j = -1; j <= 1; j++)
            for (int i = -1; i <= 1; i++) {
                float wt = (2.0 - abs(float(i))) * (2.0 - abs(float(j)));
                sum += probeLevel(srcTex, vUv + vec2(float(i), float(j)) * st, k - 1.0) * wt;
            }
        return vec4(sum / 16.0, 1.0);
    }
    // 23: E / pi = sum of L cos(theta_n) dw / pi over the texels of level k - 2 (dw = 2 pi / w x pi / h x sin theta);
    // float arithmetic only: Eden's shader recompiler has no IMAD (integer multiply-add)
    vec3 n = probePanoDir(vUv);
    float w = W / exp2(k - 2.0), h = w * 0.5, y0 = W - 2.0 * h;
    vec3 sum = vec3(0.0);
    for (float j = 0.5; j < h; j += 1.0) {
        float th = j / h * PROBE_PI;
        for (float i = 0.5; i < w; i += 1.0) {
            vec3 d = probePanoDir(vec2(i / w, j / h));
            float c = dot(n, d);
            if (c > 0.0) sum += textureLod(srcTex, vec2(i, y0 + j) / W, 0.0).rgb * (c * sin(th));
        }
    }
    return vec4(sum * (2.0 * PROBE_PI / (w * h)), 1.0);
}

vec4 depthPass(int mode) {
    vec2 uv = vUv;
    if (mode == 11) {
        float v = ambientVisibility(uv);
        return vec4(v, v, v, 1.0);
    } else if (mode == 12) {
        // AO blurred 3 x 3, multiplied into the image through the transmittance blend
        float ao = 0.0;
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) ao += texture(srcTex, uv + vec2(float(x), float(y)) * texel.xy).r;
        return vec4(0.0, 0.0, 0.0, ao / 9.0);
    } else if (mode == 13) {
        return vec4(tap(uv), gaussCoc(uv));
    } else if (mode == 14) {
        // separable blur weighted by the samples' CoC (no sharp foreground bleeding)
        vec4 c0 = texture(srcTex, uv);
        vec3 sum = c0.rgb * 0.2270270 * max(c0.a, 1e-3);
        float wsum = 0.2270270 * max(c0.a, 1e-3);
        float hq = dofDir.z;
        for (int i = 1; i <= 6; i++) {
            if (i > 4 && hq < 0.5) break;
            float fi = float(i);
            float w = exp(-fi * fi / (hq > 0.5 ? 18.0 : 8.0));
            vec4 a = texture(srcTex, uv + dofDir.xy * fi), b = texture(srcTex, uv - dofDir.xy * fi);
            sum += a.rgb * w * a.a + b.rgb * w * b.a;
            wsum += w * (a.a + b.a);
        }
        return vec4(sum / max(wsum, 1e-4), c0.a);
    } else if (mode == 15) {
        return vec4(mix(tap(uv), texture(secondTex, uv).rgb, gaussCoc(uv)), 1.0);
    } else if (mode == 16) {
        return vec4(tap(uv), bokehCoc(uv) / dof.z * 0.5 + 0.5);
    } else if (mode == 17) {
        // gather over a disc of max radius (golden-angle spiral), shaped by the aperture blades
        vec4 c0 = texture(srcTex, uv);
        float coc0 = abs(c0.a * 2.0 - 1.0);
        vec3 sum = c0.rgb;
        float wsum = 1.0;
        float seg = 6.2831853 / bokeh.x;
        for (int i = 1; i < 48; i++) {
            float fi = float(i);
            float r = sqrt(fi / 48.0);
            float th = fi * 2.3999632;
            float a = mod(th - bokeh.y, seg) - seg * 0.5;
            r *= mix(cos(seg * 0.5) / cos(a), 1.0, bokeh.z);
            vec4 s = texture(srcTex, uv + vec2(cos(th), sin(th)) * r * vec2(dof.w, 1.0) * dof.z);
            float sc = abs(s.a * 2.0 - 1.0);
            float w = smoothstep(r - 0.1, r, max(sc, min(sc, coc0)));
            sum += s.rgb * w;
            wsum += w;
        }
        return vec4(sum / wsum, c0.a);
    } else if (mode == 18) {
        float t = clamp(abs(bokehCoc(uv)) / dof.z * 3.0, 0.0, 1.0);
        return vec4(mix(tap(uv), texture(secondTex, uv).rgb, t), 1.0);
    } else if (mode == 19) {
        // camera motion blur: each pixel reprojected with the previous frame's view-projection
        vec3 P = worldAt(uv, min(rawDepth(uv), 0.9999999));
        vec2 vel = (uv - uvOfClip(prevViewProj * vec4(P, 1.0))) * motion.x;
        float len = length(vel);
        if (len > motion.y) vel *= motion.y / len;
        if (len < 1e-5) return vec4(tap(uv), 1.0);
        vec3 sum = vec3(0.0);
        float n = motion.z;
        for (int i = 0; i < 12; i++) {
            if (float(i) >= n) break;
            sum += tap(uv + vel * ((float(i) + 0.5) / n - 0.5));
        }
        return vec4(sum / n, 1.0);
    }
    // 20: Panini projection
    vec2 viewPos = (2.0 * uv - 1.0) * panini.xy * panini.w;
    vec2 p = paniniGeneric(viewPos, panini.z) / panini.xy * 0.5 + 0.5;
    return vec4(tap(p), 1.0);
}

void main() {
    int mode = int(texel.z + 0.5);
    vec2 t = texel.xy;
    if (mode == 0) {
        vec3 c = (tap(vUv + t * vec2(-1.0, -1.0)) + tap(vUv + t * vec2(1.0, -1.0)) + tap(vUv + t * vec2(-1.0, 1.0)) + tap(vUv + t)) * 0.25;
        c = min(max(c * exposureScale(), vec3(0.0)), vec3(bloomParams.z));
        float b = max(c.r, max(c.g, c.b));
        float knee = bloomParams.y;
        float soft = clamp(b - bloomParams.x + knee, 0.0, 2.0 * knee);
        soft = soft * soft / (4.0 * knee + 1e-4);
        c *= max(b - bloomParams.x, soft) / max(b, 1e-4);
        outColor = vec4(c, 1.0);
    } else if (mode == 1) {
        vec3 c = tap(vUv) * 4.0 + tap(vUv - t) + tap(vUv + t) + tap(vUv + vec2(t.x, -t.y)) + tap(vUv - vec2(t.x, -t.y));
        outColor = vec4(c * 0.125, 1.0);
    } else if (mode == 2) {
        vec3 s = tap(vUv + t * vec2(-1.0, -1.0)) + tap(vUv + t * vec2(1.0, -1.0)) + tap(vUv + t * vec2(-1.0, 1.0)) + tap(vUv + t)
               + 2.0 * (tap(vUv + vec2(0.0, -t.y)) + tap(vUv + vec2(0.0, t.y)) + tap(vUv + vec2(-t.x, 0.0)) + tap(vUv + vec2(t.x, 0.0)))
               + 4.0 * tap(vUv);
        outColor = vec4(mix(texture(secondTex, vUv).rgb, s * (1.0 / 16.0), bloomParams.w), 1.0);
    } else if (mode == 4) {
        // FXAA (the classic console version: 5 taps for the edge direction, 4 along it)
        const vec3 W = vec3(0.299, 0.587, 0.114);
        vec3 nw = tap(vUv - t), ne = tap(vUv + vec2(t.x, -t.y)), sw = tap(vUv + vec2(-t.x, t.y)), se = tap(vUv + t), m = tap(vUv);
        float lNW = dot(nw, W), lNE = dot(ne, W), lSW = dot(sw, W), lSE = dot(se, W), lM = dot(m, W);
        float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE))), lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
        vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
        float reduce = max((lNW + lNE + lSW + lSE) * (0.25 / 8.0), 1.0 / 128.0);
        dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + reduce), vec2(-8.0), vec2(8.0)) * t;
        vec3 a = 0.5 * (tap(vUv + dir * (1.0 / 3.0 - 0.5)) + tap(vUv + dir * (2.0 / 3.0 - 0.5)));
        vec3 b = a * 0.5 + 0.25 * (tap(vUv - dir * 0.5) + tap(vUv + dir * 0.5));
        float lB = dot(b, W);
        outColor = vec4((lB < lMin || lB > lMax) ? a : b, 1.0);
    } else if (mode == 5) {
        vec3 c = (tap(vUv + t * vec2(-0.5, -0.5)) + tap(vUv + t * vec2(0.5, -0.5)) + tap(vUv + t * vec2(-0.5, 0.5)) + tap(vUv + t * 0.5)) * 0.25;
        float l = clamp(dot(max(c, vec3(0.0)), vec3(0.2126729, 0.7151522, 0.072175)), 1e-4, 6e4);
        if (l != l) l = 1e-4;
        vec2 d = (vUv - 0.5) * vec2(exposureParams.y, 1.0);
        float w = mix(1.0, exp(-dot(d, d) * 8.0), exposureParams.x);
        outColor = vec4(log2(l) * w, w, 0.0, 1.0);
    } else if (mode == 6) {
        outColor = (texture(srcTex, vUv - t) + texture(srcTex, vUv + vec2(t.x, -t.y)) + texture(srcTex, vUv + vec2(-t.x, t.y)) + texture(srcTex, vUv + t)) * 0.25;
    } else if (mode == 7) {
        vec4 a = texture(srcTex, vec2(0.5));
        float avg = a.g > 1e-6 ? a.r / a.g : 0.0;
        float target = clamp(exposureParams.x - avg + exposureParams.y, exposureParams.z, exposureParams.w);
        float e = target;
        if (exposureAdapt.w > 0.5) {
            float prev = texture(secondTex, vec2(0.5)).r;
            float speed = target < prev ? exposureAdapt.y : exposureAdapt.z;
            e = prev + (target - prev) * (1.0 - exp(-exposureAdapt.x * speed));
        }
        outColor = vec4(e, 0.0, 0.0, 1.0);
    } else if (mode == 8) {
        float d = min(texture(depthTex, vUv).r, 0.9999999);
        vec3 A = worldAt(vUv, 0.0);
        vec3 ray = worldAt(vUv, d) - A;
        float total = length(ray);
        vec3 dir = ray / max(total, 1e-5);
        float len = min(total, fogParams.w);
        float n = fogParams2.z;
        float dt = len / n;
        float j = fract(fogIgn(gl_FragCoord.xy) + fogParams2.w * 0.618034);
        float g = fogParams2.x, cosT = dot(dir, fogLight.xyz);
        float phase = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * cosT, 1e-4), 1.5);
        vec3 sun = fogLightColor.rgb * phase * fogParams2.y;
        vec3 acc = vec3(0.0);
        float T = 1.0;
        for (int i = 0; i < 64; i++) {
            if (float(i) >= n) break;
            vec3 P = A + dir * ((float(i) + j) * dt);
            float sigma = fogParams.x * exp(-max(P.y - fogParams.y, 0.0) * fogParams.z);
            if (sigma < 1e-7) continue;
            vec3 L = (sun * fogShadow(P) + fogAmbient.rgb) * fogAlbedo.rgb;
            float e = exp(-sigma * dt);
            acc += T * L * (1.0 - e);
            T *= e;
            if (T < 0.003) break;
        }
        outColor = vec4(acc, T);
    } else if (mode == 9) {
        vec4 cur = texture(srcTex, vUv);
        if (fogLightColor.w < 0.5) {
            outColor = cur;
        } else {
            vec4 lo = cur, hi = cur;
            for (int y = -1; y <= 1; y++)
                for (int x = -1; x <= 1; x++) {
                    vec4 s = texture(srcTex, vUv + vec2(float(x), float(y)) * fogTexel.xy);
                    lo = min(lo, s);
                    hi = max(hi, s);
                }
            vec3 P = worldAt(vUv, min(texture(depthTex, vUv).r, 0.9999999));
            vec4 pc = prevViewProj * vec4(P, 1.0);
            vec2 puv = vec2(pc.x / pc.w * 0.5 + 0.5, 0.5 - 0.5 * pc.y / pc.w);
            if (pc.w <= 0.0 || puv.x < 0.0 || puv.y < 0.0 || puv.x > 1.0 || puv.y > 1.0) outColor = cur;
            else outColor = mix(cur, clamp(texture(secondTex, puv), lo, hi), 0.9);
        }
    } else if (mode >= 21) {
        outColor = probePass(mode);
    } else if (mode >= 11) {
        outColor = depthPass(mode);
    } else if (mode == 10) {
        // the full-resolution depth picks among the 4 fog texels around this pixel (bilinear x depth similarity)
        float e0 = eyeDepth(texture(depthTex, vUv).r);
        vec2 p = vUv * fogTexel.zw - 0.5;
        vec2 b = floor(p), f = p - b;
        vec4 sum = vec4(0.0), nearest = vec4(0.0, 0.0, 0.0, 1.0);
        float wsum = 0.0, best = 3.4e38;
        for (int y = 0; y <= 1; y++)
            for (int x = 0; x <= 1; x++) {
                vec2 tuv = (b + vec2(float(x), float(y)) + 0.5) * fogTexel.xy;
                float bw = (x == 0 ? 1.0 - f.x : f.x) * (y == 0 ? 1.0 - f.y : f.y);
                float dd = abs(eyeDepth(texture(depthTex, tuv).r) - e0);
                vec4 v = texture(srcTex, tuv);
                if (dd < best) { best = dd; nearest = v; }
                float w = (bw + 1e-3) * exp(-dd / max(e0, 1e-3) * 30.0);
                sum += v * w;
                wsum += w;
            }
        // a thin near object between far texels: every weight underflows — the closest depth's texel, not black
        outColor = wsum > 1e-20 ? sum / wsum : nearest;
    } else {
        vec2 uv = lensUv(vUv);
        vec3 c;
        if (chroma.x > 0.0) {
            vec2 dir = (uv - 0.5) * chroma.x * 0.05;
            c = vec3(texture(srcTex, uv - dir).r, texture(srcTex, uv).g, texture(srcTex, uv + dir).b);
        } else {
            c = texture(srcTex, uv).rgb;
        }
        c *= exposureScale();
        if (bloomTint.w > 0.5) c += texture(secondTex, uv).rgb * bloomTint.rgb;
        outColor = vec4(grade[0] > 0.5 ? gradedOutput(c) : outputTransform(c), 1.0);
    }
}
