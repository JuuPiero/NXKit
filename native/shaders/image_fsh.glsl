#version 460
// NXKit passes over a camera's linear HDR image that read its depth (gfx::imagePasses; com.pia.urp's shaders on y-down
// uvs and [0, 1] clip depth): decals, contact shadows, screen space reflections, temporal anti-aliasing. Passes that
// darken / cover the image write (added color, factor of the image) for the transmittance blend (dst x a + rgb).
// Float arithmetic only: Eden's shader recompiler has no IMAD (integer multiply-add).

layout (location = 0) in vec2 vUv;
layout (location = 0) out vec4 outColor;

layout (binding = 0) uniform sampler2D srcTex;
layout (binding = 1) uniform sampler2D secondTex;
layout (binding = 2) uniform sampler2D mapTex;       // decal: base map (its own wrap / filter)
layout (binding = 4) uniform sampler2D depthTex;     // the image's depth (clip z 0..1)
layout (std140, binding = 0) uniform Image {
    mat4 viewProj;       // world -> clip of the image (with its jitter)
    mat4 invViewProj;
    mat4 prevViewProj;   // last frame's
    vec4 size;           // 1 / size, size of the image
    vec4 zParams;        // projection [10], [14], 1 = orthographic, mode
    vec4 p0, p1, p2, p3, p4, p5, p6;
};

vec3 worldAt(vec2 uv, float z) {
    vec4 p = invViewProj * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    return p.xyz / p.w;
}
float eyeOf(float d) { return zParams.z > 0.5 ? (zParams.y - d) / zParams.x : zParams.y / (d + zParams.x); }
float rawDepth(vec2 uv) { return textureLod(depthTex, uv, 0.0).r; }
vec2 uvOfClip(vec4 c) { return vec2(c.x / c.w * 0.5 + 0.5, 0.5 - 0.5 * c.y / c.w); }
vec3 tap(vec2 uv) { return textureLod(srcTex, uv, 0.0).rgb; }
vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 neighbourAt(vec2 uv) { return worldAt(uv, rawDepth(uv)); }
// world normal from the depth (the closer neighbour on each axis: no seams at depth edges)
vec3 normalAt(vec2 uv, vec3 P) {
    vec2 t = size.xy;
    vec3 px = neighbourAt(uv + vec2(t.x, 0.0)) - P, nx = P - neighbourAt(uv - vec2(t.x, 0.0));
    vec3 py = neighbourAt(uv + vec2(0.0, t.y)) - P, ny = P - neighbourAt(uv - vec2(0.0, t.y));
    vec3 dx = dot(px, px) < dot(nx, nx) ? px : nx;
    vec3 dy = dot(py, py) < dot(ny, ny) ? py : ny;
    vec3 N = normalize(cross(dx, dy));
    return dot(N, worldAt(uv, 0.0) - P) < 0.0 ? -N : N;
}
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }

const vec4 KEEP = vec4(0.0, 0.0, 0.0, 1.0);  // transmittance blend: the image as it is

// p0..p2 = world -> box space rows, p3 = projection direction, w = 1 linear map; p4 = angle start, end, opacity;
// p5 = uv scale, offset (v up); p6 = linear color
vec4 decal(vec2 uv) {
    float d = rawDepth(uv);
    if (d >= 0.999999) return KEEP;
    vec4 P = vec4(worldAt(uv, d), 1.0);
    vec3 L = vec3(dot(p0, P), dot(p1, P), dot(p2, P));
    if (abs(L.x) > 0.5 || abs(L.y) > 0.5 || abs(L.z) > 0.5) return KEEP;
    float fade = 1.0;
    if (p4.y < 179.9) {
        float ang = degrees(acos(clamp(dot(normalAt(uv, P.xyz), -p3.xyz), -1.0, 1.0)));
        fade = 1.0 - smoothstep(p4.x, max(p4.y, p4.x + 1e-3), ang);
    }
    vec2 muv = (L.xy + 0.5) * p5.xy + p5.zw;
    vec4 t = textureLod(mapTex, vec2(muv.x, 1.0 - muv.y), 0.0);
    if (p3.w < 0.5) t.rgb = toLinear(t.rgb);
    t *= p6;
    float a = clamp(t.a * p4.z * fade, 0.0, 1.0);
    return vec4(t.rgb * a, 1.0 - a);
}

// p0 = length, opacity, thickness, samples; p1 = towards the light; p2 = max distance, fade distance
vec4 contactShadow(vec2 uv) {
    float d = rawDepth(uv);
    if (d >= 0.999999) return KEEP;
    float eye0 = eyeOf(d);
    float fade = 1.0 - clamp((eye0 - (p2.x - p2.y)) / max(p2.y, 1e-4), 0.0, 1.0);
    if (fade <= 0.0) return KEEP;
    vec3 P = worldAt(uv, d);
    vec3 L = normalize(p1.xyz);
    vec3 N = normalAt(uv, P);
    if (dot(N, L) <= 0.0) return KEEP;
    float n = p0.w;
    float jitter = hash12(vec2(uv.x, 1.0 - uv.y) * size.zw);
    vec3 O = P + N * 0.002 * eye0;
    float occ = 0.0;
    for (float i = 0.0; i < 64.0; i += 1.0) {
        if (i >= n) break;
        vec4 c = viewProj * vec4(O + L * (p0.x * (i + jitter) / n), 1.0);
        if (c.w <= 0.0) break;
        vec2 suv = uvOfClip(c);
        if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) break;
        float diff = eyeOf(c.z / c.w) - eyeOf(rawDepth(suv));
        if (diff > 0.001 * eye0 && diff < p0.z) { occ = 1.0; break; }
    }
    return vec4(0.0, 0.0, 0.0, 1.0 - occ * p0.y * fade);
}

// screen space reflections, trace: p0 = intensity, max distance, steps, thickness; p1 = min surface up, fresnel power,
// screen edge fade, frame. Writes (reflected color x confidence, confidence)
vec4 reflections(vec2 uv) {
    float d = rawDepth(uv);
    if (d >= 0.999999) return vec4(0.0);
    vec3 P = worldAt(uv, d);
    vec3 N = normalAt(uv, P);
    if (N.y < p1.x) return vec4(0.0);
    vec3 V = normalize(P - worldAt(uv, 0.0));
    vec3 R = reflect(V, N);
    float steps = p0.z;
    float jitter = ign(uv * size.zw + 5.588238 * p1.w);
    float eye0 = eyeOf(d);
    vec3 O = P + N * 0.002 * eye0;
    vec3 S = O, prev = O;
    float prevEye = eye0;
    bool hit = false;
    vec2 huv = uv;
    float hitDiff = 0.0, hitK = 0.0;
    for (float i = 0.0; i < 64.0; i += 1.0) {
        if (i >= steps) break;
        prev = S;
        // quadratic spacing: short steps near the surface, long ones far away
        float k = (i + jitter) / steps;
        S = O + R * (p0.y * k * k);
        vec4 c = viewProj * vec4(S, 1.0);
        if (c.w <= 0.0) break;
        vec2 suv = uvOfClip(c);
        if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) break;
        float se = eyeOf(c.z / c.w);
        float diff = se - eyeOf(rawDepth(suv));
        // behind the depth buffer during this step: the crossing refined must lie within the object thickness
        if (diff > 0.0 && diff < p0.w + abs(se - prevEye)) {
            vec3 a = prev, b = S;
            float bd = diff;
            for (float j = 0.0; j < 8.0; j += 1.0) {
                vec3 m = (a + b) * 0.5;
                vec4 mc = viewProj * vec4(m, 1.0);
                float md = eyeOf(mc.z / mc.w) - eyeOf(rawDepth(uvOfClip(mc)));
                if (md > 0.0) { b = m; bd = md; } else a = m;
            }
            if (bd < p0.w) {
                huv = uvOfClip(viewProj * vec4(b, 1.0));
                hitDiff = bd;
                hitK = k;
                hit = true;
            }
            break;
        }
        prevEye = se;
    }
    if (!hit) return vec4(0.0);
    // a surface facing away from the ray = the back of an object the screen doesn't show
    float facing = clamp(-dot(normalAt(huv, neighbourAt(huv)), R) * 4.0, 0.0, 1.0);
    vec2 edge = min(huv, 1.0 - huv);
    float conf = clamp(min(edge.x, edge.y) / max(p1.z, 1e-4), 0.0, 1.0);
    conf *= 1.0 - smoothstep(0.6, 1.0, hitK);
    conf *= 1.0 - smoothstep(0.3, 1.0, hitDiff / p0.w);
    conf *= facing;
    float fres = p1.y > 0.0 ? pow(1.0 - clamp(dot(-V, N), 0.0, 1.0), p1.y) : 1.0;
    conf *= mix(0.25, 1.0, fres);
    return vec4(tap(huv) * conf, conf);
}

// reflections, temporal: 5 x 5 depth-aware filter of the trace (srcTex) blended with the reprojected history
// (secondTex) clipped to the trace's color box; p0 = history weight, history valid
vec4 reflectionsTemporal(vec2 uv) {
    float d = rawDepth(uv);
    if (d >= 0.999999) return vec4(0.0);
    float e0 = eyeOf(d);
    vec4 sum = vec4(0.0), m1 = vec4(0.0), m2 = vec4(0.0);
    float wsum = 0.0;
    for (float y = -2.0; y <= 2.0; y += 1.0)
        for (float x = -2.0; x <= 2.0; x += 1.0) {
            vec2 o = vec2(x, y);
            vec2 tuv = uv + o * size.xy;
            float de = abs(eyeOf(rawDepth(tuv)) - e0) / max(e0, 1e-3);
            float w = exp(-dot(o, o) * 0.18) * exp(-de * 60.0);
            vec4 v = textureLod(srcTex, tuv, 0.0);
            sum += v * w;
            wsum += w;
            if (abs(x) < 1.5 && abs(y) < 1.5) { m1 += v; m2 += v * v; }
        }
    vec4 cur = sum / max(wsum, 1e-5);
    if (p0.y < 0.5) return cur;
    vec4 pc = prevViewProj * vec4(worldAt(uv, d), 1.0);
    if (pc.w <= 0.0) return cur;
    vec2 puv = uvOfClip(pc);
    if (puv.x < 0.0 || puv.y < 0.0 || puv.x > 1.0 || puv.y > 1.0) return cur;
    vec4 mu = m1 / 9.0;
    vec4 sigma = sqrt(max(m2 / 9.0 - mu * mu, vec4(0.0)));
    vec4 lo = min(mu - sigma * 1.25, cur), hi = max(mu + sigma * 1.25, cur);
    return mix(cur, clamp(textureLod(secondTex, puv, 0.0), lo, hi), p0.x);
}

vec3 toYCoCg(vec3 c) { return vec3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b); }
vec3 fromYCoCg(vec3 c) { return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
// temporal anti-aliasing: this frame at the un-jittered pixel centre, blended with the history (secondTex) reprojected at
// the closest depth of the neighbourhood and clipped to its color box; p0 = history weight, variance clamp, -, history
// valid; p1 = this frame's jitter, last frame's (uv, y down)
vec4 temporalAA(vec2 uv) {
    vec2 t = size.xy;
    vec3 cur = vec3(0.0), m1 = vec3(0.0), m2 = vec3(0.0);
    float cw = 0.0, dmin = 1.0;
    vec2 jpx = p1.xy / t, duv = uv;
    for (float y = -1.0; y <= 1.0; y += 1.0)
        for (float x = -1.0; x <= 1.0; x += 1.0) {
            vec2 o = vec2(x, y) * t;
            vec3 c = toYCoCg(max(tap(uv + o), vec3(0.0)));
            vec2 dp = vec2(x, y) - jpx;
            float wk = exp(-2.29 * dot(dp, dp));
            cur += c * wk;
            cw += wk;
            m1 += c;
            m2 += c * c;
            float d = rawDepth(uv + o);
            if (d < dmin) { dmin = d; duv = uv + o; }
        }
    cur /= cw;
    if (p0.w < 0.5) return vec4(fromYCoCg(cur), 1.0);
    vec4 pc = prevViewProj * vec4(worldAt(duv, dmin), 1.0);
    vec2 puv = uvOfClip(pc) - p1.zw + (uv - duv);
    // off screen last frame (more than a texel: jitter and the closest-depth offset reach just past the border)
    if (pc.w <= 0.0 || puv.x < -t.x || puv.y < -t.y || puv.x > 1.0 + t.x || puv.y > 1.0 + t.y) return vec4(fromYCoCg(cur), 1.0);
    puv = clamp(puv, t * 0.5, 1.0 - t * 0.5);
    vec3 mu = m1 / 9.0;
    vec3 sigma = sqrt(max(m2 / 9.0 - mu * mu, vec3(0.0)));
    vec3 hist = clamp(toYCoCg(max(textureLod(secondTex, puv, 0.0).rgb, vec3(0.0))), mu - sigma * p0.y, mu + sigma * p0.y);
    // luminance-weighted blend (bright HDR pixels don't flicker)
    float wc = (1.0 - p0.x) / (1.0 + cur.x), wh = p0.x / (1.0 + hist.x);
    return vec4(max(fromYCoCg((cur * wc + hist * wh) / (wc + wh)), vec3(0.0)), 1.0);
}

// robust contrast-adaptive sharpening (AMD FSR 1 RCAS): p0.x = sharpness (2^-stops; 0 = a copy)
vec4 sharpen(vec2 uv) {
    vec3 e = tap(uv);
    if (p0.x <= 0.0) return vec4(e, 1.0);
    vec2 t = size.xy;
    vec3 b = tap(uv - vec2(0.0, t.y)), d = tap(uv - vec2(t.x, 0.0)), f = tap(uv + vec2(t.x, 0.0)), h = tap(uv + vec2(0.0, t.y));
    vec3 eC = clamp(e, 0.0, 1.0), bC = clamp(b, 0.0, 1.0), dC = clamp(d, 0.0, 1.0), fC = clamp(f, 0.0, 1.0), hC = clamp(h, 0.0, 1.0);
    vec3 mn4 = min(min(bC, dC), min(fC, hC)), mx4 = max(max(bC, dC), max(fC, hC));
    vec3 hitMin = min(mn4, eC) / (4.0 * mx4 + 1e-5);
    vec3 hitMax = (1.0 - max(mx4, eC)) / (4.0 * mn4 - 4.0 - 1e-5);
    vec3 lobes = max(-hitMin, hitMax);
    float lobe = max(-0.1875, min(max(lobes.r, max(lobes.g, lobes.b)), 0.0)) * p0.x;
    return vec4((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 1.0);
}

// enlarging a low-resolution image (gfx::upscale): nearest neighbour
vec4 upscalePoint(vec2 uv) { return vec4(tap((floor(uv * size.zw) + 0.5) * size.xy), 1.0); }
// Lanczos-2 over the 4 x 4 source texels around the output pixel, clamped to the 2 x 2 nearest (no ringing)
float lanczos2(float x) {
    x = abs(x);
    if (x < 1e-4) return 1.0;
    if (x >= 2.0) return 0.0;
    float px = 3.14159265 * x;
    return 2.0 * sin(px) * sin(px * 0.5) / (px * px);
}
vec4 upscaleLanczos(vec2 uv) {
    vec2 p = uv * size.zw - 0.5;
    vec2 b = floor(p), f = p - b;
    vec3 sum = vec3(0.0), mn = vec3(1e9), mx = vec3(-1e9);
    float wsum = 0.0;
    for (float y = -1.0; y < 2.5; y += 1.0) {
        float wy = lanczos2(y - f.y);
        for (float x = -1.0; x < 2.5; x += 1.0) {
            float w = lanczos2(x - f.x) * wy;
            vec3 c = tap((b + vec2(x, y) + 0.5) * size.xy);
            sum += c * w;
            wsum += w;
            if (x > -0.5 && x < 1.5 && y > -0.5 && y < 1.5) mn = min(mn, c), mx = max(mx, c);
        }
    }
    return vec4(clamp(sum / wsum, mn, mx), 1.0);
}
// p1.x = 1: the target holds sRGB bytes
vec4 shown(vec4 c) {
    if (p1.x < 0.5) return c;
    vec3 v = clamp(c.rgb, 0.0, 1.0);
    return vec4(mix(v * 12.92, 1.055 * pow(v, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, v)), c.a);
}

void main() {
    float mode = zParams.w;
    if (mode < 0.5) outColor = decal(vUv);
    else if (mode < 1.5) outColor = contactShadow(vUv);
    else if (mode < 2.5) outColor = reflections(vUv);
    else if (mode < 3.5) outColor = reflectionsTemporal(vUv);
    else if (mode < 4.5) {
        // the accumulated (premultiplied) reflection by intensity x confidence (p0.x)
        vec4 r = textureLod(srcTex, vUv, 0.0);
        float a = rawDepth(vUv) >= 0.999999 ? 0.0 : clamp(p0.x * r.a, 0.0, 1.0);
        outColor = vec4(r.rgb / max(r.a, 1e-5) * a, 1.0 - a);
    } else if (mode < 5.5) outColor = temporalAA(vUv);
    else if (mode < 6.5) outColor = shown(sharpen(vUv));
    else if (mode < 7.5) outColor = shown(vec4(tap(vUv), 1.0));
    else if (mode < 8.5) outColor = shown(upscalePoint(vUv));
    else outColor = shown(upscaleLanczos(vUv));
}
