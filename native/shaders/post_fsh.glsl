#version 460
// NXKit post-processing (gfx3d.h postProcess): bloom chain passes and the final composite.
// mode 0 = prefilter (4 bilinear taps = a 4 x 4 box, clamp, soft-knee threshold), 1 = downsample (dual Kawase),
// 2 = upsample (9-tap tent of the lower level mixed with this level by scatter), 3 = composite (hdr + bloom,
// then the output transform like mesh_fsh), 4 = FXAA (an LDR image into the target); automatic exposure:
// 5 = log luminance (64 x 64, center weighted), 6 = 4 x 4 average, 7 = adaptation (1 x 1, secondTex = last frame's).

layout (location = 0) in vec2 vUv;
layout (location = 0) out vec4 outColor;

layout (binding = 0) uniform sampler2D srcTex;
layout (binding = 1) uniform sampler2D secondTex;
layout (binding = 2) uniform sampler2D curveTex;
layout (binding = 3) uniform sampler2D exposureTex;  // 1 x 1: adapted exposure in stops (red)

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
};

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

vec3 tap(vec2 uv) { return texture(srcTex, uv).rgb; }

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
    } else {
        vec4 h = texture(srcTex, vUv);
        vec3 c = h.rgb * exposureScale();
        if (bloomTint.w > 0.5) c += texture(secondTex, vUv).rgb * bloomTint.rgb;
        outColor = vec4(outputTransform(c), 1.0);
    }
}
