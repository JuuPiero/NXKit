#version 460
// NXKit color grading LUT (gfx::bakeGradingLut; URP's Uber grading steps): a strip of n slices (blue) of n x n texels, red
// along x, green along y from the top row, sRGB-encoded (or display values); indexed by the composite of post_fsh.glsl
// (LogC of the linear HDR color, or displayShaper of display values).
// Float arithmetic only: Eden's shader recompiler has no IMAD (integer multiply-add).

layout (location = 0) in vec2 vUv;
layout (location = 0) out vec4 outColor;

layout (binding = 0) uniform sampler2D curvesTex;   // 128 x 8: master, red, green, blue, hue/hue, hue/sat, sat/sat, lum/sat
layout (binding = 1) uniform sampler2D lookupTex;   // strip LUT (slices along x, green from the bottom row), display values
layout (std140, binding = 0) uniform Grade {
    vec4 size;            // LUT size n, 1 = display values, -, -
    vec4 params;          // exposure, contrast, saturation, hue shift (turns)
    vec4 balance;         // white balance LMS coefficients, 1 = on
    vec4 filterColor;
    vec4 mixerR, mixerG, mixerB;
    vec4 smhShadows, smhMidtones, smhHighlights;  // shadows.w = on
    vec4 smhLimits;
    vec4 lift, gamma, gain;
    vec4 splitShadows, splitHighlights;  // w = on / balance
    vec4 modes;           // tonemapping (1 Neutral, 2 ACES, 3 AgX), RGB curves, hue / saturation curves, -
    vec4 lookup;          // contribution, 1 = on, 1 / width, 1 / height
};

vec3 rgbToHsv(vec3 c) {
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 P = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 Q = mix(vec4(P.xyw, c.r), vec4(c.r, P.yzx), step(P.x, c.r));
    float D = Q.x - min(Q.w, Q.y);
    return vec3(abs(Q.z + (Q.w - Q.y) / (6.0 * D + 1e-10)), D / (Q.x + 1e-10), Q.x);
}
vec3 hsvToRgb(vec3 hsv) {
    vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 P = abs(fract(hsv.xxx + K.xyz) * 6.0 - K.www);
    return hsv.z * mix(K.xxx, clamp(P - K.xxx, 0.0, 1.0), hsv.y);
}
// Unity's Neutral tonemapper
vec3 neutralCurve(vec3 x, float a, float b, float c, float d, float e, float f) { return ((x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f)) - e / f; }
vec3 neutral(vec3 x) {
    float a = 0.2, b = 0.29, c = 0.24, d = 0.272, e = 0.02, f = 0.3;
    vec3 whiteScale = vec3(1.0) / neutralCurve(vec3(5.3), a, b, c, d, e, f);
    return clamp(neutralCurve(x * whiteScale, a, b, c, d, e, f) * whiteScale, 0.0, 1.0);
}
// ACES fitted (S. Hill): sRGB -> ACES AP1-ish RRT + ODT
vec3 aces(vec3 color) {
    mat3 inputM = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    mat3 outputM = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    color = inputM * color;
    vec3 a = color * (color + 0.0245786) - 0.000090537;
    vec3 b = color * (0.983729 * color + 0.4329510) + 0.238081;
    return clamp(outputM * (a / b), 0.0, 1.0);
}
// AgX (Blender's, through Filament / three.js): linear sRGB in and out
vec3 agxContrast(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
vec3 agx(vec3 color) {
    mat3 toRec2020 = mat3(vec3(0.6274, 0.0691, 0.0164), vec3(0.3293, 0.9195, 0.0880), vec3(0.0433, 0.0113, 0.8956));
    mat3 fromRec2020 = mat3(vec3(1.6605, -0.1246, -0.0182), vec3(-0.5876, 1.1329, -0.1006), vec3(-0.0728, -0.0083, 1.1187));
    mat3 inset = mat3(vec3(0.856627153315983, 0.137318972929847, 0.11189821299995), vec3(0.0951212405381588, 0.761241990602591, 0.0767994186031903), vec3(0.0482516061458583, 0.101439036467562, 0.811302368396859));
    mat3 outset = mat3(vec3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826), vec3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294), vec3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
    color = inset * (toRec2020 * color);
    color = clamp((log2(max(color, vec3(1e-10))) + 12.47393) / (4.026069 + 12.47393), 0.0, 1.0);
    color = outset * agxContrast(color);
    color = pow(max(vec3(0.0), color), vec3(2.2));
    return clamp(fromRec2020 * color, 0.0, 1.0);
}
// white balance (von Kries in LMS, like Unity's ColorBalanceToLMSCoeffs)
vec3 whiteBalance(vec3 c, vec3 coeffs) {
    mat3 toLMS = mat3(3.90405e-1, 7.08416e-2, 2.31082e-2, 5.49941e-1, 9.63172e-1, 1.28021e-1, 8.92632e-3, 1.35775e-3, 9.36245e-1);
    mat3 fromLMS = mat3(2.85847e+0, -2.10182e-1, -4.18120e-2, -1.62879e+0, 1.15820e+0, -1.18169e-1, -2.48910e-2, 3.24281e-4, 1.06867e+0);
    return fromLMS * ((toLMS * c) * coeffs);
}
float lum(vec3 c) { return dot(c, vec3(0.2126729, 0.7151522, 0.072175)); }
vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 toSrgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
// grading steps defined on display values
vec3 toDisplay(vec3 c) { return size.y > 0.5 ? c : pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }
vec3 fromDisplay(vec3 c) { return size.y > 0.5 ? c : pow(max(c, vec3(0.0)), vec3(2.2)); }
float curve(float row, float x) { return textureLod(curvesTex, vec2(clamp(x, 0.0, 1.0) * (127.0 / 128.0) + 0.5 / 128.0, (row + 0.5) / 8.0), 0.0).r; }
vec3 lookupAt(vec2 uv) {
    vec3 c = textureLod(lookupTex, vec2(uv.x, 1.0 - uv.y), 0.0).rgb;
    return size.y > 0.5 ? c : toLinear(c);
}
vec3 lut(vec3 c) {
    float n = 1.0 / lookup.w - 1.0;
    vec3 uvw = clamp(c, 0.0, 1.0);
    uvw.z *= n;
    float shift = floor(uvw.z);
    vec2 xy = uvw.xy * n * lookup.zw + lookup.zw * 0.5;
    xy.x += shift * lookup.w;
    return mix(lookupAt(xy), lookupAt(xy + vec2(lookup.w, 0.0)), uvw.z - shift);
}
float logCToLinear(float t) {
    return t > 5.301883 * 0.011361 + 0.092819 ? (exp2((t - 0.386036) / 0.244161 * 3.32192809) - 0.047996) / 5.555556 : (t - 0.092819) / 5.301883;
}
float displayShaperInverse(float t) { return t <= 24.0 / 31.0 ? t * 31.0 / 24.0 : 7.0 / max(1e-3, 31.0 - 31.0 * t); }

void main() {
    float n = size.x;
    vec2 px = floor(vUv * vec2(n * n, n));
    float slice = floor((px.x + 0.5) / n);
    vec3 t = vec3(px.x - slice * n, px.y, slice) / (n - 1.0);
    vec3 color = size.y > 0.5 ? vec3(displayShaperInverse(t.r), displayShaperInverse(t.g), displayShaperInverse(t.b))
                              : vec3(logCToLinear(t.r), logCToLinear(t.g), logCToLinear(t.b));
    // white balance, exposure, color filter
    if (balance.w > 0.5) color = whiteBalance(color, balance.rgb);
    color *= params.x;
    color *= filterColor.rgb;
    // channel mixer
    color = vec3(dot(color, mixerR.rgb), dot(color, mixerG.rgb), dot(color, mixerB.rgb));
    // shadows / midtones / highlights (URP: weights by luminance smoothsteps)
    if (smhShadows.w > 0.5) {
        float lm = lum(color);
        float sf = 1.0 - smoothstep(smhLimits.x, smhLimits.y, lm);
        float hf = smoothstep(smhLimits.z, smhLimits.w, lm);
        float mf = 1.0 - sf - hf;
        color = color * smhShadows.rgb * sf + color * smhMidtones.rgb * mf + color * smhHighlights.rgb * hf;
    }
    // lift gamma gain
    color = color * gain.rgb + lift.rgb * (1.0 - clamp(color, 0.0, 1.0));
    color = sign(color) * pow(abs(color), gamma.rgb);
    // contrast around linear mid-gray (in log2, like Unity's LogC contrast), saturation, hue
    if (params.y != 1.0) color = exp2((log2(max(color, vec3(1e-6))) - log2(0.18)) * params.y + log2(0.18));
    float l = lum(color);
    color = max(vec3(l) + (color - vec3(l)) * params.z, vec3(0.0));
    if (params.w != 0.0) {
        vec3 hsv = rgbToHsv(max(color, vec3(0.0)));
        hsv.x = fract(hsv.x + params.w);
        color = hsvToRgb(hsv);
    }
    // split toning (soft light toward the shadows / highlights tints, by luminance + balance)
    if (splitShadows.a > 0.5) {
        float t = clamp(lum(clamp(color, 0.0, 1.0)) + splitHighlights.w, 0.0, 1.0);
        vec3 tint = mix(splitShadows.rgb, splitHighlights.rgb, t);
        color = mix(color, color * (2.0 * tint), 0.5);
    }
    // tonemapping
    if (modes.x > 2.5) color = agx(color);
    else if (modes.x > 1.5) color = aces(color);
    else if (modes.x > 0.5) color = neutral(color);
    // color curves (on display values)
    if (modes.y > 0.5 || modes.z > 0.5) {
        vec3 c = clamp(toDisplay(color), 0.0, 1.0);
        if (modes.z > 0.5) {
            vec3 hsv = rgbToHsv(c);
            hsv.x = fract(hsv.x + curve(4.0, hsv.x) - 0.5);
            float sat = hsv.y * curve(5.0, hsv.x) * 2.0 * curve(6.0, hsv.y) * 2.0 * curve(7.0, lum(c)) * 2.0;
            hsv.y = clamp(sat, 0.0, 1.0);
            c = hsvToRgb(hsv);
        }
        if (modes.y > 0.5) {
            c = vec3(curve(0.0, c.r), curve(0.0, c.g), curve(0.0, c.b));
            c = vec3(curve(1.0, c.r), curve(2.0, c.g), curve(3.0, c.b));
        }
        color = fromDisplay(c);
    }
    // color lookup (a LUT on display values; 3D LUT textures are sampled sRGB -> linear already)
    if (lookup.y > 0.5) {
        vec3 d = toDisplay(color);
        vec3 graded = lut(d);
        color = mix(color, graded, lookup.x);
    }
    color = clamp(color, 0.0, 1.0);
    outColor = vec4(size.y > 0.5 ? color : toSrgb(color), 1.0);
}
