#version 460
// NXKit 3D sky: the environment panorama along each view ray (or a three-color gradient), then the output transform.

layout (location = 0) in vec2 vClip;
layout (location = 0) out vec4 outColor;

layout (binding = 1) uniform sampler2D envTex;
layout (binding = 2) uniform sampler2D curveTex;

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
};

const float PI = 3.14159265;

vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 toSrgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
vec2 panoUv(vec3 d) { return vec2(atan(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI); }

vec3 outputTransform(vec3 c) {
    c = max(c, vec3(0.0));
    if (outParams.y > 1.5) return min(c, vec3(60000.0));  // HDR target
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

void main() {
    vec4 p = invViewProj * vec4(vClip, 1.0, 1.0);
    vec3 d = cameraPos.w > 0.5 ? cameraDir.xyz : normalize(p.xyz / p.w - cameraPos.xyz);
    vec3 c;
    if (ambientGround.w > 0.5) {
        c = texture(envTex, panoUv(d)).rgb;
        if (ambientGround.w < 1.5) c = toLinear(c);  // (2 = a linear HDR panorama)
    } else if (d.y >= 0.0) {
        c = mix(skyHorizon.rgb, skyTop.rgb, pow(d.y, 0.6));
    } else {
        c = mix(skyHorizon.rgb, skyGround.rgb, clamp(-d.y * 8.0, 0.0, 1.0));
    }
    outColor = vec4(outputTransform(c), 1.0);
}
