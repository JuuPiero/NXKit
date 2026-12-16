#version 460
// NXKit multisample resolve (gfx.h resolveTarget): the average of a pixel's color samples, the depth of its first sample.

layout (location = 0) in vec2 vUv;
layout (location = 0) out vec4 outColor;

layout (binding = 0) uniform sampler2DMS colorTex;
layout (binding = 1) uniform sampler2DMS depthTex;

layout (std140, binding = 0) uniform Resolve {
    vec4 size;  // target width, height, samples
};

void main() {
    ivec2 p = ivec2(vUv * size.xy);
    vec4 c = texelFetch(colorTex, p, 0) + texelFetch(colorTex, p, 1);
    if (size.z > 3.0) c += texelFetch(colorTex, p, 2) + texelFetch(colorTex, p, 3);
    if (size.z > 7.0) c += texelFetch(colorTex, p, 4) + texelFetch(colorTex, p, 5) + texelFetch(colorTex, p, 6) + texelFetch(colorTex, p, 7);
    outColor = c / size.z;
    gl_FragDepth = texelFetch(depthTex, p, 0).r;
}
