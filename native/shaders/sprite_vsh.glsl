#version 460
// NXKit 2D batches: positions in target pixels mapped to clip space by scaleOffset.

layout (location = 0) in vec2 inPos;
layout (location = 1) in vec2 inUv;
layout (location = 2) in vec4 inColor;

layout (location = 0) out vec2 vUv;
layout (location = 1) out vec4 vColor;

layout (std140, binding = 0) uniform Transform {
    vec4 scaleOffset;  // xy scale, zw offset
};

void main() {
    gl_Position = vec4(inPos * scaleOffset.xy + scaleOffset.zw, 0.0, 1.0);
    vUv = inUv;
    vColor = inColor;
}
