#version 460
// NXKit shadow pass: positions into a light's clip space (gfx3d.h beginShadowPass); uvs for the cutout casters'
// shadowa_fsh (setShadowCutout), unread by shadow_fsh.

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec2 inUv;

layout (location = 0) out vec2 vUv;

layout (std140, binding = 0) uniform Shadow {
    mat4 viewProj;
    mat4 model;
    vec4 uvTransform;
};

void main() {
    vUv = inUv * uvTransform.xy + uvTransform.zw;
    gl_Position = viewProj * (model * vec4(inPos, 1.0));
}
