#version 460
// NXKit shadow pass: positions only, into a light's clip space (gfx3d.h beginShadowPass).

layout (location = 0) in vec3 inPos;

layout (std140, binding = 0) uniform Shadow {
    mat4 viewProj;
    mat4 model;
};

void main() {
    gl_Position = viewProj * (model * vec4(inPos, 1.0));
}
