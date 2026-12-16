#version 460
// NXKit shadow pass of instanced casters (gfx3d.h drawShadowCasterInstanced): shadow_vsh with the local -> world
// matrix per instance (instance-rate attributes of uploadInstances).

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec2 inUv;
layout (location = 2) in vec4 inModel0;
layout (location = 3) in vec4 inModel1;
layout (location = 4) in vec4 inModel2;
layout (location = 5) in vec4 inModel3;

layout (location = 0) out vec2 vUv;

layout (std140, binding = 0) uniform Shadow {
    mat4 viewProj;
    mat4 model;  // drawShadowCaster's (unused here)
    vec4 uvTransform;
};

void main() {
    vUv = inUv * uvTransform.xy + uvTransform.zw;
    gl_Position = viewProj * (mat4(inModel0, inModel1, inModel2, inModel3) * vec4(inPos, 1.0));
}
