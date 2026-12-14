#version 460
// NXKit 3D colored triangles (gfx3d.h drawColored): position, uv and an sRGB straight-alpha vertex color, drawn
// with mesh_fsh (unlit: the normal is a placeholder).

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec2 inUv;
layout (location = 2) in vec4 inColor;

layout (location = 0) out vec3 vWorld;
layout (location = 1) out vec3 vNormal;
layout (location = 2) out vec2 vUv;
layout (location = 3) out vec4 vColor;

layout (std140, binding = 0) uniform Frame {
    mat4 viewProj;
};
layout (std140, binding = 1) uniform Draw {
    mat4 model;
    vec4 normal0, normal1, normal2;
    vec4 color;
    vec4 emission;
    vec4 surface;
    vec4 uvTransform;
};

vec3 toLinear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

void main() {
    vec4 w = model * vec4(inPos, 1.0);
    vWorld = w.xyz;
    vNormal = vec3(0.0, 0.0, 1.0);
    vUv = inUv * uvTransform.xy + uvTransform.zw;
    vColor = vec4(toLinear(inColor.rgb), inColor.a);
    gl_Position = viewProj * w;
}
