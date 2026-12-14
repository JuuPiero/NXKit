#version 460
// NXKit 3D sky: one triangle over the viewport, clip xy passed on.

layout (location = 0) out vec2 vClip;

void main() {
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    vClip = p;
    gl_Position = vec4(p, 1.0, 1.0);
}
