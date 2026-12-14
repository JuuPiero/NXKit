#version 460
// NXKit post-processing: one triangle over the target; uv row 0 = the top (texture rows of render targets).

layout (location = 0) out vec2 vUv;

void main() {
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    vUv = vec2(p.x * 0.5 + 0.5, 0.5 - 0.5 * p.y);
    gl_Position = vec4(p, 0.0, 1.0);
}
