#version 460
// NXKit 2D batches: texture x vertex color (premultiplied output).

layout (location = 0) in vec2 vUv;
layout (location = 1) in vec4 vColor;

layout (location = 0) out vec4 outColor;

layout (binding = 0) uniform sampler2D tex;

layout (std140, binding = 0) uniform Params {
    vec4 mode;  // x: 1 = straight-alpha texture (premultiplied here), y: alpha cutoff (0 = off)
};

void main() {
    vec4 t = texture(tex, vUv);
    if (t.a * vColor.a < mode.y) discard;
    if (mode.x > 0.5) t.rgb *= t.a;
    outColor = t * vColor;
}
