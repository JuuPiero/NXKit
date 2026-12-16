#version 460
// NXKit shadow pass of tree billboards: the crown's cutout, dithered in over the fade like the picture's.

layout (location = 0) in vec4 vUv;
layout (location = 1) in vec2 vTree;

layout (binding = 0) uniform sampler2D atlas;

layout (std140, binding = 0) uniform Shadow {
    mat4 viewProj;
    mat4 model;
    vec4 uvTransform;
    vec4 cut;
};

void main() {
    if (vTree.y < 1.0 && vTree.y <= fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))))) discard;
    if (mix(texture(atlas, vUv.xy).a, texture(atlas, vUv.zw).a, vTree.x) < cut.x) discard;
}
