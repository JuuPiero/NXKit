#version 460
// NXKit shadow pass of cutout casters (setShadowCutout): the texels below the alpha cutoff cast nothing.

layout (location = 0) in vec2 vUv;

layout (binding = 0) uniform sampler2D baseMap;

layout (std140, binding = 0) uniform Shadow {
    mat4 viewProj;
    mat4 model;
    vec4 uvTransform;
    vec4 cut;  // x = cutoff, y = the color's alpha
};

void main() {
    if (texture(baseMap, vUv).a * cut.y < cut.x) discard;
}
