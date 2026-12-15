#version 460
// NXKit 2D draws of VertexFramed (gfx.h drawFramed) with an app fragment shader: spritec_vsh's outputs plus the
// frame of the quad's sprite in the texture (x, y of its top-left corner, width, height: normalized, v down).

layout (location = 0) in vec2 inPos;
layout (location = 1) in vec2 inUv;
layout (location = 2) in vec4 inColor;
layout (location = 3) in vec4 inFrame;

layout (location = 0) out vec2 vUv;
layout (location = 1) out vec4 vColor;
layout (location = 2) out vec2 vTargetPos;
layout (location = 3) out vec2 vTargetUV;
layout (location = 4) out vec4 vFrame;

layout (std140, binding = 0) uniform Transform {
    vec4 scaleOffset;  // xy scale, zw offset
    vec4 target;       // target size in pixels
};

void main() {
    vec2 clip = inPos * scaleOffset.xy + scaleOffset.zw;
    gl_Position = vec4(clip, 0.0, 1.0);
    vUv = inUv;
    vColor = inColor;
    vFrame = inFrame;
    vTargetUV = vec2(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    vTargetPos = vTargetUV * target.xy;
}
