# NXKit — notes for Claude

Nintendo Switch homebrew kit (libnx + deko3d) shared by TypeScript engines' Switch build targets
(first user: PiaEngine `com.pia.switch`). README.md (Vietnamese) describes the layout.
`native/src/net.cpp` also builds for the PS Vita (`__vita__` branches, PiaEngine `com.pia.vita`, which implements the other
`nxk/*.h` headers itself): keep both branches when changing it, and a new member of an `nxk/*.h` header needs its Vita twin there.

## Rules
- Engine-independent: no engine names (Pia, Undot...) in code or docs; engine choices are parameters.
- Independent of the 3DS libraries (DSKit, TwoDS, ThreeDS, Opengl3DS): never include or copy their code.
- Reply to the owner in Vietnamese; code comments English. Local commits only, never push.
- Toolchain: devkitPro at E:/App/devkitPro on the owner's machine (`defaultDevkitPro()` finds it).
  Build tools run with Node 22: `node --experimental-strip-types examples/build.ts sprites <outDir>`.
- Scratch / test output only under E:/App/TEMP (never drive C).

## deko3d notes
- Device flags: origin upper-left, depth 0..1. Clip space keeps GL's convention (NDC y = +1 is the TOP row:
  OriginUpperLeft only moves window coordinates — scissor, fragcoord), so 2D transforms negate y
  (beginTarget). Render-target rows and texture rows are both top-down.
- Descriptor updates go through the command buffer (`dkCmdBufPushData`) + a descriptor-cache barrier,
  so they are ordered with the draws; samplers are written once by the CPU before the first frame.
- Per-frame memory (commands, vertex / index streams) is one CPU-uncached block sliced per frame in
  flight and guarded by a fence; never write a slice whose fence has not signalled. The command slice
  (`Config::commandBytes`, 1 MB) can overflow (~7000 draws): gfx.cpp `addCommandMemory` is the command
  buffer's `cbAddMem` callback — extra blocks per ring slot, reused from frame to frame, logged once per new
  maximum. Without it deko3d stalled forever (the app hung with no frame).
- Images get their own memory blocks with the offset aligned to the layout's alignment.
- Shaders: GLSL 4.60 compiled by `uam` at build time and embedded as byte arrays (tools/native.ts).

## Testing
- Emulator: Eden (`eden-cli`, SDL frontend) built from F:/Workspace/Source/eden-nx2 out of tree in
  E:/App/TEMP/switch/eden-build. Portable data dir = `user/` next to the exe (create it before the first
  run, or Eden writes to %AppData%): sdmc is `user/sdmc`. Apps write screenshots / logs there.
- Keep that Eden build (owner). Its config must stay on Vulkan (`backend=1`): a run with `-n` saves backend=2 (Null)
  and then nothing is drawn (in-guest screenshots come out black). The fork needed local fixes to run at all
  (SDL3 app callbacks), plus local test aids: `EDEN_SHOTS=ms,ms EDEN_SHOT_DIR=dir` saves the emulated screen
  from Eden's renderer, `crash.txt` = symbolized stack of an emulator crash. The emulator keeps running after
  the guest exits: run it under `timeout`.
- Networking in Eden needs `airplane_mode=false` in `[Services]` of `user/config/sdl2-config.ini` (otherwise
  `socket()` fails with ENOTCONN); guest 127.0.0.1 then reaches the host PC.
- TLS (net.cpp `TcpSocket::pollTls`, libnx ssl): stock Eden answers 2123-0103 (NoSocket) to every TLS connection —
  its `ISslConnection::SetSocketDescriptor` moves `socket` into the backend, so SetIoMode / DoHandshake see none. Tested
  with an Eden linked against a copy of ssl.cpp passing `backend->SetSocket(socket)` (no change in the Eden source).
  Eden also never verifies certificates and swaps the two arguments of SetOption: check both on a console.
- audio.cpp: the mixing callback runs on the audio thread (prio 0x2B, any core): it must not call `platform::log`
  (not thread-safe) and must lock what the game thread changes.
- In-guest read-back (`requestScreenshot`: dkCmdBufCopyImageToBuffer) works in Eden.
- Eden's shader recompiler has no IMAD (reg): a shader multiplying two integer variables (`w * h`, often from
  loops) fails to build its pipeline (eden_log.txt "Instruction IMAD (reg) is not implemented") and draws nothing —
  every pass of that program (post_fsh: the whole composite) goes black. Use float arithmetic in kit shaders. Also
  `textureSize` of the mesh_fsh probe samplers (bindings 14 / 15) returned 0 there: sizes come through the UBO.
- Eden never finished compiling a vertex shader with an early `return` in main after gl_Position was written (shadowt_vsh):
  use if / else.
- `createMeshShader(..., instVsh)`: an app program may carry a vertex shader for `drawMeshInstanced` (attributes of meshi_vsh:
  3 - 6 matrix columns, 7 instance color, 8 vertex color, 9 uv1); its fragment stage must not read the Draw block's
  matrices (they belong to no instance). Without one `drawMeshInstanced` draws the built-in program: ask `meshShaderInstanced`.
- `setShadowCutout` stays on for the following casters of the pass: reset it (cutoff 0) before solid ones.
- `beginMultisample` draws into a shared multisampled image: the target's old content is lost, so clear first; everything
  that reads the target (or its depth) comes after `resolveMultisample`.
- Mirrored transforms (determinant < 0) set `frontFace = CW` (State3D::mirrored), never a swapped cull side: gl_FrontFacing
  (normal flip of two-sided materials) must stay right.
- tools/native.ts is bundled by engines: pass `kitRoot` to `buildNro` / `nxkitPaths` (import.meta.url is then the
  bundle's). Dependency files (.d) have Windows drive colons: the target ends at ": ".
- gfx3d (3D layer): front faces are counter-clockwise in object space with `DkFrontFace_CCW` even though the device
  uses OriginUpperLeft (deko3d accounts for it) — check a new mesh generator's winding by its normal, not by eye
  (examples/cubes once had clockwise faces and "fixed" it by flipping the rasterizer: three.js meshes vanished).
  begin3D binds its own shaders / UBOs (Frame at binding 0, Draw at 1) / vertex layout; end3D (also called by
  beginTarget / endFrame) restores the 2D state through `bind2D()` — new state either pass sets must be undone
  there. The UBO blocks are written out in every 3D shader file (uam has no #include): keep them identical to
  `FrameUbo` / `DrawUbo` in gfx.cpp. Kit shaders are found by name: every `<name>_vsh.glsl` / `_fsh.glsl` in
  native/shaders becomes `nxk_shader_<name>_vsh` / `_fsh`.
  Only mesh_fsh declares the Frame tail after `lights` (shadow matrix / params) and Draw's `extra`: the other
  shaders stop before them (a shorter block over the same buffer). Shadow pass / postProcess state is undone
  through `bind2D()` too (postProcess also rebinds the caller's target, remembered by beginTarget in `g_target`).
  `imagePasses` (image_fsh.glsl, mode in `zParams.w`) ping-pongs through copies of the HDR image
  and leaves the result in the caller's image; call it after the camera's draws and before `postProcess`. The images and
  histories of both (SSR, TAA, fog, exposure, motion blur) are kept per camera: call `useHistory(camera)` before a camera's
  passes, `resetHistories()` on a scene change; a new temporal pass keeps its state in `CameraImages`, never in a global. With TAA the caller jitters `View3D::projection` itself.
  `bakeGradingLut` (lut_fsh.glsl) draws URP's grading chain into an N² x N strip for `OutputTransform::lut`: bake only
  when the values change. deko3d picks 2-GOB blocks for images of 6 - 8 rows but sizes and samples them as 1 GOB (heap
  overflow + scrambled texels): `layoutFor` / `createCubeTexture` force `DkTileSize_OneGob` for images of <= 8 rows — do
  the same for any new image layout.
  Textures created during a frame write their descriptor into that frame's command list (`markDescriptor`).
  Directional shadow cascades (`Shadow3D::cascades`, smallest first) share one map: the shader takes the first one
  holding the point and clamps its filter taps to that cascade's rect; `FrameUbo` and `PostUbo` (fog) both carry them.
  `readTexture` (CPU copy of a texture / the screen, half floats as sRGB bytes) submits the frame so far and waits:
  one call costs a GPU stall. `copyTexture` uses the copy engine: don't give it an image rendered to and copied into
  in the same frame (Eden returned the old pixels): draw a quad instead.
  Shadow maps are ZF32 images sampled through the compare sampler (index 6, Lequal); shadow casters are drawn with
  depth clamp + slope bias. The bloom chain is created lazily per target size (RGBA16F, no depth).
