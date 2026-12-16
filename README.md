# NXKit

Bộ công cụ cho **build target Nintendo Switch** (homebrew `.nro`, libnx + deko3d) của các engine viết bằng
TypeScript. NXKit không phụ thuộc engine: lớp nền tảng (thời gian, log, file romfs / sdmc), lớp vẽ 2D trên
deko3d, input (tay cầm + màn hình cảm ứng, input kịch bản cho test) và công cụ build (devkitA64 → `.nro`).
Không có tên của engine nào bên trong.

## Cài đặt

devkitPro với nhóm `switch-dev` (libnx, devkitA64, `uam`, `elf2nro`, `nacptool`) và gói `deko3d`. Đường dẫn lấy từ
`DEVKITPRO`, nếu không có thì thử `C:/devkitPro`, `E:/App/devkitPro`...

## Cấu trúc

```
native/include/nxk/   header C++
  platform.h   thời gian, log (svcOutputDebugString + file), đọc / ghi file
  gfx.h        2D trên deko3d: texture RGBA8, render texture, tam giác theo lô (blend mode, scissor,
               stencil mask), fragment shader của app (createSpriteShader từ byte của uam, setSpriteShader: một
               block uniform std140 + tối đa 7 texture, đầu vào uv / màu / vị trí trên target; drawFramed: tam giác có thêm
               khung uv theo đỉnh — VertexFramed, spritef_vsh — cho nhiều ô texture trong một lần vẽ), đọc framebuffer ra
               BMP (ảnh chụp cho test)
  gfx3d.h      3D trong frame của gfx.h: mesh tĩnh trên GPU (vị trí, pháp tuyến, uv) và mesh động (createDynamicMesh /
               updateMesh: một bản đỉnh cho mỗi frame đang bay, cho skinning trên CPU), tam giác có màu theo đỉnh vẽ thẳng từ
               stream của frame (drawColored: sprite / chữ / mesh của package trong cảnh 3D), depth test, stencil theo bit
               (Draw3D::stencil: ghi mask / vẽ trong / ngoài mask), shading
               metallic / roughness (Lambert + GGX), đèn directional / point / spot, ambient bán cầu, phản chiếu
               panorama môi trường, trời (panorama hoặc gradient), fog tuyến tính, output transform (curve LUT,
               color filter, saturation, vignette); begin3D / drawMesh / end3D rồi vẽ 2D tiếp; shadow map (depth
               float, pass riêng beginShadowPass / drawShadowCaster, bóng mềm cho một đèn directional
               với 1 - 4 cascade nằm cạnh nhau trong map (`ShadowCascade3D`); đèn point / spot: một atlas
               `localShadowMap` gồm các ô `ShadowTile3D`, vẽ bằng ShadowPass3D có viewport, point = 6 mặt cube); HDR + bloom
               (render texture RGBA16F, postProcess: threshold mềm, downsample / upsample nửa độ phân giải, ghép
               rồi output transform, FXAA tuỳ chọn), `bakeGradingLut` (vẽ LUT màu 32³ của URP trên GPU); `imagePasses` trên ảnh HDR vừa vẽ, đọc độ sâu của nó: decal, SSAO,
               contact shadow, phản chiếu screen space (cộng dồn), fog thể tích, TAA + làm nét; chương trình mesh của app (createMeshShader: vertex + fragment
               của uam, ghép từ phần trên `void main` của mesh_vsh.glsl / mesh_fsh.glsl — có `shade` = ánh sáng của
               kit và `finish` = fog + output transform; block riêng binding 2, tối đa 8 texture từ binding 4,
               Draw3D::shader / shaderData / shaderTextures; thêm vertex shader instancing nếu cần); instancing (uploadInstances: ma trận + màu mỗi instance
               vào ring của frame, một id dùng chung cho drawMeshInstanced và drawShadowCasterInstanced; createInstances /
               destroyInstances = bản tĩnh sống nhiều frame, cùng kiểu id); light probe (Draw3D::lightProbe = 27 hệ số SH
               bậc 2, thay ánh sáng môi trường khuếch tán); readTextureFloat (đọc ngược render target HDR); cỏ terrain
               (createGrass: buffer instance tĩnh — gốc, kích thước, góc, pha, pháp tuyến mặt đất, màu sRGB —, drawGrass
               với grass_vsh.glsl: gió, thu nhỏ dần trước khoảng cách detail, hai quad chéo hoặc billboard; mesh_fsh
               không lật pháp tuyến mặt sau và giảm specular cho cỏ; destroyGrass giải phóng sau khi frame dùng nó xong);
               lightmap (createMesh nhận uv1 tuỳ chọn, Draw3D::lightMap + lightMapTransform: texture RGBM, E/π =
               rgb² × a × 16, thay ánh sáng môi trường khuếch tán; mesh không có uv1 bỏ qua); màu đỉnh
               (createMesh / updateMesh nhận colors, Draw3D::vertexColors cho chương trình có sẵn; chương trình của app
               luôn nhận `inColor` / `inUv1`), Draw3D::textureRepeat;
               reflection probe (createProbeMap: atlas RGBA16F = panorama + 4 mức mờ theo độ nhám + mức irradiance;
               app vẽ 6 mặt bằng probeFaceView rồi probeStoreFace, cuối cùng probeFilter; View3D::probes, Draw3D::probe /
               probe2 / probeWeight: box projection, trộn hai probe hoặc probe với sky);
               probeStoreCube / probeStorePanorama: nạp cubemap hoặc panorama có sẵn vào probe map, dùng được cho
               View3D::environmentMap (ánh sáng của trời); texture cube (createCubeTexture), half float, mipmap, 4x aniso;
               vẽ từng phần mesh (IndexRange: drawMeshRanges / drawShadowCasterRanges vẽ nhiều đoạn index với một lần
               đặt vật liệu — static batching);
               cây ở xa (drawTrees / drawShadowTrees: billboard từ atlas nhiều hướng), bóng cắt theo alpha (setShadowCutout);
               lịch sử SSR / TAA / fog / exposure riêng cho từng camera (useHistory), phóng ảnh nhỏ lên màn hình (upscale:
               bilinear, point, kiểu FSR), MSAA 2x - 8x (beginMultisample / resolveMultisample, gfx.h); ma trận lật gương (định thức âm) tự đảo mặt trước
  input.h      nút / cần analog / cảm ứng, input kịch bản (addReplay), rung HD (vibrate: dải trầm / dải cao, giữ đến khi
               đổi; tay cầm nối sau cũng nhận), cảm biến chuyển động (enableMotion / motion: gia tốc theo g, tốc độ quay
               theo rad/s)
  keyboard.h   bàn phím hệ thống (swkbd, chặn app đến khi đóng): chữ ban đầu, gợi ý, giới hạn, số, mật khẩu, nhiều dòng
  audio.h      xuất âm thanh: audout 48 kHz stereo s16, luồng riêng gọi hàm trộn của app cho từng buffer
  net.h        mạng (socket BSD của libnx): TCP / UDP không chặn, WebSocket (client + server), HTTP/1.1 client
               (http / https, ws / wss: TLS qua dịch vụ ssl của máy, luôn kiểm tra chứng chỉ của server),
               cập nhật mỗi frame bằng update()
  inflate.h    giải nén DEFLATE / zlib (không cần zlib của portlibs) và readPackedFile: đọc file "NXZ0" do
               tools/pack.ts nén lúc build (file không nén vẫn đọc được như thường)
native/src/           phần cài đặt (biên dịch vào mọi app)
native/shaders/       GLSL của kit, biên dịch bằng uam lúc build rồi nhúng vào app
tools/native.ts       build: biên dịch song song (cache object theo -MMD), shader uam (uamCompile cho shader của app;
                      patchWposTransform điền hằng lật trục y mà uam để 0 trong .dksh → dFdy / interpolateAtOffset
                      theo quy ước GL, y hướng lên),
                      link libnx + deko3d,
                      nacptool + elf2nro (icon, romfs)
tools/pack.ts         packFile: nén một file của romfs (DEFLATE, chỉ giữ khi nhỏ hơn ít nhất 3 %)
examples/             app mẫu (examples/build.ts <tên>)
```

## Chạy ví dụ

```sh
node --experimental-strip-types examples/build.ts sprites <thư mục ra>
```

`sprites` vẽ quad có texture với mọi blend mode, stencil mask, render texture và scissor, chụp
`sdmc:/nxk_sprites_30.bmp` / `_90.bmp` rồi tự thoát ở frame 120 (chạy tự động trong emulator).

## Quy ước

- Tọa độ vẽ: pixel của target, gốc trên-trái, y hướng xuống. Hàng của texture lưu từ trên xuống.
- Màu đỉnh: byte R, G, B, A đã nhân alpha. Texture `premultiplied = false` được nhân alpha trong shader.
- Màn hình: framebuffer 1280 x 720 (handheld).
