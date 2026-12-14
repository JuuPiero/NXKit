// NXKit example: textured, tinted, rotating quads with every blend mode, a stencil mask and a render
// texture. Automated run: saves sdmc:/nxk_sprites_<frame>.bmp at frames 30 and 90 and exits at 600.
#include <nxk/gfx.h>
#include <nxk/input.h>
#include <nxk/platform.h>
#include <switch.h>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace nxk;

static uint32_t rgba(float r, float g, float b, float a) {
    auto c = [](float v) { return (uint32_t)(v < 0 ? 0 : v > 1 ? 255 : v * 255.0f + 0.5f); };
    return c(r * a) | (c(g * a) << 8) | (c(b * a) << 16) | (c(a) << 24);
}

static void quad(float cx, float cy, float w, float h, float angle, uint32_t color, gfx::TextureId tex, gfx::Blend blend) {
    float c = cosf(angle), s = sinf(angle);
    float hx[4] = {-w / 2, w / 2, w / 2, -w / 2}, hy[4] = {-h / 2, -h / 2, h / 2, h / 2};
    float us[4] = {0, 1, 1, 0}, vs[4] = {0, 0, 1, 1};
    gfx::Vertex v[4];
    for (int i = 0; i < 4; i++) v[i] = {cx + hx[i] * c - hy[i] * s, cy + hx[i] * s + hy[i] * c, us[i], vs[i], color};
    static const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    gfx::draw(v, 4, idx, 6, tex, blend);
}

int main(int, char**) {
    platform::init();
    platform::setLogFile("sdmc:/nxk_sprites.log");
    if (!gfx::init()) return 1;
    input::init();

    // checker texture (straight alpha, with a transparent border)
    const int N = 64;
    std::vector<uint32_t> px(N * N);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            bool border = x < 4 || y < 4 || x >= N - 4 || y >= N - 4;
            bool on = ((x / 8) + (y / 8)) & 1;
            px[y * N + x] = border ? 0x00000000u : on ? 0xFFFFC040u : 0xFF4060FFu;
        }
    gfx::TextureId checker = gfx::createTexture(N, N, px.data(), false, gfx::Filter::Nearest);
    gfx::TextureId rt = gfx::createRenderTexture(256, 256);

    const float W = (float)gfx::screenWidth(), H = (float)gfx::screenHeight();
    for (int frame = 1; appletMainLoop(); frame++) {
        input::update();
        if (input::pressed() & input::Plus) break;
        float t = frame / 60.0f;
        gfx::beginFrame();

        // render texture: a spinning checker on dark red
        const float rtView[4] = {0, 0, 256, 256};
        gfx::beginTarget(rt, 256, 256, rtView);
        gfx::clear(0.3f, 0.05f, 0.05f, 1, true);
        quad(128, 128, 160, 160, t * 2, rgba(1, 1, 1, 1), checker, gfx::Blend::Normal);

        const float view[4] = {0, 0, W, H};
        gfx::beginTarget(0, (int)W, (int)H, view);
        gfx::clear(0.08f, 0.1f, 0.16f, 1, true);
        const gfx::Blend modes[] = {gfx::Blend::Normal, gfx::Blend::Add, gfx::Blend::Multiply, gfx::Blend::Screen, gfx::Blend::None, gfx::Blend::Subtract};
        for (int i = 0; i < 6; i++) {
            float x = 140 + i * 200.0f;
            quad(x, 160, 150, 150, 0, rgba(0.5f, 0.5f, 0.5f, 1), 0, gfx::Blend::Normal);  // grey backdrop
            quad(x, 160, 130, 130, t + i * 0.3f, rgba(1, 1, 1, 0.8f), checker, modes[i]);
        }
        // stencil: a white circle-ish mask (octagon) limits the checkers drawn after it
        gfx::setStencil(gfx::StencilMode::WriteIncr, 0);
        {
            gfx::Vertex v[9];
            uint16_t idx[24];
            v[0] = {640, 470, 0, 0, 0xFFFFFFFFu};
            for (int i = 0; i < 8; i++) {
                float a = i * 3.14159265f / 4;
                v[i + 1] = {640 + cosf(a) * 170, 470 + sinf(a) * 170, 0, 0, 0xFFFFFFFFu};
                idx[i * 3] = 0;
                idx[i * 3 + 1] = (uint16_t)(i + 1);
                idx[i * 3 + 2] = (uint16_t)((i + 1) % 8 + 1);
            }
            gfx::draw(v, 9, idx, 24, 0, gfx::Blend::Normal);
        }
        gfx::setStencil(gfx::StencilMode::Test, 1);
        for (int i = 0; i < 5; i++) quad(440 + i * 100.0f, 470, 120, 120, -t + i, rgba(1, 1, 1, 1), checker, gfx::Blend::Normal);
        gfx::setStencil(gfx::StencilMode::Off, 0);
        // the render texture, scissored to its left half
        const int sc[4] = {980, 340, 128, 256};
        gfx::setScissor(sc);
        quad(1108, 468, 256, 256, 0, rgba(1, 1, 1, 1), rt, gfx::Blend::Normal);
        gfx::setScissor(nullptr);
        quad(1180, 650, 80, 80, 0, rgba(1, 1, 1, 1), rt, gfx::Blend::Normal);

        if (frame == 30 || frame == 90) {
            char path[64];
            snprintf(path, sizeof path, "sdmc:/nxk_sprites_%d.bmp", frame);
            gfx::requestScreenshot(path);
        }
        gfx::endFrame();
        if (frame % 30 == 0) {
            const gfx::Stats& s = gfx::lastFrameStats();
            platform::logf("frame %d draws=%u verts=%u wait=%.2fms", frame, s.drawCalls, s.vertices, s.gpuWaitMs);
        }
        if (frame >= 600) break;
    }
    platform::log("NXK DONE");
    gfx::shutdown();
    platform::shutdown();
    return 0;
}
