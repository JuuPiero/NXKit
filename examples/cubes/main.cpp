// NXKit example: the 3D layer (gfx3d.h) — a lit floor, spinning cubes of several metallic / roughness values,
// a point and a spot light, a gradient sky, fog, then 2D on top. Automated run: saves sdmc:/nxk_cubes_<frame>.bmp
// at frames 30 and 90 and exits at 120.
#include <nxk/gfx.h>
#include <nxk/gfx3d.h>
#include <nxk/input.h>
#include <nxk/platform.h>
#include <switch.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace nxk;

static gfx::MeshId cubeMesh() {
    std::vector<gfx::Vertex3D> v;
    std::vector<uint32_t> idx;
    const float n[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (int f = 0; f < 6; f++) {
        const float* N = n[f];
        // tangent axes u, w with u x w = N (counter-clockwise seen from outside)
        float u[3] = {N[1] != 0 ? 1.0f : 0.0f, 0, 0}, w[3];
        if (N[1] == 0) u[0] = 0, u[1] = 1;
        w[0] = N[1] * u[2] - N[2] * u[1];
        w[1] = N[2] * u[0] - N[0] * u[2];
        w[2] = N[0] * u[1] - N[1] * u[0];
        uint32_t b = (uint32_t)v.size();
        const float s[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (int k = 0; k < 4; k++) {
            gfx::Vertex3D p;
            p.x = 0.5f * (N[0] + s[k][0] * w[0] + s[k][1] * u[0]);
            p.y = 0.5f * (N[1] + s[k][0] * w[1] + s[k][1] * u[1]);
            p.z = 0.5f * (N[2] + s[k][0] * w[2] + s[k][1] * u[2]);
            p.nx = N[0], p.ny = N[1], p.nz = N[2];
            p.u = (s[k][0] + 1) / 2, p.v = (s[k][1] + 1) / 2;
            v.push_back(p);
        }
        for (uint32_t i : {0u, 2u, 1u, 0u, 3u, 2u}) idx.push_back(b + i);  // (w, u) is clockwise around N
    }
    return gfx::createMesh(v.data(), (uint32_t)v.size(), idx.data(), (uint32_t)idx.size());
}

static void trs(float x, float y, float z, float angle, float sx, float sy, float sz, float out[16]) {
    float c = cosf(angle), s = sinf(angle);
    const float m[16] = {c * sx, 0, -s * sx, 0, 0, sy, 0, 0, s * sz, 0, c * sz, 0, x, y, z, 1};
    memcpy(out, m, sizeof m);
}

int main(int, char**) {
    platform::init();
    platform::setLogFile("sdmc:/nxk_cubes.log");
    if (!gfx::init()) return 1;
    input::init();
    gfx::MeshId cube = cubeMesh();
    platform::logf("cube mesh %u (%u bytes)", cube, (unsigned)gfx::meshBytes());
    const float W = (float)gfx::screenWidth(), H = (float)gfx::screenHeight();

    for (int frame = 1; appletMainLoop(); frame++) {
        input::update();
        if (input::pressed() & input::Plus) break;
        float t = frame / 60.0f;
        gfx::beginFrame();
        const float view2d[4] = {0, 0, W, H};
        gfx::beginTarget(0, (int)W, (int)H, view2d);
        gfx::clear(0, 0, 0, 1, true);

        gfx::View3D v;
        // camera at (0, 3, 8) looking at the origin: view = inverse of its rotation about X
        float a = atan2f(3, 8), ca = cosf(a), sa = sinf(a);
        const float view[16] = {1, 0, 0, 0, 0, ca, sa, 0, 0, -sa, ca, 0, 0, 0, 0, 1};
        memcpy(v.view, view, sizeof view);
        // translation: -R^T applied to the position (0, 3, 8) with R = rotX(-a)
        v.view[12] = 0;
        v.view[13] = -(ca * 3 - sa * 8);
        v.view[14] = -(sa * 3 + ca * 8);
        gfx::perspective(60 * 3.14159f / 180, W / H, 0.3f, 100, v.projection);
        v.cameraPosition[0] = 0, v.cameraPosition[1] = 3, v.cameraPosition[2] = 8;
        v.sky = 1;
        const float amb[3] = {0.35f, 0.45f, 0.7f}, gnd[3] = {0.25f, 0.2f, 0.15f};
        memcpy(v.ambientSky, amb, sizeof amb);
        memcpy(v.ambientGround, gnd, sizeof gnd);
        v.fog = true;
        v.fogNear = 8, v.fogFar = 40;
        const float fc[3] = {0.6f, 0.7f, 0.8f};
        memcpy(v.fogColor, fc, sizeof fc);
        v.lightCount = 3;
        gfx::Light3D& sun = v.lights[0];
        sun.direction[0] = -0.4f, sun.direction[1] = -1, sun.direction[2] = -0.5f;
        sun.color[0] = 3.0f, sun.color[1] = 2.8f, sun.color[2] = 2.5f;
        gfx::Light3D& pt = v.lights[1];
        pt.type = gfx::LightType::Point;
        pt.position[0] = 2.5f * cosf(t), pt.position[1] = 1.2f, pt.position[2] = 2.5f * sinf(t);
        pt.color[0] = 20, pt.color[1] = 2, pt.color[2] = 12;
        pt.range = 8, pt.decay = 1.5f;
        gfx::Light3D& sp = v.lights[2];
        sp.type = gfx::LightType::Spot;
        sp.position[0] = -3, sp.position[1] = 4, sp.position[2] = 1;
        sp.direction[0] = 0.4f, sp.direction[1] = -1, sp.direction[2] = -0.2f;
        sp.color[0] = 2, sp.color[1] = 18, sp.color[2] = 20;
        sp.range = 12, sp.decay = 1.5f, sp.spotOuter = 0.45f, sp.spotInner = 0.35f;
        gfx::begin3D(v);

        gfx::Draw3D d;
        trs(0, -0.5f, 0, 0, 20, 1, 20, d.model);
        d.color[0] = 0.5f, d.color[1] = 0.5f, d.color[2] = 0.55f;
        d.roughness = 0.6f;
        gfx::drawMesh(cube, d);
        for (int i = 0; i < 5; i++) {
            gfx::Draw3D c;
            trs(-4 + 2.0f * i, 0.5f, 0, t + i, 1, 1, 1, c.model);
            c.color[0] = 0.9f, c.color[1] = 0.6f - 0.1f * i, c.color[2] = 0.2f + 0.15f * i;
            c.metallic = i / 4.0f;
            c.roughness = 0.15f + 0.2f * i;
            if (i == 2) c.emission[0] = 0.0f, c.emission[1] = 0.6f, c.emission[2] = 0.8f;
            gfx::drawMesh(cube, c);
        }
        // a glass cube (alpha blended, after the opaque ones)
        gfx::Draw3D g;
        trs(0, 1.6f, -2, -t, 1.2f, 1.2f, 1.2f, g.model);
        g.color[0] = 0.4f, g.color[1] = 0.8f, g.color[2] = 1, g.color[3] = 0.4f;
        g.blend = gfx::Blend::Normal;
        g.depthWrite = false;
        gfx::drawMesh(cube, g);
        gfx::end3D();

        // 2D on top
        gfx::Vertex q[4] = {{20, 20, 0, 0, 0xC0FFFFFFu}, {220, 20, 1, 0, 0xC0FFFFFFu}, {220, 60, 1, 1, 0xC0FFFFFFu}, {20, 60, 0, 1, 0xC0FFFFFFu}};
        static const uint16_t qi[6] = {0, 1, 2, 0, 2, 3};
        gfx::draw(q, 4, qi, 6, 0, gfx::Blend::Normal);

        if (frame == 30 || frame == 90) {
            char p[64];
            snprintf(p, sizeof p, "sdmc:/nxk_cubes_%d.bmp", frame);
            gfx::requestScreenshot(p);
        }
        gfx::endFrame();
        if (frame == 60) {
            const gfx::Stats& s = gfx::lastFrameStats();
            platform::logf("frame 60: draws %u, vertices %u", s.drawCalls, s.vertices);
        }
        if (frame >= 120) break;
    }
    gfx::destroyMesh(cube);
    gfx::shutdown();
    platform::shutdown();
    return 0;
}
