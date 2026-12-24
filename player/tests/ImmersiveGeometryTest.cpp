#include "immersive_geometry.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
constexpr float kPi = 3.14159265358979323846f;

bool near(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void checkSpecInvariants(const CurvedScreenSpec& s) {
    assert(s.radius > 0.f);
    assert(s.centralAngle > 0.f && s.centralAngle < 2.f * kPi);
    assert(s.height > 0.f);
    assert(near(s.arcWidth, s.radius * s.centralAngle, 1e-5f));
    assert(near(s.aspectRatio, s.arcWidth / s.height, 1e-5f));
    assert(near(s.centerOffsetZ, s.radius, 1e-6f));
}

void testComputeCurvedScreen() {
    struct Case { float w, d, a; } cases[] = {
        {5.2f, 3.1f, 16.f / 9.f},
        {3.2f, 2.2f, 16.f / 9.f},
        {7.2f, 5.0f, 16.f / 9.f},
        {16.f / 9.f, 3.1f, 4.f / 3.f},
    };
    for (const auto& c : cases) {
        const CurvedScreenSpec s = computeCurvedScreen(c.w, c.d, c.a);
        checkSpecInvariants(s);
        // Viewer at origin, flat screen center at (0, 0, -d); cylinder axis at -d + r.
        const float axisZ = -c.d + s.centerOffsetZ;
        const float centerZ = axisZ - s.radius;
        assert(near(centerZ, -c.d, 1e-4f));
        const float halfTheta = 0.5f * s.centralAngle;
        const float edgeZ = axisZ - s.radius * std::cos(halfTheta);
        const float edgeX = s.radius * std::sin(halfTheta);
        assert(edgeZ > -c.d + 1e-4f);
        assert(edgeX > 0.f);
        assert(std::fabs(edgeX) <= 0.5f * s.arcWidth + 1e-3f);
    }

    const CurvedScreenSpec nanSpec = computeCurvedScreen(
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::quiet_NaN());
    checkSpecInvariants(nanSpec);
    assert(near(nanSpec.arcWidth / nanSpec.height, 16.f / 9.f, 1e-4f));

    const CurvedScreenSpec tiny = computeCurvedScreen(0.01f, 0.01f, 100.f);
    checkSpecInvariants(tiny);
    const CurvedScreenSpec huge = computeCurvedScreen(1000.f, 1000.f, 0.001f);
    checkSpecInvariants(huge);
    assert(huge.centralAngle <= 2.50f + 1e-5f);
}

void testIntersectCylinderRay() {
    const float dist = 3.1f;
    const CurvedScreenSpec s = computeCurvedScreen(5.2f, dist);
    // Cylinder axis sits at +centerOffsetZ along film +Z from the flat screen center,
    // so a viewer at flat-center depth -dist is at z = dist - centerOffsetZ in axis-local space.
    const float viewerZ = dist - s.centerOffsetZ;
    assert(std::fabs(viewerZ) < s.radius);
    const auto centerHit = intersectCylinderRay(0.f, 0.f, viewerZ, 0.f, 0.f, -1.f, s, 20.f);
    assert(centerHit.hit && centerHit.inside);
    assert(near(centerHit.t, dist, 1e-4f));
    assert(near(centerHit.u, 0.5f, 1e-5f));
    assert(near(centerHit.v, 0.5f, 1e-5f));

    for (float sign : {-1.f, 1.f}) {
        const float theta = sign * 0.49f * s.centralAngle;
        const float tx = s.radius * std::sin(theta);
        const float tz = -s.radius * std::cos(theta) - viewerZ;
        const float tlen = std::sqrt(tx * tx + tz * tz);
        const auto h = intersectCylinderRay(0.f, 0.f, viewerZ, tx / tlen, 0.f, tz / tlen, s, 20.f);
        assert(h.hit && h.inside);
        assert(near(h.u, sign < 0.f ? 0.01f : 0.99f, 1e-4f));
        assert(near(h.v, 0.5f, 1e-5f));

        const float beyond = sign * 0.55f * s.centralAngle;
        const float bx = s.radius * std::sin(beyond);
        const float bz = -s.radius * std::cos(beyond) - viewerZ;
        const float blen = std::sqrt(bx * bx + bz * bz);
        const auto miss = intersectCylinderRay(0.f, 0.f, viewerZ, bx / blen, 0.f, bz / blen, s, 20.f);
        assert(miss.hit && !miss.inside);
    }

    // Vertical bounds: v = 0.5 - hy/height, hy = t*dy, horizontal dist from axis R at theta=0
    // For a ray from (0,0,viewerZ), at theta=0 the forward horizontal travel is s.radius + viewerZ.
    const float horizRun = s.radius + viewerZ;
    const float vTargets[] = {0.05f, 0.25f, 0.75f, 0.95f};
    for (float vTarget : vTargets) {
        const float hy = (0.5f - vTarget) * s.height;
        const float len = std::sqrt(horizRun * horizRun + hy * hy);
        const auto h = intersectCylinderRay(0.f, 0.f, viewerZ, 0.f, hy / len, -horizRun / len, s, 20.f);
        assert(h.hit && h.inside);
        assert(near(h.v, vTarget, 1e-4f));
    }
    // Above top edge -> hit but outside
    const float topHy = 0.65f * s.height;
    const float topLen = std::sqrt(horizRun * horizRun + topHy * topHy);
    const auto above = intersectCylinderRay(0.f, 0.f, viewerZ, 0.f, topHy / topLen, -horizRun / topLen, s, 20.f);
    assert(above.hit && !above.inside);

    // Backwards ray (dz > 0): concave far root has hz > 0 -> miss
    const auto back = intersectCylinderRay(0.f, 0.f, viewerZ, 0.f, 0.f, 1.f, s, 20.f);
    assert(!back.hit && !back.inside);

    // Pure vertical ray -> A ~ 0 -> clean miss
    const auto vert = intersectCylinderRay(0.f, 0.f, viewerZ, 0.f, 1.f, 0.f, s, 20.f);
    assert(!vert.hit);
}

void testHeadParallax() {
    const float base = 0.04f;
    HeadParallaxState s{};
    for (int i = 0; i < 30; ++i) s = updateHeadParallax(0.f, 0.f, 3.1f, base, 1.f / 90.f, true, s);
    assert(near(s.x, 0.f, 1e-7f) && near(s.y, 0.f, 1e-7f));

    HeadParallaxState right{}, left{};
    for (int i = 0; i < 60; ++i) {
        right = updateHeadParallax(0.15f, 0.f, 3.1f, base, 1.f / 90.f, true, right);
        left = updateHeadParallax(-0.15f, 0.f, 3.1f, base, 1.f / 90.f, true, left);
    }
    assert(right.x > 0.f);
    assert(near(right.x, -left.x, 1e-6f));

    const float bound = std::min(0.45f * base, 0.044f - base);
    HeadParallaxState ext{};
    for (int i = 0; i < 200; ++i) {
        ext = updateHeadParallax(5.0f, -5.0f, 3.1f, base, 0.25f, true, ext);
        assert(std::fabs(ext.x) <= bound + 1e-6f);
        assert(base + std::fabs(ext.x) <= 0.044f + 1e-6f);
    }
    assert(std::fabs(ext.x) <= 0.45f * base + 1e-6f);

    assert(updateHeadParallax(0.15f, 0.1f, 3.1f, base, 0.011f, false, ext).x == 0.f);
    assert(updateHeadParallax(0.15f, 0.1f, 3.1f, base, 0.011f, false, ext).y == 0.f);

    // Converges smoothly without overshoot toward steady-state target
    HeadParallaxState cur{};
    HeadParallaxState prev{};
    float maxTargetBound = std::min(bound, bound * std::tanh((0.15f / 3.1f) * 5.0f));
    float lastX = 0.f;
    for (int i = 0; i < 30; ++i) {
        cur = updateHeadParallax(0.15f, 0.f, 3.1f, base, 1.f / 60.f, true, cur);
        assert(cur.x >= lastX - 1e-7f);
        assert(cur.x <= maxTargetBound + 1e-6f);
        lastX = cur.x;
        prev = cur;
    }
    (void)prev;
    const HeadParallaxState step = updateHeadParallax(0.15f, 0.f, 3.1f, base, 0.f, true, cur);
    assert(near(step.x, maxTargetBound, 1e-5f));
}
} // namespace

int main() {
    testComputeCurvedScreen();
    testIntersectCylinderRay();
    testHeadParallax();
    std::cout << "ImmersiveGeometryTest passed\n";
    return 0;
}
