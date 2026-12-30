#pragma once
#include <algorithm>
#include <cmath>

struct CurvedScreenSpec {
    float radius = 3.75f;
    float centralAngle = 1.38f;
    float arcWidth = 5.2f;
    float height = 2.925f;
    float aspectRatio = 16.f / 9.f;
    float centerOffsetZ = 3.75f;
};

inline CurvedScreenSpec computeCurvedScreen(float widthM, float distanceM, float aspect = 16.f / 9.f) {
    const float w = std::clamp(std::isfinite(widthM) ? widthM : 5.2f, 1.0f, 12.0f);
    const float d = std::clamp(std::isfinite(distanceM) ? distanceM : 3.1f, 1.0f, 10.0f);
    const float a = std::clamp(std::isfinite(aspect) ? aspect : 16.f / 9.f, 0.25f, 4.0f);
    const float r = std::max(d * 1.15f, w * 0.72f);
    const float angle = std::clamp(w / r, 0.15f, 2.50f);
    const float arcW = r * angle;
    const float h = arcW / a;
    CurvedScreenSpec spec;
    spec.radius = r;
    spec.centralAngle = angle;
    spec.arcWidth = arcW;
    spec.height = h;
    spec.aspectRatio = arcW / h;
    spec.centerOffsetZ = r;
    return spec;
}

struct CylinderHit {
    bool hit = false;
    bool inside = false;
    float t = 0.f;
    float u = 0.f;
    float v = 0.f;
};

inline CylinderHit intersectCylinderRay(float px, float py, float pz,
                                        float dx, float dy, float dz,
                                        const CurvedScreenSpec& spec,
                                        float maxDist = 10.f) {
    const float R = spec.radius;
    const float A = dx * dx + dz * dz;
    if (A < 1e-8f) return {};
    const float B = 2.f * (px * dx + pz * dz);
    const float C = px * px + pz * pz - R * R;
    const float disc = B * B - 4.f * A * C;
    if (disc < 0.f) return {};
    const float sq = std::sqrt(disc);
    (void)C;
    const float t = (-B + sq) / (2.f * A);
    if (t <= 0.02f) return {};
    const float hx = px + t * dx;
    const float hy = py + t * dy;
    const float hz = pz + t * dz;
    if (hz >= -1e-4f) return {};
    const float theta = std::atan2(hx, -hz);
    const float u = 0.5f + theta / spec.centralAngle;
    const float v = 0.5f - hy / spec.height;
    CylinderHit out;
    out.hit = true;
    out.inside = (t <= maxDist && u >= 0.f && u < 1.f && v >= 0.f && v < 1.f);
    out.t = t;
    out.u = u;
    out.v = v;
    return out;
}

struct HeadParallaxState {
    float x = 0.f;
    float y = 0.f;
};

inline HeadParallaxState updateHeadParallax(float localHeadX, float localHeadY,
                                            float filmDistM, float baseOffset,
                                            float dtSec, bool enabled,
                                            HeadParallaxState prev) {
    if (!enabled) return {0.f, 0.f};
    const float dt = std::clamp(std::isfinite(dtSec) ? dtSec : 0.011f, 0.f, 0.25f);
    const float alpha = (dt <= 0.f) ? 1.f : (1.f - std::exp(-dt / 0.045f));
    if (!std::isfinite(baseOffset) || baseOffset <= 1e-5f) {
        return {prev.x + alpha * (0.f - prev.x), prev.y + alpha * (0.f - prev.y)};
    }
    const float dist = std::clamp(std::isfinite(filmDistM) ? filmDistM : 3.1f, 1.5f, 8.0f);
    // CPU head displacement request: 45% of base shift, with a 0.058 total budget.
    // GPU sampling applies a tighter 32% bound and a 0.054 total budget.
    const float maxX = std::min(baseOffset * 0.45f, std::max(0.f, 0.058f - baseOffset));
    const float maxY = baseOffset * 0.25f;
    const float hx = std::isfinite(localHeadX) ? localHeadX : 0.f;
    const float hy = std::isfinite(localHeadY) ? localHeadY : 0.f;
    const float targetX = maxX * std::tanh((hx / dist) * 5.0f);
    const float targetY = maxY * std::tanh((hy / dist) * 4.5f);
    return {std::clamp(prev.x + alpha * (targetX - prev.x), -maxX, maxX),
            std::clamp(prev.y + alpha * (targetY - prev.y), -maxY, maxY)};
}
