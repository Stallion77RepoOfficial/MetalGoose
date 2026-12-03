// Metal-only helpers shared by every kernel (this header is included from .metal files and
// never from Swift, which only sees ShaderTypes.h).

#ifndef MGShaderCommon_h
#define MGShaderCommon_h

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"

inline half rgb2luma(half3 rgb) {
    return dot(rgb, half3(0.299h, 0.587h, 0.114h));
}

inline half3 clampColor(half3 color) {
    return clamp(color, half3(0.0h), half3(1.0h));
}

/// Maps non-negative linear HDR [0, inf) monotonically into [0, 1) with extra perceptual resolution near shadows.
inline half3 hdrToPerceptual(half3 c) {
    const half3 p = max(c, half3(0.0h));
    return sqrt(p / (1.0h + p));
}

/// Reversible Reinhard compression [0, inf) -> [0, 1) for tone-preserving neighborhood sharpening in HDR.
inline half3 hdrCompress(half3 c) {
    const half3 p = max(c, half3(0.0h));
    return p / (1.0h + p);
}

inline half3 hdrExpand(half3 t) {
    const half3 c = clamp(t, half3(0.0h), half3(0.9995h));
    return c / (1.0h - c);
}

/// Converts sRGB-encoded HUD overlay sprites to linear light for `.rgba16Float` HDR drawables.
inline half3 srgbToLinear(half3 c) {
    const half3 p = max(c, half3(0.0h));
    return select(pow((p + 0.055h) / 1.055h, 2.4h), p / 12.92h, p <= 0.04045h);
}

/// Video-range BT.709 luma and chroma (CbCr, as the two channels of the interleaved plane) -> RGB: the inverse of what
/// `bgraTo420` writes, and what the Neural Engine's images are in.
inline half3 yuvToRgb(half luma, half2 chroma) {
    const float y = fma(float(luma), 255.0f / 219.0f, -16.0f / 219.0f);
    const float2 cbcr = fma(float2(chroma), 255.0f / 224.0f, -128.0f / 224.0f);
    return clampColor(half3(
        half(fma(1.5748f, cbcr.y, y)),
        half(fma(-0.4681f, cbcr.y, fma(-0.1873f, cbcr.x, y))),
        half(fma(1.8556f, cbcr.x, y))
    ));
}

// Signed clamp is mandatory: `gid` is unsigned, so `gid.x - 1` wraps to 0xFFFFFFFF at
// the left/top edge and `max(0u, ...)` cannot recover it.
inline uint2 clampCoord(int2 p, uint width, uint height) {
    return uint2(clamp(p, int2(0), int2(int(width) - 1, int(height) - 1)));
}

#endif
