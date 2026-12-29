// -----------------------------------------------------------------------------------------
// NVEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2014-2026 rigaya
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// -----------------------------------------------------------------------------------------

// なだらかな陰影 (暗い肌, 髪, 壁, 空など) の段差を、輝度と色差の両方から取り除く。グレイン, 線, 質感は残す
//
// 段差の原因: 制作時の画像は0-255の256段階だが、動画の輝度は16-235の220段階しかない。その変換の際に、
// 6-7段階ごとに輝度の1段階が2回使用され、なだらかに変化するはずの輝度がそこで止まってしまう。
// 色差も、暗い場所ではグレーから数段階しか離れておらず、最大で半段階(10bitで2段階)ずれる。
//
// 輝度 (すべて縦横半分のサイズで、グレインを平均したうえで行い、補正量のみを元の画像に足すので、グレインは残る)
//   1. 傾き: 同じ面に属する周囲の画素から、輝度の変化の向きと速さを求める
//   2. その傾きに沿って、段差のちょうど1周期分の平均と比較する。本来の輝度なら差は0になる
//   3. 段差は輝度が同じ場所では同じなので、輝度の等しい線に沿って2回平均する。質感やグレインはここで打ち消し合う
//   4. 求められない場所 (細かい場所や複雑な場所) では何もしない。補正量はそこに向かって徐々に減らす
// 色差: 近い色の周囲の画素から、輝度に対して色差がどう変化するか (直線) を求め、その画素の輝度に合う色にする。これを2回行う
// どちらも、色は輝度に比例して変化する (= 同じ塗料) ものとして、周囲の画素が同じ面に属するかを判定する
// -----------------------------------------------------------------------------------------

#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstring>
#include "convert_csp.h"
#include "NVEncFilterSmoothShades.h"
#include "rgy_prm.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)
#include "rgy_cuda_util_kernel.h"

static const int SMOOTH_SHADES_BLOCK_X = 32;
static const int SMOOTH_SHADES_BLOCK_Y = 8;

//@kernels-begin
#define SMOOTH_SHADES_PLACES_SLOPE  64
#define SMOOTH_SHADES_PLACES_LEVEL  32
#define SMOOTH_SHADES_PLACES_NEAR   12
#define SMOOTH_SHADES_PLACES_COLOUR 64

struct SmoothShadesPlace { float x, y, fade; };

struct SmoothShadesPlacesSlope  { SmoothShadesPlace p[SMOOTH_SHADES_PLACES_SLOPE]; float most; };
struct SmoothShadesPlacesLevel  { SmoothShadesPlace p[SMOOTH_SHADES_PLACES_LEVEL]; };
struct SmoothShadesPlacesColour { SmoothShadesPlace p[SMOOTH_SHADES_PLACES_NEAR + SMOOTH_SHADES_PLACES_COLOUR]; float most; };

struct SmoothShadesSize {
    int width, height;           // 縦横半分のサイズ
    int smallWidth, smallHeight; // さらに1/4のサイズ
    float toSmallX, toSmallY;
};

static __device__ __inline__ float ss_clamp(const float x, const float low, const float high) {
    return fminf(fmaxf(x, low), high);
}
static __device__ __inline__ float ss_smoothstep(const float low, const float high, const float x) {
    const float t = ss_clamp((x - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
static __device__ __inline__ float ss_max_abs(const float a, const float b) {
    return fmaxf(fabsf(a), fabsf(b));
}

// 輝度と色差は10bitの段階で数える (輝度は黒を0、色差はグレーを0とする)
// textureには ushort4 = (輝度 + 64, u + 512, v + 512) * 64, 補正量は (+ 64) * 512, 確かさは * 65535 で保存する
static __device__ __inline__ unsigned short ss_fix(const float x) {
    return (unsigned short)ss_clamp(x + 0.5f, 0.0f, 65535.0f);
}
static __device__ __inline__ unsigned short ss_fix_y(const float y)     { return ss_fix((y + 64.0f) * 64.0f); }
static __device__ __inline__ unsigned short ss_fix_c(const float c)     { return ss_fix((c + 512.0f) * 64.0f); }
static __device__ __inline__ unsigned short ss_fix_level(const float l) { return ss_fix((l + 64.0f) * 512.0f); }
static __device__ __inline__ unsigned short ss_fix_sure(const float s)  { return ss_fix(s * 65535.0f); }
static __device__ __inline__ float ss_y(const float t)     { return t * (65535.0f / 64.0f) - 64.0f; }
static __device__ __inline__ float ss_c(const float t)     { return t * (65535.0f / 64.0f) - 512.0f; }
static __device__ __inline__ float ss_level(const float t) { return t * (65535.0f / 512.0f) - 64.0f; }

struct SmoothShadesColour { float y, u, v, w; };

static __device__ __inline__ SmoothShadesColour ss_read(cudaTextureObject_t tex, const float x, const float y) {
    const float4 t = tex2D<float4>(tex, x, y);
    SmoothShadesColour p;
    p.y = ss_y(t.x);
    p.u = ss_c(t.y);
    p.v = ss_c(t.z);
    p.w = t.w;
    return p;
}

// 同じ塗料なら、色差は輝度に比例する: 輝度が1段階変わるときの色差の変化
static __device__ __inline__ float2 ss_paint(const float y, const float u, const float v) {
    const float inv = 1.0f / fmaxf(y + 8.0f, 24.0f);
    return make_float2(ss_clamp(u * inv, -0.8f, 0.8f), ss_clamp(v * inv, -0.8f, 0.8f));
}
// pはmeと同じ面の色か
static __device__ __inline__ float ss_alike(const SmoothShadesColour& p, const SmoothShadesColour& me, const float2 paint, const float range) {
    const float t = p.y - me.y;
    return 1.0f - ss_smoothstep(3.0f * range, 6.0f * range, ss_max_abs(p.u - me.u - paint.x * t, p.v - me.v - paint.y * t));
}
static __device__ __inline__ bool ss_inside(const float x, const float y, const SmoothShadesSize& s) {
    return x >= 0.0f && y >= 0.0f && x <= (float)s.width && y <= (float)s.height;
}

template<typename T>
static __device__ __inline__ T ss_at(const uint8_t *__restrict__ p, const int pitch, int x, int y, const int width, const int height) {
    x = (x < 0) ? 0 : ((x >= width)  ? width  - 1 : x);
    y = (y < 0) ? 0 : ((y >= height) ? height - 1 : y);
    return *(const T *)(p + y * pitch + x * sizeof(T));
}

// 輝度を縦横半分にする
__global__ void kernel_ss_mean(float *__restrict__ pDst, const int width, const int height,
    const uint8_t *__restrict__ pSrcY, const int srcPitch, const int srcWidth, const int srcHeight) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < width && iy < height) {
        const int x = ix * 2, y = iy * 2;
        const int sum = ss_at<uint16_t>(pSrcY, srcPitch, x, y,     srcWidth, srcHeight) + ss_at<uint16_t>(pSrcY, srcPitch, x + 1, y,     srcWidth, srcHeight)
                      + ss_at<uint16_t>(pSrcY, srcPitch, x, y + 1, srcWidth, srcHeight) + ss_at<uint16_t>(pSrcY, srcPitch, x + 1, y + 1, srcWidth, srcHeight);
        pDst[iy * width + ix] = (float)sum * (1.0f / 256.0f) - 64.0f;
    }
}

// グレインを平均した、縦横半分の画像
__global__ void kernel_ss_half(cudaSurfaceObject_t surf, const float *__restrict__ pMean,
    const uint8_t *__restrict__ pSrcU, const int srcPitchU, const uint8_t *__restrict__ pSrcV, const int srcPitchV, const int width, const int height) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < width && iy < height) {
        float sum = 0.0f, all = 0.0f;
        int u = 0, v = 0;
        for (int j = -2; j <= 2; j++) {
            for (int i = -2; i <= 2; i++) {
                const float w = expf(-0.32f * (float)(i * i + j * j));
                sum += w * ss_at<float>((const uint8_t *)pMean, width * (int)sizeof(float), ix + i, iy + j, width, height);
                all += w;
                if (-2 < i && i < 2 && -2 < j && j < 2) {
                    u += ss_at<uint16_t>(pSrcU, srcPitchU, ix + i, iy + j, width, height);
                    v += ss_at<uint16_t>(pSrcV, srcPitchV, ix + i, iy + j, width, height);
                }
            }
        }
        const float cu = (float)u * (1.0f / (9.0f * 64.0f)) - 512.0f;
        const float cv = (float)v * (1.0f / (9.0f * 64.0f)) - 512.0f;
        surf2Dwrite(make_ushort4(ss_fix_y(sum / all), ss_fix_c(cu), ss_fix_c(cv), 0), surf, ix * (int)sizeof(ushort4), iy);
    }
}

// 遠くの画素用の、さらに1/4の画像
__global__ void kernel_ss_small(cudaSurfaceObject_t surf, cudaTextureObject_t tex, const SmoothShadesSize size) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < size.smallWidth && iy < size.smallHeight) {
        const float x = (ix + 0.5f) / size.toSmallX, y = (iy + 0.5f) / size.toSmallY;
        const float4 a = tex2D<float4>(tex, x - 1.0f, y - 1.0f), b = tex2D<float4>(tex, x + 1.0f, y - 1.0f);
        const float4 c = tex2D<float4>(tex, x - 1.0f, y + 1.0f), d = tex2D<float4>(tex, x + 1.0f, y + 1.0f);
        const float k = 0.25f * 65535.0f;
        surf2Dwrite(make_ushort4(ss_fix((a.x + b.x + c.x + d.x) * k), ss_fix((a.y + b.y + c.y + d.y) * k), ss_fix((a.z + b.z + c.z + d.z) * k), 0),
            surf, ix * (int)sizeof(ushort4), iy);
    }
}

// 1. 輝度の傾き (同じ面に属する周囲の画素を通る平面)
__global__ void kernel_ss_slope(float4 *__restrict__ pDst, cudaTextureObject_t texHalf, cudaTextureObject_t texSmall,
    const SmoothShadesSize size, const float range, const SmoothShadesPlacesSlope places) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < size.width && iy < size.height) {
        const float x = ix + 0.5f, y = iy + 0.5f;
        const SmoothShadesColour me = ss_read(texHalf, x, y);
        const float2 paint = ss_paint(me.y, me.u, me.v);
        float all = 0.001f, t1 = 0.0f, mx = 0.0f, my = 0.0f, tx = 0.0f, ty = 0.0f, xx = 0.001f, xy = 0.0f, yy = 0.001f;
        for (int i = 0; i < SMOOTH_SHADES_PLACES_SLOPE; i++) {
            const float dx = places.p[i].x, dy = places.p[i].y;
            if (!ss_inside(x + dx, y + dy, size)) {
                continue;
            }
            const SmoothShadesColour p = ss_read(texSmall, (x + dx) * size.toSmallX, (y + dy) * size.toSmallY);
            const float t = p.y - me.y;
            const float w = places.p[i].fade * ss_alike(p, me, paint, range) * expf(t * t * (-0.5f / (14.0f * 14.0f)));
            all += w;
            t1  += w * t;
            mx  += w * dx;
            my  += w * dy;
            tx  += w * t * dx;
            ty  += w * t * dy;
            xx  += w * dx * dx;
            xy  += w * dx * dy;
            yy  += w * dy * dy;
        }
        const float inv = 1.0f / all;
        mx *= inv; my *= inv; t1 *= inv;
        tx = tx * inv - mx * t1;
        ty = ty * inv - my * t1;
        xx = xx * inv - mx * mx + 4.0f;
        xy = xy * inv - mx * my;
        yy = yy * inv - my * my + 4.0f;
        const float det = 1.0f / (xx * yy - xy * xy);
        pDst[iy * size.width + ix] = make_float4((tx * yy - ty * xy) * det, (ty * xx - tx * xy) * det, ss_smoothstep(0.03f, 0.12f, all / places.most), 0.0f);
    }
}

// 2. 傾きに沿った、段差の1周期分の平均との差
__global__ void kernel_ss_strip(cudaSurfaceObject_t surf, cudaTextureObject_t texHalf, const float4 *__restrict__ pSlope,
    const SmoothShadesSize size, const float period, const float range) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < size.width && iy < size.height) {
        const float longest = 200.0f;
        const float x = ix + 0.5f, y = iy + 0.5f;
        const SmoothShadesColour me = ss_read(texHalf, x, y);
        const float4 slope = pSlope[iy * size.width + ix];
        const float steep = sqrtf(slope.x * slope.x + slope.y * slope.y) + 0.000001f;
        float level = 0.0f, sure = 0.0f;
        {
            const float2 paint = ss_paint(me.y, me.u, me.v);
            const float upx = slope.x / steep, upy = slope.y / steep;
            float half_way = period * 0.5f / steep;
            const float slow = fminf(1.0f, longest / half_way);
            half_way = fminf(half_way, longest);
            // 1周期分の窓を3つ: 画素を中心とするものと、上下に半周期ずらしたもの
            float found[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f }; // 半周期ごと
            for (int i = 0; i < 32; i++) {
                const float s = half_way * (-2.0f + (i + 0.5f) * 0.125f);
                const float px = x + s * upx, py = y + s * upy;
                if (!ss_inside(px, py, size)) {
                    continue;
                }
                const SmoothShadesColour p = ss_read(texHalf, px, py);
                const float off = p.y - me.y - steep * s;
                const float w = (1.0f - ss_smoothstep(6.0f * range, 10.0f * range, fabsf(off))) * ss_alike(p, me, paint, range);
                found[i >> 3] += w;
                sum[i >> 3] += w * off;
            }
            float all = 0.0f, best = 0.0f;
            for (int k = 0; k < 3; k++) {
                const float f = found[k] + found[k + 1];
                const float good = ss_smoothstep(0.5f, 0.9f, f * (1.0f / 16.0f));
                const float weight = (k == 1) ? good : 0.25f * good;
                best = fmaxf(best, weight);
                all += weight;
                level += weight * (sum[k] + sum[k + 1]) / fmaxf(f, 0.001f);
            }
            level /= fmaxf(all, 0.0001f);
            sure = best * slow * slow * slope.z * (1.0f - ss_smoothstep(2.0f, 3.5f, steep));
        }
        surf2Dwrite(make_ushort4(ss_fix_y(me.y + level), ss_fix_level(level), ss_fix_sure(sure), 0), surf, ix * (int)sizeof(ushort4), iy);
    }
}

// 3. 輝度の等しい線に沿った平均
template<bool last>
__global__ void kernel_ss_along(cudaSurfaceObject_t surf, float2 *__restrict__ pLevel, cudaTextureObject_t texHalf, cudaTextureObject_t texAlong,
    const float4 *__restrict__ pSlope, const SmoothShadesSize size, const float range) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < size.width && iy < size.height) {
        const float reach = 70.0f;
        const float x = ix + 0.5f, y = iy + 0.5f;
        const SmoothShadesColour me = ss_read(texHalf, x, y);
        const float4 slope = pSlope[iy * size.width + ix];
        const float4 own = tex2D<float4>(texAlong, x, y);
        const float even = ss_y(own.x); // ここまでの補正をした輝度
        const float steep2 = slope.x * slope.x + slope.y * slope.y;
        const float steep = sqrtf(steep2) + 0.000001f;
        float level = 0.0f, sure = 0.0f;
        {
            const float2 paint = ss_paint(me.y, me.u, me.v);
            const float sidex = -slope.y / steep, sidey = slope.x / steep;
            const float invSteep2 = 1.0f / (steep2 + 0.0025f);
            const float invRange2 = -0.5f / (range * range);
            float all = own.z, sum = own.z * ss_level(own.y), most = 1.0f;
            for (int i = -16; i < 16; i++) {
                const float k = (i < 0 ? (float)(-1 - i) : (float)i) * (1.0f / 16.0f) + 0.04f;
                const float fade = 1.0f - 0.7f * k;
                most += fade;
                float px = x + (i < 0 ? -reach : reach) * k * sidex, py = y + (i < 0 ? -reach : reach) * k * sidey;
                // そこから傾きに沿って、輝度が等しくなる場所まで移動する
                const float move = (ss_y(tex2D<float4>(texAlong, px, py).x) - even) * invSteep2;
                px -= slope.x * move;
                py -= slope.y * move;
                if (steep * fabsf(move) > 14.0f || !ss_inside(px, py, size)) {
                    continue;
                }
                const float4 q = tex2D<float4>(texAlong, px, py);
                const SmoothShadesColour p = ss_read(texHalf, px, py);
                const float off = ss_y(q.x) - even;
                const float w = fade * expf(off * off * invRange2) * ss_alike(p, me, paint, range) * q.z;
                all += w;
                sum += w * ss_level(q.y);
            }
            level = sum / (all + 0.0001f);
            sure = all / most;
            if (last) {
                sure = ss_smoothstep(0.05f, 0.2f, sure) * (1.0f - ss_smoothstep(4.0f * range, 6.0f * range, fabsf(level)));
            }
        }
        if (last) {
            pLevel[iy * size.width + ix] = make_float2(level, sure);
            surf2Dwrite(make_ushort4(ss_fix_y(me.y), ss_fix_c(me.u), ss_fix_c(me.v), ss_fix_sure(sure)), surf, ix * (int)sizeof(ushort4), iy);
        } else {
            surf2Dwrite(make_ushort4(ss_fix_y(me.y + level), ss_fix_level(level), ss_fix_sure(sure), 0), surf, ix * (int)sizeof(ushort4), iy);
        }
    }
}

// 4. 補正できない場所に向かって、補正量を徐々に減らす
__global__ void kernel_ss_level(cudaSurfaceObject_t surf, const float2 *__restrict__ pLevel, cudaTextureObject_t texSure,
    const SmoothShadesSize size, const float range, const SmoothShadesPlacesLevel places) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < size.width && iy < size.height) {
        const float2 own = pLevel[iy * size.width + ix];
        float level = 0.0f;
        if (own.y > 0.0f) {
            const float x = ix + 0.5f, y = iy + 0.5f;
            const SmoothShadesColour me = ss_read(texSure, x, y);
            const float2 paint = ss_paint(me.y, me.u, me.v);
            float all = 0.001f, sum = 0.001f * own.y;
            for (int i = 0; i < SMOOTH_SHADES_PLACES_LEVEL; i++) {
                const float px = x + places.p[i].x, py = y + places.p[i].y;
                if (!ss_inside(px, py, size)) {
                    continue;
                }
                const SmoothShadesColour p = ss_read(texSure, px, py);
                const float t = (p.y - me.y) * (1.0f / 20.0f);
                const float w = places.p[i].fade * ss_alike(p, me, paint, range) * expf(-0.5f * t * t);
                all += w;
                sum += w * p.w;
            }
            level = own.x * fminf(3.0f * own.y, 1.0f) * ss_smoothstep(0.5f, 0.92f, sum / all);
        }
        surf2Dwrite(make_ushort4(ss_fix_level(level), 0, 0, 0), surf, ix * (int)sizeof(ushort4), iy);
    }
}

// 補正後の輝度 (lumaがfalseなら補正量は0)
__global__ void kernel_ss_even(cudaSurfaceObject_t surf, cudaTextureObject_t texHalf, cudaTextureObject_t texLevel, const SmoothShadesSize size, const bool luma) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < size.width && iy < size.height) {
        const float x = ix + 0.5f, y = iy + 0.5f;
        const SmoothShadesColour me = ss_read(texHalf, x, y);
        float level = 0.0f;
        if (luma) {
            float sum = 0.0f, all = 0.0f;
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    const float w = expf(-0.72f * (float)(i * i + j * j));
                    sum += w * tex2D<float4>(texLevel, x + 1.8f * i, y + 1.8f * j).x;
                    all += w;
                }
            }
            level = ss_level(sum / all);
        }
        surf2Dwrite(make_ushort4(ss_fix_y(me.y + level), ss_fix_c(me.u), ss_fix_c(me.v), ss_fix_level(level)), surf, ix * (int)sizeof(ushort4), iy);
    }
}

// 補正後の輝度と1回目の色差の、1/4の画像
__global__ void kernel_ss_small_colour(cudaSurfaceObject_t surf, cudaTextureObject_t texEven, const float4 *__restrict__ pColour, const SmoothShadesSize size) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < size.smallWidth && iy < size.smallHeight) {
        const float x = (ix + 0.5f) / size.toSmallX, y = (iy + 0.5f) / size.toSmallY;
        const float luma = 0.25f * (tex2D<float4>(texEven, x - 1.0f, y - 1.0f).x + tex2D<float4>(texEven, x + 1.0f, y - 1.0f).x
                                  + tex2D<float4>(texEven, x - 1.0f, y + 1.0f).x + tex2D<float4>(texEven, x + 1.0f, y + 1.0f).x);
        float u = 0.0f, v = 0.0f;
        const int x0 = (int)(x - 2.0f + 0.5f), y0 = (int)(y - 2.0f + 0.5f);
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 4; i++) {
                const float4 c = ss_at<float4>((const uint8_t *)pColour, size.width * (int)sizeof(float4), x0 + i, y0 + j, size.width, size.height);
                u += c.x;
                v += c.y;
            }
        }
        surf2Dwrite(make_ushort4(ss_fix(luma * 65535.0f), ss_fix_c(u * (1.0f / 16.0f)), ss_fix_c(v * (1.0f / 16.0f)), 0), surf, ix * (int)sizeof(ushort4), iy);
    }
}

// 色差を輝度から求める。firstでは周囲の画素の色もまだ補正されていない
template<bool first>
__global__ void kernel_ss_colour(float4 *__restrict__ pDst, cudaTextureObject_t texEven, const float4 *__restrict__ pColour, cudaTextureObject_t texSmall,
    const SmoothShadesSize size, const float range, const SmoothShadesPlacesColour places) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < size.width && iy < size.height) {
        const float x = ix + 0.5f, y = iy + 0.5f;
        SmoothShadesColour me = ss_read(texEven, x, y);
        if (!first) {
            const float4 c = pColour[iy * size.width + ix];
            me.u = c.x;
            me.v = c.y;
        }
        const float2 paint = ss_paint(me.y, me.u, me.v);
        const float invBright = 1.0f / fmaxf(me.y, 4.0f);
        // 似た画素の合計 (この画素の値からの差で数える)
        float all = 0.0001f, all_near = 0.0001f, y1 = 0.0f, y2 = 0.0f, y_near = 0.0f, u1 = 0.0f, v1 = 0.0f, yu = 0.0f, yv = 0.0f;
        for (int i = 0; i < SMOOTH_SHADES_PLACES_NEAR + SMOOTH_SHADES_PLACES_COLOUR; i++) {
            const float px = x + places.p[i].x, py = y + places.p[i].y;
            if (!ss_inside(px, py, size)) {
                continue;
            }
            const SmoothShadesColour p = ss_read(texSmall, px * size.toSmallX, py * size.toSmallY);
            const float t = p.y - me.y;
            const float u = p.u - me.u - paint.x * t, v = p.v - me.v - paint.y * t;
            const float w = (1.0f - ss_smoothstep(1.25f * range, 2.75f * range, ss_max_abs(u, v)))
                * (1.0f - ss_smoothstep(0.3f, 0.6f, fabsf(logf(fmaxf(p.y, 4.0f) * invBright))));
            if (i < SMOOTH_SHADES_PLACES_NEAR) {
                all_near += w;
                y_near += w * t;
            } else {
                const float f = w * places.p[i].fade;
                all += f;
                y1 += f * t;
                y2 += f * t * t;
                u1 += f * u;
                v1 += f * v;
                yu += f * t * u;
                yv += f * t * v;
            }
        }
        const float inv = 1.0f / all;
        y1 *= inv; u1 *= inv; v1 *= inv;
        y2 = fmaxf(y2 * inv - y1 * y1, 0.0f);
        const float slope_u = ss_clamp((yu * inv - y1 * u1) / (y2 + 9.0f), -0.12f, 0.12f);
        const float slope_v = ss_clamp((yv * inv - y1 * v1) / (y2 + 9.0f), -0.12f, 0.12f);
        const float change_u = u1 - slope_u * y1, change_v = v1 - slope_v * y1;
        // 確かさ: 似た画素が十分にあり、輝度もそれらに近い
        const float sure = ss_smoothstep(0.03f, 0.12f, all / places.most)
            * (1.0f - ss_smoothstep(2.0f, 3.0f, fabsf(y1) / fmaxf(sqrtf(y2), fmaxf(0.05f * me.y, 4.0f))))
            * (1.0f - ss_smoothstep(1.0f, 2.0f, fabsf(y_near / all_near) / fmaxf(0.08f * me.y, 4.0f)));
        if (first) {
            const float share = sure * (1.0f - ss_smoothstep(1.5f * range, 3.0f * range, sure * ss_max_abs(change_u, change_v)));
            pDst[iy * size.width + ix] = make_float4(me.u + change_u * share, me.v + change_v * share, 0.0f, 0.0f);
        } else {
            pDst[iy * size.width + ix] = make_float4(me.u + change_u, me.v + change_v, sure, 0.0f);
        }
    }
}

// 輝度の補正量を元の画像に足す
__global__ void kernel_ss_out_y(uint8_t *__restrict__ pDst, const int dstPitch, const uint8_t *__restrict__ pSrc, const int srcPitch,
    const int width, const int height, cudaTextureObject_t texEven) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < width && iy < height) {
        const float level = ss_level(tex2D<float4>(texEven, (ix + 0.5f) * 0.5f, (iy + 0.5f) * 0.5f).w);
        const float src = (float)*(const uint16_t *)(pSrc + iy * srcPitch + ix * sizeof(uint16_t));
        *(uint16_t *)(pDst + iy * dstPitch + ix * sizeof(uint16_t)) = (uint16_t)ss_clamp(src + level * 64.0f + 0.5f, 0.0f, 65535.0f);
    }
}

// 色差を置き換える。大きく変わる場合は変えない
__global__ void kernel_ss_out_uv(uint8_t *__restrict__ pDstU, const int dstPitchU, uint8_t *__restrict__ pDstV, const int dstPitchV,
    const uint8_t *__restrict__ pSrcU, const int srcPitchU, const uint8_t *__restrict__ pSrcV, const int srcPitchV,
    const int width, const int height, const float4 *__restrict__ pColour, const float range) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < width && iy < height) {
        const float4 c = pColour[iy * width + ix];
        const float u = (float)*(const uint16_t *)(pSrcU + iy * srcPitchU + ix * sizeof(uint16_t));
        const float v = (float)*(const uint16_t *)(pSrcV + iy * srcPitchV + ix * sizeof(uint16_t));
        float change_u = (c.x + 512.0f - u * (1.0f / 64.0f)) * c.z;
        float change_v = (c.y + 512.0f - v * (1.0f / 64.0f)) * c.z;
        const float share = 64.0f * (1.0f - ss_smoothstep(1.5f * range, 3.0f * range, ss_max_abs(change_u, change_v)));
        *(uint16_t *)(pDstU + iy * dstPitchU + ix * sizeof(uint16_t)) = (uint16_t)ss_clamp(u + change_u * share + 0.5f, 0.0f, 65535.0f);
        *(uint16_t *)(pDstV + iy * dstPitchV + ix * sizeof(uint16_t)) = (uint16_t)ss_clamp(v + change_v * share + 0.5f, 0.0f, 65535.0f);
    }
}

// 周囲の画素の場所: 黄金角で少しずつ回しながら、遠くまで均等に配置する
static void smooth_shades_places(SmoothShadesPlace *places, const int count, const float reach, const float spread2, float *most) {
    float wx = 0.0f, wy = 1.0f, sum = 0.0f;
    for (int i = 0; i < count; i++) {
        const float away = reach * sqrtf((i + 0.5f) / (float)count);
        const float nx = wx * -0.737369f - wy * 0.675490f, ny = wx * 0.675490f + wy * -0.737369f;
        wx = nx;
        wy = ny;
        places[i].x = away * wx;
        places[i].y = away * wy;
        places[i].fade = expf(-0.5f * away * away / spread2);
        sum += places[i].fade;
    }
    if (most) {
        *most = sum;
    }
}
static SmoothShadesPlacesSlope smooth_shades_places_slope() {
    SmoothShadesPlacesSlope places;
    smooth_shades_places(places.p, SMOOTH_SHADES_PLACES_SLOPE, 90.0f, 40.0f * 40.0f, &places.most);
    return places;
}
static SmoothShadesPlacesLevel smooth_shades_places_level() {
    SmoothShadesPlacesLevel places;
    smooth_shades_places(places.p, SMOOTH_SHADES_PLACES_LEVEL, 44.0f, 22.0f * 22.0f, nullptr);
    return places;
}
static SmoothShadesPlacesColour smooth_shades_places_colour() {
    SmoothShadesPlacesColour places;
    // 最初の12か所は近く (6と12画素)、残りは均等に配置する
    float wx = 0.0f, wy = 1.0f;
    for (int i = 0; i < SMOOTH_SHADES_PLACES_NEAR; i++) {
        const float nx = wx * 0.5f - wy * 0.866025f, ny = wx * 0.866025f + wy * 0.5f;
        wx = nx;
        wy = ny;
        const float away = (i < SMOOTH_SHADES_PLACES_NEAR / 2) ? 6.0f : 12.0f;
        places.p[i].x = away * wx;
        places.p[i].y = away * wy;
        places.p[i].fade = 1.0f;
    }
    smooth_shades_places(places.p + SMOOTH_SHADES_PLACES_NEAR, SMOOTH_SHADES_PLACES_COLOUR, 200.0f, 200.0f * 200.0f * 0.36f, &places.most);
    return places;
}
//@kernels-end

RGY_ERR SmoothShadesImage::alloc(const int width, const int height) {
    release();
    const auto desc = cudaCreateChannelDesc<ushort4>();
    auto cudaerr = cudaMallocArray(&m_array, &desc, width, height, cudaArraySurfaceLoadStore);
    if (cudaerr != cudaSuccess) {
        m_array = nullptr;
        return err_to_rgy(cudaerr);
    }
    cudaResourceDesc res;
    memset(&res, 0, sizeof(res));
    res.resType = cudaResourceTypeArray;
    res.res.array.array = m_array;
    cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0]   = cudaAddressModeClamp;
    texDesc.addressMode[1]   = cudaAddressModeClamp;
    texDesc.filterMode       = cudaFilterModeLinear;
    texDesc.readMode         = cudaReadModeNormalizedFloat;
    texDesc.normalizedCoords = 0;
    if (cudaSuccess != (cudaerr = cudaCreateTextureObject(&m_tex, &res, &texDesc, nullptr))) {
        m_tex = 0;
        release();
        return err_to_rgy(cudaerr);
    }
    if (cudaSuccess != (cudaerr = cudaCreateSurfaceObject(&m_surf, &res))) {
        m_surf = 0;
        release();
        return err_to_rgy(cudaerr);
    }
    return RGY_ERR_NONE;
}

void SmoothShadesImage::release() {
    if (m_surf) {
        cudaDestroySurfaceObject(m_surf);
        m_surf = 0;
    }
    if (m_tex) {
        cudaDestroyTextureObject(m_tex);
        m_tex = 0;
    }
    if (m_array) {
        cudaFreeArray(m_array);
        m_array = nullptr;
    }
}

tstring NVEncFilterParamSmoothShades::print() const {
    return smoothShades.print();
}

NVEncFilterSmoothShades::NVEncFilterSmoothShades() :
    m_halfWidth(0), m_halfHeight(0),
    m_mean(), m_slope(), m_level(), m_colour(),
    m_half(), m_small(), m_work(), m_even() {
    m_name = _T("smooth-shades");
}

NVEncFilterSmoothShades::~NVEncFilterSmoothShades() {
    close();
}

RGY_ERR NVEncFilterSmoothShades::checkParam(const std::shared_ptr<NVEncFilterParamSmoothShades> prm) {
    if (prm->frameOut.height <= 0 || prm->frameOut.width <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->frameIn.csp != RGY_CSP_YV12_16) {
        AddMessage(RGY_LOG_ERROR, _T("only 4:2:0 with 16 bits is supported here, not %s.\n"), RGY_CSP_NAMES[prm->frameIn.csp]);
        AddMessage(RGY_LOG_ERROR, _T("please use an input or --output-depth of more than 8 bits, and 4:2:0.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->smoothShades.period < 4.0f || 200.0f < prm->smoothShades.period) {
        prm->smoothShades.period = clamp(prm->smoothShades.period, 4.0f, 200.0f);
        AddMessage(RGY_LOG_WARN, _T("period should be in range of %.1f - %.1f.\n"), 4.0f, 200.0f);
    }
    if (prm->smoothShades.range < 0.1f || 6.0f < prm->smoothShades.range) {
        prm->smoothShades.range = clamp(prm->smoothShades.range, 0.1f, 6.0f);
        AddMessage(RGY_LOG_WARN, _T("range should be in range of %.1f - %.1f.\n"), 0.1f, 6.0f);
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterSmoothShades::allocBuf(const int width, const int height) {
    if (m_halfWidth == width && m_halfHeight == height) {
        return RGY_ERR_NONE;
    }
    m_halfWidth = 0;
    m_halfHeight = 0;
    const std::vector<std::pair<std::unique_ptr<CUMemBuf> *, size_t>> buffers = {
        { &m_mean,   sizeof(float)  },
        { &m_slope,  sizeof(float4) },
        { &m_level,  sizeof(float2) },
        { &m_colour, sizeof(float4) }
    };
    for (auto& buf : buffers) {
        *buf.first = std::make_unique<CUMemBuf>((size_t)width * height * buf.second);
        auto sts = (*buf.first)->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate buffer: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    for (auto image : { &m_half, &m_work[0], &m_work[1], &m_even, &m_small }) {
        auto sts = (image == &m_small) ? image->alloc(divCeil(width, 4), divCeil(height, 4)) : image->alloc(width, height);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate image: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    m_halfWidth = width;
    m_halfHeight = height;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterSmoothShades::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    RGY_ERR sts = RGY_ERR_NONE;
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamSmoothShades>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if ((sts = checkParam(prm)) != RGY_ERR_NONE) {
        return sts;
    }

    sts = AllocFrameBuf(prm->frameOut, 1);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(sts));
        return RGY_ERR_MEMORY_ALLOC;
    }
    for (int i = 0; i < RGY_CSP_PLANES[pParam->frameOut.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }
    const auto planeU = getPlane(&prm->frameOut, RGY_PLANE_U);
    if ((sts = allocBuf(planeU.width, planeU.height)) != RGY_ERR_NONE) {
        return sts;
    }

    setFilterInfo(pParam->print());
    m_param = prm;
    return sts;
}

RGY_ERR NVEncFilterSmoothShades::procFrame(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamSmoothShades>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    const auto srcY = getPlane(pInputFrame, RGY_PLANE_Y), srcU = getPlane(pInputFrame, RGY_PLANE_U), srcV = getPlane(pInputFrame, RGY_PLANE_V);
    auto dstY = getPlane(pOutputFrame, RGY_PLANE_Y), dstU = getPlane(pOutputFrame, RGY_PLANE_U), dstV = getPlane(pOutputFrame, RGY_PLANE_V);
    auto sts = allocBuf(srcU.width, srcU.height); // interlaceの場合など、サイズが変わる場合のみ再確保される
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    SmoothShadesSize size;
    size.width       = srcU.width;
    size.height      = srcU.height;
    size.smallWidth  = divCeil(size.width, 4);
    size.smallHeight = divCeil(size.height, 4);
    size.toSmallX    = (float)size.smallWidth  / (float)size.width;
    size.toSmallY    = (float)size.smallHeight / (float)size.height;

    const float period = prm->smoothShades.period;
    const float range = prm->smoothShades.range;
    auto mean   = (float  *)m_mean->ptr;
    auto slope  = (float4 *)m_slope->ptr;
    auto level  = (float2 *)m_level->ptr;
    auto colour = (float4 *)m_colour->ptr;

    const dim3 block(SMOOTH_SHADES_BLOCK_X, SMOOTH_SHADES_BLOCK_Y);
    const dim3 gridFull(divCeil(srcY.width, block.x), divCeil(srcY.height, block.y));
    const dim3 grid(divCeil(size.width, block.x), divCeil(size.height, block.y));
    const dim3 gridSmall(divCeil(size.smallWidth, block.x), divCeil(size.smallHeight, block.y));

    kernel_ss_mean<<<grid, block, 0, stream>>>(mean, size.width, size.height, srcY.ptr[0], srcY.pitch[0], srcY.width, srcY.height);
    kernel_ss_half<<<grid, block, 0, stream>>>(m_half.surf(), mean, srcU.ptr[0], srcU.pitch[0], srcV.ptr[0], srcV.pitch[0], size.width, size.height);
    if (prm->smoothShades.luma) {
        static const auto placesSlope = smooth_shades_places_slope();
        static const auto placesLevel = smooth_shades_places_level();
        kernel_ss_small<<<gridSmall, block, 0, stream>>>(m_small.surf(), m_half.tex(), size);
        kernel_ss_slope<<<grid, block, 0, stream>>>(slope, m_half.tex(), m_small.tex(), size, range, placesSlope);
        kernel_ss_strip<<<grid, block, 0, stream>>>(m_work[0].surf(), m_half.tex(), slope, size, period, range);
        kernel_ss_along<false><<<grid, block, 0, stream>>>(m_work[1].surf(), nullptr, m_half.tex(), m_work[0].tex(), slope, size, range);
        kernel_ss_along<true><<<grid, block, 0, stream>>>(m_work[0].surf(), level, m_half.tex(), m_work[1].tex(), slope, size, range);
        kernel_ss_level<<<grid, block, 0, stream>>>(m_work[1].surf(), level, m_work[0].tex(), size, range, placesLevel);
    }
    kernel_ss_even<<<grid, block, 0, stream>>>(m_even.surf(), m_half.tex(), m_work[1].tex(), size, prm->smoothShades.luma);
    if (prm->smoothShades.luma) {
        kernel_ss_out_y<<<gridFull, block, 0, stream>>>(dstY.ptr[0], dstY.pitch[0], srcY.ptr[0], srcY.pitch[0], srcY.width, srcY.height, m_even.tex());
    } else if ((sts = copyPlaneAsync(&dstY, &srcY, stream)) != RGY_ERR_NONE) {
        return sts;
    }
    if (prm->smoothShades.chroma) {
        static const auto placesColour = smooth_shades_places_colour();
        kernel_ss_small<<<gridSmall, block, 0, stream>>>(m_small.surf(), m_even.tex(), size);
        kernel_ss_colour<true><<<grid, block, 0, stream>>>(colour, m_even.tex(), nullptr, m_small.tex(), size, range, placesColour);
        kernel_ss_small_colour<<<gridSmall, block, 0, stream>>>(m_small.surf(), m_even.tex(), colour, size);
        kernel_ss_colour<false><<<grid, block, 0, stream>>>(colour, m_even.tex(), colour, m_small.tex(), size, range, placesColour);
        kernel_ss_out_uv<<<grid, block, 0, stream>>>(dstU.ptr[0], dstU.pitch[0], dstV.ptr[0], dstV.pitch[0],
            srcU.ptr[0], srcU.pitch[0], srcV.ptr[0], srcV.pitch[0], size.width, size.height, colour, range);
    } else {
        if (   (sts = copyPlaneAsync(&dstU, &srcU, stream)) != RGY_ERR_NONE
            || (sts = copyPlaneAsync(&dstV, &srcV, stream)) != RGY_ERR_NONE) {
            return sts;
        }
    }
    return err_to_rgy(cudaGetLastError());
}

RGY_ERR NVEncFilterSmoothShades::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) {
    RGY_ERR sts = RGY_ERR_NONE;
    if (pInputFrame->ptr[0] == nullptr) {
        return sts;
    }

    *pOutputFrameNum = 1;
    if (ppOutputFrames[0] == nullptr) {
        auto pOutFrame = m_frameBuf[m_nFrameIdx].get();
        ppOutputFrames[0] = &pOutFrame->frame;
        m_nFrameIdx = (m_nFrameIdx + 1) % m_frameBuf.size();
    }
    ppOutputFrames[0]->picstruct = pInputFrame->picstruct;
    if (interlaced(*pInputFrame)) {
        return filter_as_interlaced_pair(pInputFrame, ppOutputFrames[0], stream);
    }
    const auto memcpyKind = getCudaMemcpyKind(pInputFrame->mem_type, ppOutputFrames[0]->mem_type);
    if (memcpyKind != cudaMemcpyDeviceToDevice) {
        AddMessage(RGY_LOG_ERROR, _T("only supported on device memory.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (m_param->frameOut.csp != m_param->frameIn.csp) {
        AddMessage(RGY_LOG_ERROR, _T("csp does not match.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    sts = procFrame(ppOutputFrames[0], pInputFrame, stream);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("error at smooth-shades(%s): %s.\n"),
            RGY_CSP_NAMES[pInputFrame->csp],
            get_err_mes(sts));
        return sts;
    }
    return sts;
}

void NVEncFilterSmoothShades::close() {
    m_mean.reset();
    m_slope.reset();
    m_level.reset();
    m_colour.reset();
    m_half.release();
    m_small.release();
    for (auto& image : m_work) image.release();
    m_even.release();
    m_halfWidth = 0;
    m_halfHeight = 0;
    m_frameBuf.clear();
}
