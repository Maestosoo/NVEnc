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
//  DetailSharpen is an independent CUDA implementation of Didée's DetailSharpen algorithm.
//  Reference:
//    https://forum.doom9.org/showthread.php?t=163598
//    https://github.com/groucho86/G41Fun
// -----------------------------------------------------------------------------------------

#include <algorithm>
#include <map>
#include <vector>
#include <cmath>
#include "convert_csp.h"
#include "NVEncFilterDetailSharpen.h"
#include "rgy_prm.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)
#include "rgy_cuda_util_kernel.h"

static const int DETAILSHARPEN_BLOCK_X = 32;
static const int DETAILSHARPEN_BLOCK_Y = 8;

template<typename Type>
__device__ __inline__ float detailsharpen_read(const uint8_t *pSrc, const int pitch, int x, int y, const int width, const int height) {
    x = clamp(x, 0, width - 1);
    y = clamp(y, 0, height - 1);
    return (float)*(const Type *)(pSrc + y * pitch + x * sizeof(Type));
}

__device__ __inline__ float detailsharpen_median9(float v[9]) {
    #pragma unroll
    for (int i = 1; i < 9; i++) {
        const float key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            j--;
        }
        v[j + 1] = key;
    }
    return v[4];
}

template<typename Type, int mode>
__global__ void kernel_detailsharpen_blur(
    uint8_t *__restrict__ pDst, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < dstWidth && iy < dstHeight) {
        const float p00 = detailsharpen_read<Type>(pSrc, srcPitch, ix - 1, iy - 1, dstWidth, dstHeight);
        const float p01 = detailsharpen_read<Type>(pSrc, srcPitch, ix,     iy - 1, dstWidth, dstHeight);
        const float p02 = detailsharpen_read<Type>(pSrc, srcPitch, ix + 1, iy - 1, dstWidth, dstHeight);
        const float p10 = detailsharpen_read<Type>(pSrc, srcPitch, ix - 1, iy,     dstWidth, dstHeight);
        const float p11 = detailsharpen_read<Type>(pSrc, srcPitch, ix,     iy,     dstWidth, dstHeight);
        const float p12 = detailsharpen_read<Type>(pSrc, srcPitch, ix + 1, iy,     dstWidth, dstHeight);
        const float p20 = detailsharpen_read<Type>(pSrc, srcPitch, ix - 1, iy + 1, dstWidth, dstHeight);
        const float p21 = detailsharpen_read<Type>(pSrc, srcPitch, ix,     iy + 1, dstWidth, dstHeight);
        const float p22 = detailsharpen_read<Type>(pSrc, srcPitch, ix + 1, iy + 1, dstWidth, dstHeight);

        float blur = 0.0f;
        if (mode == 0) {
            blur = (p00 + p02 + p20 + p22 + 2.0f * (p01 + p10 + p12 + p21) + 4.0f * p11) * (1.0f / 16.0f);
        } else {
            blur = (p00 + p01 + p02 + p10 + p11 + p12 + p20 + p21 + p22) * (1.0f / 9.0f);
        }
        *(Type *)(pDst + iy * dstPitch + ix * sizeof(Type)) = (Type)(blur + 0.5f);
    }
}

// --- shapes=true ------------------------------------------------------------------------
// グレインを強調せず、ピントの合った線や輪郭だけを強調するため、2つの条件を掛ける
//   shape: 平滑化した輝度に傾きがある (グレインだけの場所は平滑化すると平らになる)
//   focus: さらに平滑化すると傾きが大きく減る (もともとぼけている輪郭の傾きはほとんど変わらない)
// 傾きは、黒から白までを255とした1画素あたりの変化で数える。focusは縦横半分のサイズで求める
static const int DETAILSHARPEN_SOFT_RADIUS  = 5;
static const int DETAILSHARPEN_SOFT_RADIUS2 = 4;
static const int DETAILSHARPEN_FOCUS_RADIUS = 5;

struct DetailSharpenWeights { float w[8]; };

static DetailSharpenWeights detailsharpen_gauss(const float sigma, const int radius) {
    DetailSharpenWeights g = { { 0.0f } };
    float sum = 0.0f;
    for (int i = 0; i <= radius; i++) {
        g.w[i] = expf(-0.5f * (float)(i * i) / (sigma * sigma));
        sum += (i == 0) ? g.w[i] : 2.0f * g.w[i];
    }
    for (int i = 0; i <= radius; i++) {
        g.w[i] /= sum;
    }
    return g;
}

__device__ __inline__ float detailsharpen_smoothstep(const float low, const float high, const float x) {
    const float t = clamp((x - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

template<typename T>
__device__ __inline__ T detailsharpen_at(const T *__restrict__ p, const int x, const int y, const int width, const int height) {
    return p[clamp(y, 0, height - 1) * width + clamp(x, 0, width - 1)];
}

// 傾き (Sobel / 8)
__device__ __inline__ float detailsharpen_slope(const float *__restrict__ p, const int x, const int y, const int width, const int height) {
    const float p00 = detailsharpen_at(p, x - 1, y - 1, width, height), p01 = detailsharpen_at(p, x, y - 1, width, height), p02 = detailsharpen_at(p, x + 1, y - 1, width, height);
    const float p10 = detailsharpen_at(p, x - 1, y,     width, height),                                                     p12 = detailsharpen_at(p, x + 1, y,     width, height);
    const float p20 = detailsharpen_at(p, x - 1, y + 1, width, height), p21 = detailsharpen_at(p, x, y + 1, width, height), p22 = detailsharpen_at(p, x + 1, y + 1, width, height);
    const float dx = (p02 + 2.0f * p12 + p22 - p00 - 2.0f * p10 - p20) * 0.125f;
    const float dy = (p20 + 2.0f * p21 + p22 - p00 - 2.0f * p01 - p02) * 0.125f;
    return sqrtf(dx * dx + dy * dy);
}

// 画素値を0-255に換算しながら横方向に平滑化
template<typename Type, int radius>
__global__ void kernel_detailsharpen_soft_read(float *__restrict__ pDst, const int width, const int height,
    const uint8_t *__restrict__ pSrc, const int srcPitch, const float black, const float scale, const DetailSharpenWeights g) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < width && iy < height) {
        float sum = g.w[0] * detailsharpen_read<Type>(pSrc, srcPitch, ix, iy, width, height);
        for (int i = 1; i <= radius; i++) {
            sum += g.w[i] * (detailsharpen_read<Type>(pSrc, srcPitch, ix - i, iy, width, height) + detailsharpen_read<Type>(pSrc, srcPitch, ix + i, iy, width, height));
        }
        pDst[iy * width + ix] = (sum - black) * scale;
    }
}

template<typename T, int radius, bool vertical>
__global__ void kernel_detailsharpen_soft(T *__restrict__ pDst, const T *__restrict__ pSrc, const int width, const int height, const DetailSharpenWeights g) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < width && iy < height) {
        T sum = detailsharpen_at(pSrc, ix, iy, width, height) * g.w[0];
        for (int i = 1; i <= radius; i++) {
            const int dx = vertical ? 0 : i, dy = vertical ? i : 0;
            sum += (detailsharpen_at(pSrc, ix - dx, iy - dy, width, height) + detailsharpen_at(pSrc, ix + dx, iy + dy, width, height)) * g.w[i];
        }
        pDst[iy * width + ix] = sum;
    }
}

__global__ void kernel_detailsharpen_half(float *__restrict__ pDst, const int dstWidth, const int dstHeight, const float *__restrict__ pSrc, const int srcWidth, const int srcHeight) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < dstWidth && iy < dstHeight) {
        const int x = ix * 2, y = iy * 2;
        pDst[iy * dstWidth + ix] = 0.25f * (detailsharpen_at(pSrc, x, y,     srcWidth, srcHeight) + detailsharpen_at(pSrc, x + 1, y,     srcWidth, srcHeight)
                                          + detailsharpen_at(pSrc, x, y + 1, srcWidth, srcHeight) + detailsharpen_at(pSrc, x + 1, y + 1, srcWidth, srcHeight));
    }
}

// x: そのままの傾きの2乗, y: さらに平滑化したあとの傾きの2乗
__global__ void kernel_detailsharpen_steep(float2 *__restrict__ pDst, const float *__restrict__ pOne, const float *__restrict__ pTwo, const int width, const int height) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < width && iy < height) {
        const float one = detailsharpen_slope(pOne, ix, iy, width, height);
        const float two = detailsharpen_slope(pTwo, ix, iy, width, height);
        pDst[iy * width + ix] = make_float2(one * one, two * two);
    }
}

__device__ __inline__ float detailsharpen_focus(const float2 v) {
    return sqrtf(v.x / fmaxf(v.y, 0.004f));
}

struct DetailSharpenShapes {
    const float *soft;   // nullptrならshapes=false
    const float2 *steep;
    int halfWidth, halfHeight;
    float shapeMin, shapeMax, focusMin, focusMax;
};

// この画素に、強調の何割を使用するか
__device__ __inline__ float detailsharpen_shapes(const DetailSharpenShapes &s, const int ix, const int iy, const int width, const int height) {
    const float shape = detailsharpen_smoothstep(s.shapeMin, s.shapeMax, detailsharpen_slope(s.soft, ix, iy, width, height));
    if (shape <= 0.0f) {
        return 0.0f;
    }
    const float x = (ix + 0.5f) * 0.5f - 0.5f, y = (iy + 0.5f) * 0.5f - 0.5f;
    const int x0 = (int)floorf(x), y0 = (int)floorf(y);
    const float fx = x - x0, fy = y - y0;
    const float f00 = detailsharpen_focus(detailsharpen_at(s.steep, x0,     y0,     s.halfWidth, s.halfHeight));
    const float f01 = detailsharpen_focus(detailsharpen_at(s.steep, x0 + 1, y0,     s.halfWidth, s.halfHeight));
    const float f10 = detailsharpen_focus(detailsharpen_at(s.steep, x0,     y0 + 1, s.halfWidth, s.halfHeight));
    const float f11 = detailsharpen_focus(detailsharpen_at(s.steep, x0 + 1, y0 + 1, s.halfWidth, s.halfHeight));
    const float focus = (f00 * (1.0f - fx) + f01 * fx) * (1.0f - fy) + (f10 * (1.0f - fx) + f11 * fx) * fy;
    return shape * detailsharpen_smoothstep(s.focusMin, s.focusMax, focus);
}
// ----------------------------------------------------------------------------------------

template<typename Type, int med>
__global__ void kernel_detailsharpen_apply(
    uint8_t *__restrict__ pDst, const int dstPitch, const int dstWidth, const int dstHeight,
    const uint8_t *__restrict__ pSrc, const int srcPitch,
    const uint8_t *__restrict__ pBlur, const int blurPitch,
    const float z, const float invPower, const float ldmp, const float strengthScaled, const float invI, const float maxv, const DetailSharpenShapes shapes) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < dstWidth && iy < dstHeight) {
        const float xv = detailsharpen_read<Type>(pSrc, srcPitch, ix, iy, dstWidth, dstHeight);
        float yv = 0.0f;
        if (med) {
            float v[9];
            v[0] = detailsharpen_read<Type>(pBlur, blurPitch, ix - 1, iy - 1, dstWidth, dstHeight);
            v[1] = detailsharpen_read<Type>(pBlur, blurPitch, ix,     iy - 1, dstWidth, dstHeight);
            v[2] = detailsharpen_read<Type>(pBlur, blurPitch, ix + 1, iy - 1, dstWidth, dstHeight);
            v[3] = detailsharpen_read<Type>(pBlur, blurPitch, ix - 1, iy,     dstWidth, dstHeight);
            v[4] = detailsharpen_read<Type>(pBlur, blurPitch, ix,     iy,     dstWidth, dstHeight);
            v[5] = detailsharpen_read<Type>(pBlur, blurPitch, ix + 1, iy,     dstWidth, dstHeight);
            v[6] = detailsharpen_read<Type>(pBlur, blurPitch, ix - 1, iy + 1, dstWidth, dstHeight);
            v[7] = detailsharpen_read<Type>(pBlur, blurPitch, ix,     iy + 1, dstWidth, dstHeight);
            v[8] = detailsharpen_read<Type>(pBlur, blurPitch, ix + 1, iy + 1, dstWidth, dstHeight);
            yv = detailsharpen_median9(v);
        } else {
            yv = detailsharpen_read<Type>(pBlur, blurPitch, ix, iy, dstWidth, dstHeight);
        }

        float out = xv;
        if (xv != yv) {
            const float diff = (xv - yv) * invI;
            const float absd = fabsf(diff);
            const float amp = __powf(absd / z, invPower);
            const float share = (shapes.soft) ? detailsharpen_shapes(shapes, ix, iy, dstWidth, dstHeight) : 1.0f;
            out = xv + share * strengthScaled * amp * diff / (absd + ldmp);
        }
        *(Type *)(pDst + iy * dstPitch + ix * sizeof(Type)) = (Type)(clamp(out, 0.0f, maxv) + 0.5f);
    }
}

template<typename Type, int mode>
static RGY_ERR detailsharpen_blur_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    dim3 blockSize(DETAILSHARPEN_BLOCK_X, DETAILSHARPEN_BLOCK_Y);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));

    kernel_detailsharpen_blur<Type, mode><<<gridSize, blockSize, 0, stream>>>(
        (uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
        (const uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0]);
    auto cudaerr = cudaGetLastError();
    if (cudaerr != cudaSuccess) {
        return err_to_rgy(cudaerr);
    }
    return RGY_ERR_NONE;
}

template<typename Type, int med>
static RGY_ERR detailsharpen_apply_plane(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const RGYFrameInfo *pBlurFrame,
    const int bitDepth, const float z, const float sstr, const float power, const float ldmp, const DetailSharpenShapes& shapes, cudaStream_t stream) {
    dim3 blockSize(DETAILSHARPEN_BLOCK_X, DETAILSHARPEN_BLOCK_Y);
    dim3 gridSize(divCeil(pOutputFrame->width, blockSize.x), divCeil(pOutputFrame->height, blockSize.y));

    const int shift = clamp(bitDepth, 8, 16) - 8;
    const float i = (float)(1 << shift);
    const float invI = 1.0f / i;
    const float maxv = (float)((1 << clamp(bitDepth, 8, 16)) - 1);
    kernel_detailsharpen_apply<Type, med><<<gridSize, blockSize, 0, stream>>>(
        (uint8_t *)pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
        (const uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0],
        (const uint8_t *)pBlurFrame->ptr[0], pBlurFrame->pitch[0],
        z, 1.0f / power, ldmp, sstr * z * i, invI, maxv, shapes);
    auto cudaerr = cudaGetLastError();
    if (cudaerr != cudaSuccess) {
        return err_to_rgy(cudaerr);
    }
    return RGY_ERR_NONE;
}

struct DetailSharpenBuf {
    float *soft[2];
    float *softHalf[3];
    float2 *steep[2];
};

// shapes=trueの条件を求める
template<typename Type>
static RGY_ERR detailsharpen_find_shapes(const DetailSharpenBuf& buf, const RGYFrameInfo *pInputFrame, const int bitDepth, cudaStream_t stream) {
    const int width = pInputFrame->width, height = pInputFrame->height;
    const int halfWidth = divCeil(width, 2), halfHeight = divCeil(height, 2);
    const dim3 blockSize(DETAILSHARPEN_BLOCK_X, DETAILSHARPEN_BLOCK_Y);
    const dim3 grid(divCeil(width, blockSize.x), divCeil(height, blockSize.y));
    const dim3 gridHalf(divCeil(halfWidth, blockSize.x), divCeil(halfHeight, blockSize.y));
    const float step = (float)(1 << (clamp(bitDepth, 8, 16) - 8));
    const auto g1 = detailsharpen_gauss(1.5f, DETAILSHARPEN_SOFT_RADIUS);
    const auto g2 = detailsharpen_gauss(1.3f, DETAILSHARPEN_SOFT_RADIUS2);
    const auto g3 = detailsharpen_gauss(1.5f, DETAILSHARPEN_FOCUS_RADIUS);
    kernel_detailsharpen_soft_read<Type, DETAILSHARPEN_SOFT_RADIUS><<<grid, blockSize, 0, stream>>>(buf.soft[1], width, height,
        (const uint8_t *)pInputFrame->ptr[0], pInputFrame->pitch[0], 16.0f * step, 255.0f / (219.0f * step), g1);
    kernel_detailsharpen_soft<float, DETAILSHARPEN_SOFT_RADIUS, true><<<grid, blockSize, 0, stream>>>(buf.soft[0], buf.soft[1], width, height, g1);
    kernel_detailsharpen_half<<<gridHalf, blockSize, 0, stream>>>(buf.softHalf[0], halfWidth, halfHeight, buf.soft[0], width, height);
    kernel_detailsharpen_soft<float, DETAILSHARPEN_SOFT_RADIUS2, false><<<gridHalf, blockSize, 0, stream>>>(buf.softHalf[2], buf.softHalf[0], halfWidth, halfHeight, g2);
    kernel_detailsharpen_soft<float, DETAILSHARPEN_SOFT_RADIUS2, true><<<gridHalf, blockSize, 0, stream>>>(buf.softHalf[1], buf.softHalf[2], halfWidth, halfHeight, g2);
    kernel_detailsharpen_steep<<<gridHalf, blockSize, 0, stream>>>(buf.steep[0], buf.softHalf[0], buf.softHalf[1], halfWidth, halfHeight);
    kernel_detailsharpen_soft<float2, DETAILSHARPEN_FOCUS_RADIUS, false><<<gridHalf, blockSize, 0, stream>>>(buf.steep[1], buf.steep[0], halfWidth, halfHeight, g3);
    kernel_detailsharpen_soft<float2, DETAILSHARPEN_FOCUS_RADIUS, true><<<gridHalf, blockSize, 0, stream>>>(buf.steep[0], buf.steep[1], halfWidth, halfHeight, g3);
    return err_to_rgy(cudaGetLastError());
}

template<typename Type>
static RGY_ERR detailsharpen_plane(RGYFrameInfo *pOutputFrame, RGYFrameInfo *pBlurFrame, const RGYFrameInfo *pInputFrame,
    const int bitDepth, const VppDetailSharpen& prm, const DetailSharpenBuf& buf, cudaStream_t stream) {
    RGY_ERR err = RGY_ERR_NONE;
    if (prm.mode == 0) {
        err = detailsharpen_blur_plane<Type, 0>(pBlurFrame, pInputFrame, stream);
    } else {
        err = detailsharpen_blur_plane<Type, 1>(pBlurFrame, pInputFrame, stream);
    }
    if (err != RGY_ERR_NONE) {
        return err;
    }
    DetailSharpenShapes shapes = { nullptr, nullptr, 0, 0, 0.0f, 1.0f, 0.0f, 1.0f };
    if (prm.shapes) {
        err = detailsharpen_find_shapes<Type>(buf, pInputFrame, bitDepth, stream);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        shapes = { buf.soft[0], buf.steep[0], divCeil(pInputFrame->width, 2), divCeil(pInputFrame->height, 2),
            prm.shapeMin, prm.shapeMax, prm.focusMin, prm.focusMax };
    }
    return prm.med
        ? detailsharpen_apply_plane<Type, 1>(pOutputFrame, pInputFrame, pBlurFrame, bitDepth, prm.z, prm.sstr, prm.power, prm.ldmp, shapes, stream)
        : detailsharpen_apply_plane<Type, 0>(pOutputFrame, pInputFrame, pBlurFrame, bitDepth, prm.z, prm.sstr, prm.power, prm.ldmp, shapes, stream);
}

NVEncFilterDetailSharpen::NVEncFilterDetailSharpen() : m_blur() {
    m_name = _T("detailsharpen");
}

NVEncFilterDetailSharpen::~NVEncFilterDetailSharpen() {
    close();
}

RGY_ERR NVEncFilterDetailSharpen::checkParam(const std::shared_ptr<NVEncFilterParamDetailSharpen> prm) {
    if (prm->frameOut.height <= 0 || prm->frameOut.width <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (RGY_CSP_CHROMA_FORMAT[prm->frameOut.csp] == RGY_CHROMAFMT_RGB) {
        AddMessage(RGY_LOG_ERROR, _T("detailsharpen is not supported on RGB csp %s.\n"), RGY_CSP_NAMES[prm->frameOut.csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->detailsharpen.z < 0.001f || 64.0f < prm->detailsharpen.z) {
        prm->detailsharpen.z = clamp(prm->detailsharpen.z, 0.001f, 64.0f);
        AddMessage(RGY_LOG_WARN, _T("z should be in range of %.3f - %.1f.\n"), 0.001f, 64.0f);
    }
    if (prm->detailsharpen.sstr < 0.0f || 16.0f < prm->detailsharpen.sstr) {
        prm->detailsharpen.sstr = clamp(prm->detailsharpen.sstr, 0.0f, 16.0f);
        AddMessage(RGY_LOG_WARN, _T("sstr should be in range of %.1f - %.1f.\n"), 0.0f, 16.0f);
    }
    if (prm->detailsharpen.power < 1.0f || 16.0f < prm->detailsharpen.power) {
        prm->detailsharpen.power = clamp(prm->detailsharpen.power, 1.0f, 16.0f);
        AddMessage(RGY_LOG_WARN, _T("power should be in range of %.1f - %.1f.\n"), 1.0f, 16.0f);
    }
    if (prm->detailsharpen.ldmp < 0.0f || 1000.0f < prm->detailsharpen.ldmp) {
        prm->detailsharpen.ldmp = clamp(prm->detailsharpen.ldmp, 0.0f, 1000.0f);
        AddMessage(RGY_LOG_WARN, _T("ldmp should be in range of %.1f - %.1f.\n"), 0.0f, 1000.0f);
    }
    if (prm->detailsharpen.mode < 0 || 1 < prm->detailsharpen.mode) {
        AddMessage(RGY_LOG_ERROR, _T("mode should be 0 or 1.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->detailsharpen.shapes
        && (prm->detailsharpen.shapeMin >= prm->detailsharpen.shapeMax || prm->detailsharpen.focusMin >= prm->detailsharpen.focusMax)) {
        AddMessage(RGY_LOG_ERROR, _T("shape_min and focus_min should be smaller than shape_max and focus_max.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterDetailSharpen::allocShapesBuf(const int width, const int height) {
    const size_t full = (size_t)width * height, half = (size_t)divCeil(width, 2) * divCeil(height, 2);
    const std::vector<std::pair<std::unique_ptr<CUMemBuf> *, size_t>> buffers = {
        { &m_soft[0], full * sizeof(float) }, { &m_soft[1], full * sizeof(float) },
        { &m_softHalf[0], half * sizeof(float) }, { &m_softHalf[1], half * sizeof(float) }, { &m_softHalf[2], half * sizeof(float) },
        { &m_steep[0], half * sizeof(float2) }, { &m_steep[1], half * sizeof(float2) }
    };
    for (auto& buf : buffers) {
        if (*buf.first && (*buf.first)->nSize == buf.second) {
            continue;
        }
        *buf.first = std::make_unique<CUMemBuf>(buf.second);
        auto sts = (*buf.first)->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate buffer for shapes: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterDetailSharpen::init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    RGY_ERR sts = RGY_ERR_NONE;
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamDetailSharpen>(pParam);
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

    auto planeY = getPlane(&prm->frameOut, RGY_PLANE_Y);
    const auto blurCsp = (RGY_CSP_BIT_DEPTH[prm->frameOut.csp] > 8) ? RGY_CSP_Y16 : RGY_CSP_Y8;
    if (!m_blur || m_blur->frame.width != planeY.width || m_blur->frame.height != planeY.height || m_blur->frame.csp != blurCsp) {
        m_blur = std::make_unique<CUFrameBuf>(planeY.width, planeY.height, blurCsp);
        m_blur->releasePtr();
        sts = m_blur->alloc();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate blur buffer: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    if (prm->detailsharpen.shapes) {
        if ((sts = allocShapesBuf(planeY.width, planeY.height)) != RGY_ERR_NONE) {
            return sts;
        }
    }

    setFilterInfo(pParam->print());
    m_param = prm;
    return sts;
}

tstring NVEncFilterParamDetailSharpen::print() const {
    return detailsharpen.print();
}

RGY_ERR NVEncFilterDetailSharpen::procFrame(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamDetailSharpen>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }

    const auto planeInputY = getPlane(pInputFrame, RGY_PLANE_Y);
    auto planeOutputY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeBlurY = getPlane(&m_blur->frame, RGY_PLANE_Y);
    const auto bitDepth = pInputFrame->bitdepth > 0 ? pInputFrame->bitdepth : RGY_CSP_BIT_DEPTH[pInputFrame->csp];

    static const std::map<RGY_DATA_TYPE, decltype(detailsharpen_plane<uint8_t>)*> detailsharpen_list = {
        { RGY_DATA_TYPE_U8,  detailsharpen_plane<uint8_t> },
        { RGY_DATA_TYPE_U16, detailsharpen_plane<uint16_t> }
    };
    if (detailsharpen_list.count(RGY_CSP_DATA_TYPE[pInputFrame->csp]) == 0) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp %s.\n"), RGY_CSP_NAMES[pInputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }

    DetailSharpenBuf buf = { 0 };
    if (prm->detailsharpen.shapes) {
        auto sts = allocShapesBuf(planeInputY.width, planeInputY.height); // interlaceの場合など、サイズが変わる場合のみ再確保される
        if (sts != RGY_ERR_NONE) return sts;
        for (int i = 0; i < _countof(buf.soft);     i++) buf.soft[i]     = (float  *)m_soft[i]->ptr;
        for (int i = 0; i < _countof(buf.softHalf); i++) buf.softHalf[i] = (float  *)m_softHalf[i]->ptr;
        for (int i = 0; i < _countof(buf.steep);    i++) buf.steep[i]    = (float2 *)m_steep[i]->ptr;
    }
    auto err = detailsharpen_list.at(RGY_CSP_DATA_TYPE[pInputFrame->csp])(&planeOutputY, &planeBlurY, &planeInputY, bitDepth, prm->detailsharpen, buf, stream);
    if (err != RGY_ERR_NONE) return err;

    const int copyPlanes = std::min<int>(RGY_CSP_PLANES[pInputFrame->csp], RGY_CSP_PLANES[rgy_csp_no_alpha(pInputFrame->csp)]);
    for (int iplane = 1; iplane < copyPlanes; iplane++) {
        const auto plane = (RGY_PLANE)iplane;
        const auto planeInput = getPlane(pInputFrame, plane);
        auto planeOutput = getPlane(pOutputFrame, plane);
        err = copyPlaneAsync(&planeOutput, &planeInput, stream);
        if (err != RGY_ERR_NONE) return err;
    }
    err = copyPlaneAlphaAsync(pOutputFrame, pInputFrame, stream);
    if (err != RGY_ERR_NONE) return err;

    auto cudaerr = cudaGetLastError();
    if (cudaerr != cudaSuccess) {
        return err_to_rgy(cudaerr);
    }
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterDetailSharpen::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) {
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
        AddMessage(RGY_LOG_ERROR, _T("error at detailsharpen(%s): %s.\n"),
            RGY_CSP_NAMES[pInputFrame->csp],
            get_err_mes(sts));
        return sts;
    }
    return sts;
}

void NVEncFilterDetailSharpen::close() {
    m_blur.reset();
    for (auto& buf : m_soft) buf.reset();
    for (auto& buf : m_softHalf) buf.reset();
    for (auto& buf : m_steep) buf.reset();
    m_frameBuf.clear();
}
