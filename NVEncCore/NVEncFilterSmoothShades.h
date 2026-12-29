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

#pragma once

#include "NVEncFilter.h"
#include "NVEncFilterParam.h"

class NVEncFilterParamSmoothShades : public NVEncFilterParam {
public:
    VppSmoothShades smoothShades;

    NVEncFilterParamSmoothShades() : smoothShades() {};
    virtual ~NVEncFilterParamSmoothShades() {};
    virtual tstring print() const override;
};

// 途中の画像。読み込みはtexture(線形補間)、書き込みはsurfaceで行う
// ushort4に固定小数点で保存し、読み込み時は0-1の実数になる
class SmoothShadesImage {
public:
    SmoothShadesImage() : m_array(nullptr), m_tex(0), m_surf(0) {};
    ~SmoothShadesImage() { release(); }
    RGY_ERR alloc(const int width, const int height);
    void release();
    cudaTextureObject_t tex() const { return m_tex; }
    cudaSurfaceObject_t surf() const { return m_surf; }
private:
    SmoothShadesImage(const SmoothShadesImage&) = delete;
    void operator=(const SmoothShadesImage&) = delete;
    cudaArray_t m_array;
    cudaTextureObject_t m_tex;
    cudaSurfaceObject_t m_surf;
};

class NVEncFilterSmoothShades : public NVEncFilter {
public:
    NVEncFilterSmoothShades();
    virtual ~NVEncFilterSmoothShades();
    // 現在のフレームだけを参照する
    virtual bool dependsOnHistory(const RGYParamVpp&) const override { return false; }
    virtual RGY_ERR init(shared_ptr<NVEncFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) override;
protected:
    virtual RGY_ERR run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, cudaStream_t stream) override;
    virtual void close() override;
private:
    RGY_ERR checkParam(const std::shared_ptr<NVEncFilterParamSmoothShades> prm);
    RGY_ERR allocBuf(const int width, const int height);
    RGY_ERR procFrame(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, cudaStream_t stream);

    int m_halfWidth;
    int m_halfHeight;
    std::unique_ptr<CUMemBuf> m_mean;    // 縦横半分の輝度 (float)
    std::unique_ptr<CUMemBuf> m_slope;   // 輝度の傾き (float4: x, y, 確かさ)
    std::unique_ptr<CUMemBuf> m_level;   // 輝度の補正量 (float2: 補正量, 確かさ)
    std::unique_ptr<CUMemBuf> m_colour;  // 色差 (float4: u, v, 確かさ)
    SmoothShadesImage m_half;    // 縦横半分の画像: 輝度, u, v
    SmoothShadesImage m_small;   // さらに1/4の画像: 輝度, u, v
    SmoothShadesImage m_work[2]; // 輝度の補正量を求める途中の画像
    SmoothShadesImage m_even;    // 補正後の輝度, u, v, 補正量
};
