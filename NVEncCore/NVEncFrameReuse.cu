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

#include "rgy_util.h"
#include "convert_csp.h"
#include "NVEncFrameReuse.h"
#pragma warning (push)
#pragma warning (disable: 4819)
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#pragma warning (pop)

static const int FRAME_REUSE_BLOCK_X = 64;
static const int FRAME_REUSE_BLOCK_Y = 4;

// 4byteずつ比較し、1か所でも違えば *pDiffers = 1 とする
__global__ void kernel_frame_differs(int *__restrict__ pDiffers, const uint8_t *__restrict__ pA, const int pitchA,
    const uint8_t *__restrict__ pB, const int pitchB, const int widthBytes, const int height) {
    const int ix = (blockIdx.x * blockDim.x + threadIdx.x) * (int)sizeof(uint32_t);
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix < widthBytes && iy < height) {
        const uint32_t a = *(const uint32_t *)(pA + iy * pitchA + ix);
        const uint32_t b = *(const uint32_t *)(pB + iy * pitchB + ix);
        const int rest = widthBytes - ix; // 右端で、画像の外側を比較しないように
        const uint32_t mask = (rest >= (int)sizeof(uint32_t)) ? 0xFFFFFFFFu : ((1u << (rest * 8)) - 1u);
        if ((a ^ b) & mask) {
            *pDiffers = 1;
        }
    }
}

NVEncFrameReuse::NVEncFrameReuse(std::shared_ptr<RGYLog> log) :
    m_log(log), m_input(), m_finished(), m_work(), m_differs(), m_inputValid(false), m_finishedValid(false), m_checked(0), m_reused(0) {
}

NVEncFrameReuse::~NVEncFrameReuse() {
}

RGY_ERR NVEncFrameReuse::prepare(std::unique_ptr<CUFrameBuf>& buf, const RGYFrameInfo *frame) {
    if (buf && !cmpFrameInfoCspResolution(&buf->frame, frame)) {
        return RGY_ERR_NONE;
    }
    buf = std::make_unique<CUFrameBuf>(frame->width, frame->height, frame->csp);
    buf->releasePtr();
    buf->frame.bitdepth = frame->bitdepth;
    auto sts = buf->alloc();
    if (sts != RGY_ERR_NONE) {
        m_log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("reuse-repeats: failed to allocate frame: %s.\n"), get_err_mes(sts));
        buf.reset();
    }
    return sts;
}

RGY_ERR NVEncFrameReuse::check(bool& same, const RGYFrameInfo *frame, cudaStream_t stream) {
    same = false;
    m_checked++;
    if (!m_differs) {
        m_differs = std::make_unique<CUMemBufPair>(sizeof(int));
        auto sts = m_differs->alloc();
        if (sts != RGY_ERR_NONE) {
            m_log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("reuse-repeats: failed to allocate buffer: %s.\n"), get_err_mes(sts));
            m_differs.reset();
            return sts;
        }
    }
    if (m_inputValid && m_finishedValid && !cmpFrameInfoCspResolution(&m_input->frame, frame) && m_input->frame.picstruct == frame->picstruct) {
        auto err = cudaMemsetAsync(m_differs->ptrDevice, 0, m_differs->nSize, stream);
        if (err != cudaSuccess) {
            return err_to_rgy(err);
        }
        for (int iplane = 0; iplane < RGY_CSP_PLANES[frame->csp]; iplane++) {
            const auto planeA = getPlane(frame, (RGY_PLANE)iplane);
            const auto planeB = getPlane(&m_input->frame, (RGY_PLANE)iplane);
            const int widthBytes = planeA.width * bytesPerPix(planeA.csp);
            const dim3 block(FRAME_REUSE_BLOCK_X, FRAME_REUSE_BLOCK_Y);
            const dim3 grid(divCeil(divCeil(widthBytes, (int)sizeof(uint32_t)), block.x), divCeil(planeA.height, block.y));
            kernel_frame_differs<<<grid, block, 0, stream>>>((int *)m_differs->ptrDevice,
                planeA.ptr[0], planeA.pitch[0], planeB.ptr[0], planeB.pitch[0], widthBytes, planeA.height);
        }
        auto sts = err_to_rgy(cudaGetLastError());
        if (sts == RGY_ERR_NONE) sts = m_differs->copyDtoHAsync(stream);
        if (sts == RGY_ERR_NONE) sts = err_to_rgy(cudaStreamSynchronize(stream));
        if (sts != RGY_ERR_NONE) {
            m_log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("reuse-repeats: failed to compare frames: %s.\n"), get_err_mes(sts));
            return sts;
        }
        if (*(const int *)m_differs->ptrHost == 0) {
            same = true;
            m_reused++;
            return RGY_ERR_NONE;
        }
    }
    m_inputValid = false;
    m_finishedValid = false;
    auto sts = prepare(m_input, frame);
    if (sts == RGY_ERR_NONE) sts = copyFrameAsync(&m_input->frame, frame, stream);
    if (sts != RGY_ERR_NONE) {
        m_log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("reuse-repeats: failed to keep frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    m_input->frame.picstruct = frame->picstruct;
    m_inputValid = true;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFrameReuse::store(const RGYFrameInfo *frame, cudaStream_t stream) {
    m_finishedValid = false;
    auto sts = prepare(m_finished, frame);
    if (sts == RGY_ERR_NONE) sts = copyFrameAsync(&m_finished->frame, frame, stream);
    if (sts != RGY_ERR_NONE) {
        m_log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("reuse-repeats: failed to keep the finished frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    m_finishedValid = true;
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFrameReuse::load(RGYFrameInfo& frame, const RGYFrameInfo *prop, const bool writable, cudaStream_t stream) {
    if (!m_finishedValid) {
        return RGY_ERR_NOT_FOUND;
    }
    if (writable) {
        auto sts = prepare(m_work, &m_finished->frame);
        if (sts == RGY_ERR_NONE) sts = copyFrameAsync(&m_work->frame, &m_finished->frame, stream);
        if (sts != RGY_ERR_NONE) {
            m_log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("reuse-repeats: failed to copy the finished frame: %s.\n"), get_err_mes(sts));
            return sts;
        }
        frame = m_work->frame;
    } else {
        frame = m_finished->frame;
    }
    copyFramePropWithoutRes(&frame, prop);
    return RGY_ERR_NONE;
}
