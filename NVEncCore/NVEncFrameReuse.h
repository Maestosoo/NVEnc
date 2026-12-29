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

#include <memory>
#include "rgy_err.h"
#include "rgy_log.h"
#include "rgy_cuda_util.h"

// 直前と完全に同じフレームで、フィルタ処理済みの結果を再利用する (--vpp-reuse-repeats)
class NVEncFrameReuse {
public:
    NVEncFrameReuse(std::shared_ptr<RGYLog> log);
    ~NVEncFrameReuse();

    // frameが直前に渡されたフレームと1画素も違わず、処理済みの結果も保存されていれば same = true とする
    // 違う場合は、次回の比較のためにframeを保存する
    RGY_ERR check(bool& same, const RGYFrameInfo *frame, cudaStream_t stream);
    // 処理済みのフレームを保存する
    RGY_ERR store(const RGYFrameInfo *frame, cudaStream_t stream);
    // 保存した処理済みのフレームに、時刻などの情報をpropから設定して返す
    // writable = true の場合は、後段のフィルタが上書きしてもよいように、そのコピーを返す
    RGY_ERR load(RGYFrameInfo& frame, const RGYFrameInfo *prop, const bool writable, cudaStream_t stream);

    int64_t checked() const { return m_checked; }
    int64_t reused() const { return m_reused; }
private:
    RGY_ERR prepare(std::unique_ptr<CUFrameBuf>& buf, const RGYFrameInfo *frame);

    std::shared_ptr<RGYLog> m_log;
    std::unique_ptr<CUFrameBuf> m_input;    // 直前の入力フレーム
    std::unique_ptr<CUFrameBuf> m_finished; // その処理済みのフレーム
    std::unique_ptr<CUFrameBuf> m_work;     // 後段のフィルタが上書きするためのコピー
    std::unique_ptr<CUMemBufPair> m_differs;
    bool m_inputValid;
    bool m_finishedValid;
    int64_t m_checked;
    int64_t m_reused;
};
