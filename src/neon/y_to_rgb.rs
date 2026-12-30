/*
 * Copyright (c) Radzivon Bartoshyk, 10/2024. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1.  Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2.  Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3.  Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::yuv_support::{CbCrInverseTransform, YuvChromaRange, YuvSourceChannels};
use std::arch::aarch64::*;

pub(crate) unsafe fn neon_y_to_rgb_row<const CN: u8, const ALPHA: bool, const LIMITED: bool>(
    y: &[u8],
    a: &[u8],
    dst: &mut [u8],
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    if y.len() < 16 {
        return crate::y_to_rgb::short_gray_row::<_, 16>(
            neon_y_to_rgb_row::<CN, ALPHA, LIMITED>,
            y,
            a,
            dst,
            range,
            t,
        );
    }
    let channels = YuvSourceChannels::from(CN).get_channels_count();
    let bias = vdupq_n_u8(range.bias_y as u8);
    let max = vdupq_n_u8(255);
    let scale = |l: uint8x16_t| {
        let hi = vreinterpretq_s16_u16(vshll_high_n_u8::<2>(l));
        let lo = vreinterpretq_s16_u16(vshll_n_u8::<2>(vget_low_u8(l)));
        (hi, lo)
    };
    let round = |v| vqrdmulhq_n_s16(v, t.y_coef as i16);
    let mut x = 0;
    while x + 32 <= y.len() {
        let l = super::utils::xvld1q_u8_x2(y.as_ptr().add(x));
        let (v, w) = if LIMITED {
            let x0 = vqsubq_u8(l.0, bias);
            let x1 = vqsubq_u8(l.1, bias);
            let (h0, l0) = scale(x0);
            let (h1, l1) = scale(x1);
            let h0 = round(h0);
            let l0 = round(l0);
            let h1 = round(h1);
            let l1 = round(l1);
            let h0 = vqmovun_s16(h0);
            let h1 = vqmovun_s16(h1);
            let l0 = vqmovun_s16(l0);
            let l1 = vqmovun_s16(l1);
            (vcombine_u8(l0, h0), vcombine_u8(l1, h1))
        } else {
            (l.0, l.1)
        };
        let (a0, a1) = if ALPHA {
            let pair = super::utils::xvld1q_u8_x2(a.as_ptr().add(x));
            (pair.0, pair.1)
        } else {
            (max, max)
        };
        let ptr = dst.as_mut_ptr().add(x * channels);
        super::utils::neon_store_rgb8::<CN>(ptr, v, v, v, a0);
        super::utils::neon_store_rgb8::<CN>(ptr.add(16 * channels), w, w, w, a1);
        x += 32;
    }
    while x < y.len() {
        // Repeat the final vector for partial blocks without reading padding.
        x = x.min(y.len() - 16);
        let mut v = vld1q_u8(y.as_ptr().add(x));
        if LIMITED {
            let (hi, lo) = scale(vqsubq_u8(v, bias));
            v = vqmovun_high_s16(vqmovun_s16(round(lo)), round(hi));
        }
        let alpha = if ALPHA {
            vld1q_u8(a.as_ptr().add(x))
        } else {
            max
        };
        let ptr = dst.as_mut_ptr().add(x * channels);
        super::utils::neon_store_rgb8::<CN>(ptr, v, v, v, alpha);
        x += 16;
    }
}
