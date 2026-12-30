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

pub(crate) unsafe fn neon_y_p16_to_rgba16_row<
    const CN: u8,
    const DEPTH: usize,
    const ALPHA: bool,
    const LIMITED: bool,
>(
    y: &[u16],
    a: &[u16],
    dst: &mut [u16],
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    if y.len() < 8 {
        return crate::y_to_rgb::short_gray_row::<_, 8>(
            neon_y_p16_to_rgba16_row::<CN, DEPTH, ALPHA, LIMITED>,
            y,
            a,
            dst,
            range,
            t,
        );
    }
    let channels = YuvSourceChannels::from(CN).get_channels_count();
    let bias = vdupq_n_u16(range.bias_y as u16);
    let max = vdupq_n_u16(((1u32 << DEPTH) - 1) as u16);
    let mut block = |x: usize| {
        let mut v = vld1q_u16(y.as_ptr().add(x));
        if LIMITED {
            let l = vqsubq_u16(v, bias);
            // Separate the integer part of the Q13 scale. Negating the
            // fractional multiplier preserves ties rounded down for YA.
            let frac = ((t.y_coef - 8192) * 4) as i16;
            let coeff = if ALPHA { -frac } else { frac };
            let centered = if DEPTH == 16 {
                veorq_u16(l, vdupq_n_u16(0x8000))
            } else {
                vminq_u16(l, max)
            };
            let mut adj = vqrdmulhq_n_s16(vreinterpretq_s16_u16(centered), coeff);
            if DEPTH == 16 {
                adj = vaddq_s16(adj, vdupq_n_s16(coeff));
            }
            let correction = if ALPHA { vnegq_s16(adj) } else { adj };
            v = vminq_u16(vqaddq_u16(l, vreinterpretq_u16_s16(correction)), max);
        }
        let alpha = if ALPHA {
            vld1q_u16(a.as_ptr().add(x))
        } else {
            max
        };
        let ptr = dst.as_mut_ptr().add(x * channels);
        super::utils::neon_store_rgb16::<CN>(ptr, v, v, v, alpha);
    };
    let mut x = 0;
    while x + 16 <= y.len() {
        block(x);
        block(x + 8);
        x += 16;
    }
    if x + 8 <= y.len() {
        block(x);
        x += 8;
    }
    if x < y.len() {
        // Recompute the overlapping pixels to stay within the active row.
        block(y.len() - 8);
    }
}
