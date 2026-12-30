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

use crate::sse::{
    _mm_expand8_hi_to_10, _mm_expand8_lo_to_10, _mm_store_interleave_half_rgb_for_yuv,
    _mm_store_interleave_rgb_for_yuv,
};
use crate::yuv_support::{CbCrInverseTransform, YuvChromaRange, YuvSourceChannels};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[target_feature(enable = "sse4.1")]
pub(crate) unsafe fn sse_y_to_rgba_row<const CN: u8, const ALPHA: bool>(
    y: &[u8],
    a: &[u8],
    dst: &mut [u8],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    if y.len() < 8 {
        return crate::y_to_rgb::short_gray_row::<_, 8>(
            sse_y_to_rgba_row::<CN, ALPHA>,
            y,
            a,
            dst,
            range,
            transform,
        );
    }
    let channels = YuvSourceChannels::from(CN).get_channels_count();
    let bias = _mm_set1_epi8(range.bias_y as i8);
    let coef = _mm_set1_epi16(transform.y_coef as i16);
    let opaque = _mm_set1_epi8(-1);
    let mut x = 0;
    while x + 16 <= y.len() {
        let v = _mm_subs_epu8(_mm_loadu_si128(y.as_ptr().add(x).cast()), bias);
        let hi = _mm_mulhrs_epi16(_mm_expand8_hi_to_10(v), coef);
        let lo = _mm_mulhrs_epi16(_mm_expand8_lo_to_10(v), coef);
        let gray = _mm_packus_epi16(lo, hi);
        let alpha = if ALPHA {
            _mm_loadu_si128(a.as_ptr().add(x).cast())
        } else {
            opaque
        };
        _mm_store_interleave_rgb_for_yuv::<CN>(
            dst.as_mut_ptr().add(x * channels),
            gray,
            gray,
            gray,
            alpha,
        );
        x += 16;
    }
    while x < y.len() {
        x = x.min(y.len() - 8);
        let v = _mm_subs_epu8(_mm_loadu_si64(y.as_ptr().add(x)), bias);
        let lo = _mm_mulhrs_epi16(_mm_expand8_lo_to_10(v), coef);
        let gray = _mm_packus_epi16(lo, _mm_setzero_si128());
        let alpha = if ALPHA {
            _mm_loadu_si64(a.as_ptr().add(x))
        } else {
            opaque
        };
        _mm_store_interleave_half_rgb_for_yuv::<CN>(
            dst.as_mut_ptr().add(x * channels),
            gray,
            gray,
            gray,
            alpha,
        );
        x += 8;
    }
}
