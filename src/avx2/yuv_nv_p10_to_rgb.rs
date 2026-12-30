/*
 * Copyright (c) Radzivon Bartoshyk, 12/2026. All rights reserved.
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

use super::avx2_utils::{_mm256_store_interleave_rgb16_for_yuv, _mm_store_interleave_rgb_for_yuv};
use crate::yuv_support::{
    CbCrInverseTransform, YuvChromaRange, YuvChromaSubsampling, YuvSourceChannels,
};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

enum Output<'a> {
    Eight(&'a mut [u8]),
    Ten(&'a mut [u16]),
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn avx2_p10_to_rgb8<
    const DEST: u8,
    const SAMPLING: u8,
    const DEPTH: usize,
    const SHIFT: i32,
>(
    y: &[u16],
    uv: &[u16],
    dst: &mut [u8],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    convert::<DEST, SAMPLING, DEPTH, SHIFT>(y, uv, Output::Eight(dst), range, transform)
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn avx2_p10_to_rgb10<const DEST: u8, const SAMPLING: u8>(
    y: &[u16],
    uv: &[u16],
    dst: &mut [u16],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    convert::<DEST, SAMPLING, 10, 13>(y, uv, Output::Ten(dst), range, transform)
}

// P0xx, P2xx and P4xx have little-endian, MSB-aligned samples and UV order.
// Shift before subtracting so even nonzero padding bits are ignored.
#[inline(always)]
unsafe fn load<const DEPTH: usize>(ptr: *const u16, bias: __m256i) -> __m256i {
    _mm256_sub_epi16(
        super::avx2_utils::_mm256_from_msb_epi16::<DEPTH>(_mm256_loadu_si256(ptr.cast())),
        bias,
    )
}

#[inline(always)]
unsafe fn pair(a: i32, b: i32) -> __m256i {
    _mm256_set1_epi32((a & 0xffff) | (b << 16))
}

#[inline(always)]
unsafe fn channel<const SHIFT: i32>(
    y0: __m256i,
    y1: __m256i,
    uv0: __m256i,
    uv1: __m256i,
    coef: __m256i,
) -> __m256i {
    let a = _mm256_add_epi32(y0, _mm256_madd_epi16(uv0, coef));
    let b = _mm256_add_epi32(y1, _mm256_madd_epi16(uv1, coef));
    _mm256_packus_epi32(_mm256_srai_epi32::<SHIFT>(a), _mm256_srai_epi32::<SHIFT>(b))
}

#[inline(always)]
unsafe fn pixel_order(words: __m256i, halved: bool) -> __m256i {
    if halved {
        // PACK places four even pixels before the four odd pixels in each lane.
        #[rustfmt::skip]
        let order = _mm256_setr_epi8(
            0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15,
            0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15,
        );
        _mm256_shuffle_epi8(words, order)
    } else {
        words
    }
}

#[inline(always)]
unsafe fn store_bytes<const DEST: u8>(
    ptr: *mut u8,
    r: __m256i,
    g: __m256i,
    b: __m256i,
    halved: bool,
) {
    let format = YuvSourceChannels::from(DEST);
    if format.has_alpha() {
        let (r, b) = if format == YuvSourceChannels::Bgra {
            (b, r)
        } else {
            (r, b)
        };
        // Each lane holds eight red bytes followed by eight green bytes.
        // Zip the channels and restore even/odd pixel order in one shuffle.
        let order = if halved {
            _mm_setr_epi8(0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15)
        } else {
            _mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
        };
        let order = _mm256_broadcastsi128_si256(order);
        let rg = _mm256_shuffle_epi8(_mm256_packus_epi16(r, g), order);
        let ba = _mm256_shuffle_epi8(_mm256_packus_epi16(b, _mm256_set1_epi16(255)), order);
        let lo = _mm256_unpacklo_epi16(rg, ba);
        let hi = _mm256_unpackhi_epi16(rg, ba);
        _mm256_storeu_si256(ptr.cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
        _mm256_storeu_si256(
            ptr.add(32).cast(),
            _mm256_permute2x128_si256::<0x31>(lo, hi),
        );
    } else {
        let bytes = |x| {
            let x = _mm_packus_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
            // The permutation folds into the RGB store's byte shuffle.
            if halved {
                _mm_shuffle_epi8(
                    x,
                    _mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15),
                )
            } else {
                x
            }
        };
        _mm_store_interleave_rgb_for_yuv::<DEST>(
            ptr,
            bytes(r),
            bytes(g),
            bytes(b),
            _mm_set1_epi8(-1),
        );
    }
}

#[inline(always)]
unsafe fn convert<const DEST: u8, const SAMPLING: u8, const DEPTH: usize, const SHIFT: i32>(
    y: &[u16],
    uv: &[u16],
    mut dst: Output<'_>,
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    let mut cx = 0;
    let mut ux = 0;
    let halved = YuvChromaSubsampling::from(SAMPLING) != YuvChromaSubsampling::Yuv444;
    let channels = YuvSourceChannels::from(DEST).get_channels_count();
    let professional = SHIFT == 16 || SHIFT == 18;
    debug_assert!(t.fits_signed_words());
    let y_bias = _mm256_set1_epi16(range.bias_y as i16);
    let uv_bias = _mm256_set1_epi16(range.bias_uv as i16);
    let round = 1 << (SHIFT - 1);
    let r_coef = pair(0, t.cr_coef);
    let b_coef = pair(t.cb_coef, 0);
    let g_coef = pair(-t.g_coeff_2, -t.g_coeff_1);
    let uv_step = if halved { 1 } else { 2 };
    let end = y.len();
    loop {
        while cx + 16 <= y.len() {
            let luma = load::<DEPTH>(y.as_ptr().add(cx), y_bias);
            let ptr = uv.as_ptr().add(ux);
            let a = load::<DEPTH>(ptr, uv_bias);
            // Use the interleaved UV pairs directly as dot product inputs. For
            // subsampled chroma each result contributes to both pixels of a pair.
            let (y0, y1, uv0, uv1) = if halved {
                let bias = _mm256_set1_epi32(round);
                (
                    _mm256_add_epi32(_mm256_madd_epi16(luma, pair(t.y_coef, 0)), bias),
                    _mm256_add_epi32(_mm256_madd_epi16(luma, pair(0, t.y_coef)), bias),
                    a,
                    a,
                )
            } else {
                let b = load::<DEPTH>(ptr.add(16), uv_bias);
                // Split the rounding constant into factors that both fit signed words.
                let factor = _mm256_set1_epi16(1 << (SHIFT - 13));
                let coef = pair(t.y_coef, 1 << 12);
                (
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(luma, factor), coef),
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(luma, factor), coef),
                    _mm256_permute2x128_si256::<0x20>(a, b),
                    _mm256_permute2x128_si256::<0x31>(a, b),
                )
            };
            let r = channel::<SHIFT>(y0, y1, uv0, uv1, r_coef);
            let g = channel::<SHIFT>(y0, y1, uv0, uv1, g_coef);
            let (by0, by1) = if professional {
                let unit = pair(1 << 14, 0);
                (
                    _mm256_add_epi32(y0, _mm256_madd_epi16(uv0, unit)),
                    _mm256_add_epi32(y1, _mm256_madd_epi16(uv1, unit)),
                )
            } else {
                (y0, y1)
            };
            let b = channel::<SHIFT>(by0, by1, uv0, uv1, b_coef);
            match &mut dst {
                Output::Eight(out) => {
                    store_bytes::<DEST>(out.as_mut_ptr().add(cx * channels), r, g, b, halved)
                }
                Output::Ten(out) => {
                    let (r, g, b) = (
                        pixel_order(r, halved),
                        pixel_order(g, halved),
                        pixel_order(b, halved),
                    );
                    let max = _mm256_set1_epi16(1023);
                    _mm256_store_interleave_rgb16_for_yuv::<DEST>(
                        out.as_mut_ptr().add(cx * channels),
                        _mm256_min_epu16(r, max),
                        _mm256_min_epu16(g, max),
                        _mm256_min_epu16(b, max),
                        max,
                    );
                }
            }
            cx += 16;
            ux += 16 * uv_step;
        }
        // If there was a full block, overlap it to finish the row in SIMD.
        // For odd subsampled widths use a padded block to keep UV pairs aligned.
        if cx == 0 || cx >= end || (halved && end % 2 != 0) {
            break;
        }
        ux -= (cx + 16 - end) * uv_step;
        cx = end - 16;
    }
    if cx < end {
        use crate::yuv_nv_p16_to_rgb16::p_tail;
        match dst {
            Output::Eight(out) => p_tail::<16, _>(
                avx2_p10_to_rgb8::<DEST, SAMPLING, DEPTH, SHIFT>,
                &y[cx..],
                &uv[ux..],
                &mut out[cx * channels..],
                range,
                t,
            ),
            Output::Ten(out) => p_tail::<16, _>(
                avx2_p10_to_rgb10::<DEST, SAMPLING>,
                &y[cx..],
                &uv[ux..],
                &mut out[cx * channels..],
                range,
                t,
            ),
        }
    }
}
