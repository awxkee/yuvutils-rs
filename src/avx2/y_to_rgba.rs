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
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// Each 32-byte input produces three 32-byte RGB stores. PSHUFB addresses
// one 16-byte lane at a time. Keep both bytes of a 16-bit sample together.
const fn rgb_mask(size: usize, offset: usize) -> [u8; 32] {
    let mut mask = [0; 32];
    let mut i = 0;
    while i < 32 {
        let pos = offset + i;
        mask[i] = ((pos / (3 * size) * size + pos % size) % 16) as u8;
        i += 1;
    }
    mask
}

#[inline(always)]
unsafe fn store_gray<const SIZE: usize>(dst: *mut u8, y: __m256i, a: __m256i, rgba: bool) {
    if !rgba {
        let lo = _mm256_permute2x128_si256::<0x00>(y, y);
        let hi = _mm256_permute2x128_si256::<0x11>(y, y);
        let s0 = _mm256_shuffle_epi8(
            lo,
            _mm256_loadu_si256(const { rgb_mask(SIZE, 0) }.as_ptr().cast()),
        );
        let s1 = _mm256_shuffle_epi8(
            y,
            _mm256_loadu_si256(const { rgb_mask(SIZE, 32) }.as_ptr().cast()),
        );
        let s2 = _mm256_shuffle_epi8(
            hi,
            _mm256_loadu_si256(const { rgb_mask(SIZE, 64) }.as_ptr().cast()),
        );
        _mm256_storeu_si256(dst.cast(), s0);
        _mm256_storeu_si256(dst.add(32).cast(), s1);
        _mm256_storeu_si256(dst.add(64).cast(), s2);
    } else {
        // Put adjacent groups of four bytes in different lanes before
        // unpacking. This avoids a cross-lane permutation on each store.
        let order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        let y = _mm256_permutevar8x32_epi32(y, order);
        let a = _mm256_permutevar8x32_epi32(a, order);
        let (p0, p1, p2, p3) = if SIZE == 1 {
            let x = _mm256_unpacklo_epi8(y, y);
            let z = _mm256_unpacklo_epi8(y, a);
            let h = _mm256_unpackhi_epi8(y, y);
            let k = _mm256_unpackhi_epi8(y, a);
            (
                _mm256_unpacklo_epi16(x, z),
                _mm256_unpackhi_epi16(x, z),
                _mm256_unpacklo_epi16(h, k),
                _mm256_unpackhi_epi16(h, k),
            )
        } else {
            let x = _mm256_unpacklo_epi16(y, y);
            let z = _mm256_unpacklo_epi16(y, a);
            let h = _mm256_unpackhi_epi16(y, y);
            let k = _mm256_unpackhi_epi16(y, a);
            (
                _mm256_unpacklo_epi32(x, z),
                _mm256_unpackhi_epi32(x, z),
                _mm256_unpacklo_epi32(h, k),
                _mm256_unpackhi_epi32(h, k),
            )
        };
        _mm256_storeu_si256(dst.cast(), p0);
        _mm256_storeu_si256(dst.add(32).cast(), p1);
        _mm256_storeu_si256(dst.add(64).cast(), p2);
        _mm256_storeu_si256(dst.add(96).cast(), p3);
    }
}

#[inline(always)]
unsafe fn gray8_block<const CN: u8, const ALPHA: bool, const LIMITED: bool>(
    y: *const u8,
    a: *const u8,
    dst: *mut u8,
    bias: __m256i,
    frac: __m256i,
) {
    let channels = YuvSourceChannels::from(CN).get_channels_count();
    let mut v = _mm256_loadu_si256(y.cast());
    if LIMITED {
        let l = _mm256_subs_epu8(v, bias);
        let lo = _mm256_unpacklo_epi8(l, _mm256_setzero_si256());
        let hi = _mm256_unpackhi_epi8(l, _mm256_setzero_si256());
        let adj = _mm256_packus_epi16(_mm256_mulhrs_epi16(lo, frac), _mm256_mulhrs_epi16(hi, frac));
        v = _mm256_adds_epu8(l, adj);
    }
    let alpha = if ALPHA {
        _mm256_loadu_si256(a.cast())
    } else {
        _mm256_set1_epi8(-1)
    };
    store_gray::<1>(dst, v, alpha, channels == 4);
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn avx2_y_to_rgba_row<const CN: u8, const ALPHA: bool, const LIMITED: bool>(
    y: &[u8],
    a: &[u8],
    dst: &mut [u8],
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    if y.len() < 32 {
        return crate::y_to_rgb::short_gray_row::<_, 32>(
            avx2_y_to_rgba_row::<CN, ALPHA, LIMITED>,
            y,
            a,
            dst,
            range,
            t,
        );
    }
    let channels = YuvSourceChannels::from(CN).get_channels_count();
    let bias = _mm256_set1_epi8(range.bias_y as i8);
    // The multiplier is 1 + a small fractional correction. Scale just
    // the correction and add it to the original bytes with saturation.
    let frac = _mm256_set1_epi16(((t.y_coef - 8192) * 4) as i16);
    let mut x = 0;
    while x + 64 <= y.len() {
        for _ in 0..2 {
            gray8_block::<CN, ALPHA, LIMITED>(
                y.as_ptr().add(x),
                a.as_ptr().wrapping_add(x),
                dst.as_mut_ptr().add(x * channels),
                bias,
                frac,
            );
            x += 32;
        }
    }
    // Only overlap a complete block if there is enough data in this row.
    while x < y.len() {
        x = x.min(y.len() - 32);
        gray8_block::<CN, ALPHA, LIMITED>(
            y.as_ptr().add(x),
            a.as_ptr().wrapping_add(x),
            dst.as_mut_ptr().add(x * channels),
            bias,
            frac,
        );
        x += 32;
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn avx2_y_to_rgba16_row<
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
    if y.len() < 16 {
        return crate::y_to_rgb::short_gray_row::<_, 16>(
            avx2_y_to_rgba16_row::<CN, DEPTH, ALPHA, LIMITED>,
            y,
            a,
            dst,
            range,
            t,
        );
    }
    let channels = YuvSourceChannels::from(CN).get_channels_count();
    let bias = _mm256_set1_epi16(range.bias_y as i16);
    let max = _mm256_set1_epi16(((1u32 << DEPTH) - 1) as i16);
    // Split the scale into 1 + fraction. Negating the fractional Q15
    // multiplier before rounding gives the scalar Q13 bias of 4095.
    let frac = _mm256_set1_epi16(((t.y_coef - 8192) * 4) as i16);
    let neg = _mm256_sub_epi16(_mm256_setzero_si256(), frac);
    let mut x = 0;
    loop {
        while x + 16 <= y.len() {
            let mut v = _mm256_loadu_si256(y.as_ptr().add(x).cast());
            if LIMITED {
                let l = _mm256_subs_epu16(v, bias);
                if DEPTH == 16 {
                    // Center unsigned luma for the signed multiply and restore
                    // the corresponding offset before the saturating add.
                    let centered = _mm256_xor_si256(l, _mm256_set1_epi16(i16::MIN));
                    let adj = _mm256_sub_epi16(frac, _mm256_mulhrs_epi16(centered, neg));
                    v = _mm256_adds_epu16(l, adj);
                } else {
                    let l = _mm256_min_epu16(l, max);
                    let adj = _mm256_mulhrs_epi16(l, neg);
                    v = _mm256_min_epu16(_mm256_sub_epi16(l, adj), max);
                }
            }
            let alpha = if ALPHA {
                _mm256_loadu_si256(a.as_ptr().add(x).cast())
            } else {
                max
            };
            store_gray::<2>(
                dst.as_mut_ptr().add(x * channels).cast(),
                v,
                alpha,
                channels == 4,
            );
            x += 16;
        }
        // For a partial block, repeat the last complete vector ending at
        // the row boundary.
        if x == y.len() {
            break;
        }
        x = y.len() - 16;
    }
}
