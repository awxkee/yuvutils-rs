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

use super::avx2_utils::{
    _mm256_expand_bp_by2, _mm256_from_msb_epi16, _mm256_store_interleave_rgb16_for_yuv,
};
use crate::yuv_support::{
    CbCrInverseTransform, YuvBytesPacking, YuvChromaRange, YuvChromaSubsampling, YuvSourceChannels,
};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub(crate) fn avx_yuv_p16_to_rgba_row<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
    const PRECISION: i32,
>(
    y_plane: &[u16],
    u_plane: &[u16],
    v_plane: &[u16],
    bgra: &mut [u16],
    width: u32,
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    unsafe {
        avx_yuv_p16_to_rgba_row_impl::<
            DESTINATION_CHANNELS,
            SAMPLING,
            ENDIANNESS,
            BYTES_POSITION,
            BIT_DEPTH,
            PRECISION,
        >(y_plane, u_plane, v_plane, bgra, width, range, transform)
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx_yuv_p16_to_rgba_row_impl<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
    const PRECISION: i32,
>(
    y_plane: &[u16],
    u_plane: &[u16],
    v_plane: &[u16],
    bgra: &mut [u16],
    width: u32,
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    let halved = YuvChromaSubsampling::from(SAMPLING) != YuvChromaSubsampling::Yuv444;
    convert_rows::<DESTINATION_CHANNELS, ENDIANNESS, BYTES_POSITION, BIT_DEPTH, 1>(
        [y_plane],
        u_plane,
        v_plane,
        [bgra],
        width as usize,
        halved,
        range,
        transform,
    );
}

pub(crate) fn avx_yuv_p16_to_rgba_row420<
    const DESTINATION_CHANNELS: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
    const PRECISION: i32,
>(
    y_plane0: &[u16],
    y_plane1: &[u16],
    u_plane: &[u16],
    v_plane: &[u16],
    bgra0: &mut [u16],
    bgra1: &mut [u16],
    width: u32,
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    unsafe {
        avx_yuv_p16_to_rgba_row420_impl::<
            DESTINATION_CHANNELS,
            ENDIANNESS,
            BYTES_POSITION,
            BIT_DEPTH,
            PRECISION,
        >(
            y_plane0, y_plane1, u_plane, v_plane, bgra0, bgra1, width, range, transform,
        )
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx_yuv_p16_to_rgba_row420_impl<
    const DESTINATION_CHANNELS: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
    const PRECISION: i32,
>(
    y_plane0: &[u16],
    y_plane1: &[u16],
    u_plane: &[u16],
    v_plane: &[u16],
    bgra0: &mut [u16],
    bgra1: &mut [u16],
    width: u32,
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    convert_rows::<DESTINATION_CHANNELS, ENDIANNESS, BYTES_POSITION, BIT_DEPTH, 2>(
        [y_plane0, y_plane1],
        u_plane,
        v_plane,
        [bgra0, bgra1],
        width as usize,
        true,
        range,
        transform,
    );
}

#[derive(Clone, Copy)]
pub(super) struct Chroma {
    pub(super) r: __m256i,
    pub(super) g: __m256i,
    pub(super) b: __m256i,
}

pub(super) struct Transform<const ENDIAN: u8, const POS: u8, const DEPTH: usize> {
    y_bias: __m256i,
    uv_bias: __m256i,
    y_coef: __m256i,
    cr: __m256i,
    cb: __m256i,
    g1: __m256i,
    g2: __m256i,
}

impl<const ENDIAN: u8, const POS: u8, const DEPTH: usize> Transform<ENDIAN, POS, DEPTH> {
    #[inline(always)]
    pub(super) unsafe fn new(range: &YuvChromaRange, t: &CbCrInverseTransform<i32>) -> Self {
        Self {
            y_bias: _mm256_set1_epi16(range.bias_y as i16),
            uv_bias: _mm256_set1_epi16(range.bias_uv as i16),
            y_coef: _mm256_set1_epi16(t.y_coef as i16),
            cr: _mm256_set1_epi16(t.cr_coef as i16),
            cb: _mm256_set1_epi16(t.cb_coef as i16),
            g1: _mm256_set1_epi16(-t.g_coeff_1 as i16),
            g2: _mm256_set1_epi16(-t.g_coeff_2 as i16),
        }
    }

    #[inline(always)]
    unsafe fn load(ptr: *const u16) -> __m256i {
        let mut x = _mm256_loadu_si256(ptr.cast());
        #[cfg(feature = "big_endian")]
        if crate::yuv_support::YuvEndianness::from(ENDIAN)
            == crate::yuv_support::YuvEndianness::BigEndian
        {
            #[rustfmt::skip]
            let swap=_mm256_setr_epi8(
                1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,
                1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,
            );
            x = _mm256_shuffle_epi8(x, swap);
        }
        if YuvBytesPacking::from(POS) == YuvBytesPacking::MostSignificantBytes {
            x = _mm256_from_msb_epi16::<DEPTH>(x);
        }
        x
    }

    #[inline(always)]
    unsafe fn chroma(&self, u: *const u16, v: *const u16) -> Chroma {
        let u = _mm256_slli_epi16::<2>(_mm256_sub_epi16(Self::load(u), self.uv_bias));
        let v = _mm256_slli_epi16::<2>(_mm256_sub_epi16(Self::load(v), self.uv_bias));
        Chroma {
            r: _mm256_mulhrs_epi16(v, self.cr),
            g: _mm256_add_epi16(
                _mm256_mulhrs_epi16(v, self.g1),
                _mm256_mulhrs_epi16(u, self.g2),
            ),
            b: _mm256_mulhrs_epi16(u, self.cb),
        }
    }

    #[inline(always)]
    unsafe fn duplicate(x: __m256i) -> (__m256i, __m256i) {
        // Put samples 0..4 and 4..8 in the low half of each lane, then
        // duplicate each sample to get consecutive groups of 16 pixels.
        let x = _mm256_permute4x64_epi64::<0xd8>(x);
        (_mm256_unpacklo_epi16(x, x), _mm256_unpackhi_epi16(x, x))
    }

    #[inline(always)]
    pub(super) unsafe fn chroma32(
        &self,
        u: *const u16,
        v: *const u16,
        halved: bool,
    ) -> [Chroma; 2] {
        let c = self.chroma(u, v);
        if !halved {
            return [c, self.chroma(u.add(16), v.add(16))];
        }
        // Round the color contributions once per chroma pair, then reuse
        // them for both horizontal neighbors and both rows of a 4:2:0 block.
        let (r0, r1) = Self::duplicate(c.r);
        let (g0, g1) = Self::duplicate(c.g);
        let (b0, b1) = Self::duplicate(c.b);
        [
            Chroma {
                r: r0,
                g: g0,
                b: b0,
            },
            Chroma {
                r: r1,
                g: g1,
                b: b1,
            },
        ]
    }

    #[inline(always)]
    pub(super) unsafe fn rgb<const BYTE_OUTPUT: bool>(
        &self,
        y: *const u16,
        c: Chroma,
    ) -> (__m256i, __m256i, __m256i) {
        let y = _mm256_subs_epu16(Self::load(y), self.y_bias);
        // The word path replicates the leading luma bits. The byte path
        // has always used a plain shift before rounding each contribution.
        let expanded = if BYTE_OUTPUT {
            _mm256_slli_epi16::<2>(y)
        } else {
            _mm256_expand_bp_by2::<DEPTH>(y)
        };
        let y = _mm256_mulhrs_epi16(expanded, self.y_coef);
        (
            _mm256_add_epi16(y, c.r),
            _mm256_add_epi16(y, c.g),
            _mm256_add_epi16(y, c.b),
        )
    }

    #[inline(always)]
    unsafe fn store<const DEST: u8>(&self, y: *const u16, c: Chroma, dst: *mut u16) {
        let (r, g, b) = self.rgb::<false>(y, c);
        let zero = _mm256_setzero_si256();
        let max = _mm256_set1_epi16((1 << DEPTH) - 1);
        _mm256_store_interleave_rgb16_for_yuv::<DEST>(
            dst,
            _mm256_min_epi16(_mm256_max_epi16(r, zero), max),
            _mm256_min_epi16(_mm256_max_epi16(g, zero), max),
            _mm256_min_epi16(_mm256_max_epi16(b, zero), max),
            max,
        );
    }
}

#[inline(always)]
unsafe fn convert_rows<
    const DEST: u8,
    const ENDIAN: u8,
    const POS: u8,
    const DEPTH: usize,
    const ROWS: usize,
>(
    y: [&[u16]; ROWS],
    u: &[u16],
    v: &[u16],
    dst: [&mut [u16]; ROWS],
    width: usize,
    halved: bool,
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    let channels = YuvSourceChannels::from(DEST).get_channels_count();
    let transform = Transform::<ENDIAN, POS, DEPTH>::new(range, t);
    let mut x = 0;
    let mut ux = 0;
    while x + 32 <= width {
        let chroma = transform.chroma32(u.as_ptr().add(ux), v.as_ptr().add(ux), halved);
        for i in 0..ROWS {
            for (k, &c) in chroma.iter().enumerate() {
                let px = x + 16 * k;
                transform.store::<DEST>(
                    y[i].as_ptr().add(px),
                    c,
                    dst[i].as_mut_ptr().add(px * channels),
                );
            }
        }
        x += 32;
        ux += if halved { 16 } else { 32 };
    }
    if x < width {
        // A partial final block may still contain a full 16-sample chroma row.
        let n = width - x;
        let cn = if halved { n.div_ceil(2) } else { n };
        let mut ub = [0; 32];
        let mut vb = [0; 32];
        ub[..cn].copy_from_slice(&u[ux..ux + cn]);
        vb[..cn].copy_from_slice(&v[ux..ux + cn]);
        let chroma = transform.chroma32(ub.as_ptr(), vb.as_ptr(), halved);
        for i in 0..ROWS {
            let mut yb = [0; 32];
            let mut out = [0; 32 * 4];
            yb[..n].copy_from_slice(&y[i][x..width]);
            transform.store::<DEST>(yb.as_ptr(), chroma[0], out.as_mut_ptr());
            if n > 16 {
                transform.store::<DEST>(
                    yb.as_ptr().add(16),
                    chroma[1],
                    out.as_mut_ptr().add(16 * channels),
                );
            }
            dst[i][x * channels..width * channels].copy_from_slice(&out[..n * channels]);
        }
    }
}
