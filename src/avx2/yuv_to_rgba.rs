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

use crate::avx2::avx2_utils::*;
use crate::internals::ProcessedOffset;
use crate::yuv_support::{
    CbCrInverseTransform, YuvChromaRange, YuvChromaSubsampling, YuvNVOrder, YuvSourceChannels,
};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn avx2_yuv_to_rgba_row<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const FULL: bool,
>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    rgba: &mut [u8],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    convert_rows::<DESTINATION_CHANNELS, SAMPLING, 1, FULL>(
        range,
        transform,
        [y_plane],
        ChromaPlanes::Planar(u_plane, v_plane),
        [rgba],
        start_cx,
        start_ux,
        width,
    )
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn avx2_yuv_to_rgba_row420<const DESTINATION_CHANNELS: u8, const FULL: bool>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y_plane0: &[u8],
    y_plane1: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    rgba0: &mut [u8],
    rgba1: &mut [u8],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    convert_rows::<DESTINATION_CHANNELS, { YuvChromaSubsampling::Yuv420 as u8 }, 2, FULL>(
        range,
        transform,
        [y_plane0, y_plane1],
        ChromaPlanes::Planar(u_plane, v_plane),
        [rgba0, rgba1],
        start_cx,
        start_ux,
        width,
    )
}

#[derive(Clone, Copy)]
struct Chroma {
    r: __m256i,
    g: __m256i,
    b: __m256i,
}

// The layout and byte order are constant at each inlined call site.
// Chroma offsets count bytes in each plane.
#[derive(Clone, Copy)]
pub(super) enum ChromaPlanes<'a> {
    Planar(&'a [u8], &'a [u8]),
    Interleaved(&'a [u8], YuvNVOrder),
}

#[inline(always)]
pub(super) unsafe fn convert_rows<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const ROWS: usize,
    const FULL: bool,
>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y: [&[u8]; ROWS],
    planes: ChromaPlanes<'_>,
    dst: [&mut [u8]; ROWS],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    let sampling: YuvChromaSubsampling = SAMPLING.into();
    let halved = sampling != YuvChromaSubsampling::Yuv444;
    let channels = YuvSourceChannels::from(DESTINATION_CHANNELS).get_channels_count();
    // For RGB, the final byte shuffle folds into the RGB interleave. Keeping
    // even and odd pixels separate lets both use the same subsampled chroma.
    // RGBA uses unpacks for interleaving and is faster in sequential order.
    let interleaved = matches!(planes, ChromaPlanes::Interleaved(..));
    let pair_size = if interleaved { 2 } else { 1 };
    let coeffs = Coefficients {
        split_pairs: channels == 3 && (halved || !interleaved),
        y_bias: _mm256_set1_epi8(range.bias_y as i8),
        uv_bias: range.bias_uv as i16,
        y_coef: _mm256_set1_epi16(transform.y_coef as i16),
        cr: _mm256_set1_epi16(transform.cr_coef as i16),
        cb: _mm256_set1_epi16(transform.cb_coef as i16),
        g1: _mm256_set1_epi16(transform.g_coeff_1 as i16),
        g2: _mm256_set1_epi16(transform.g_coeff_2 as i16),
    };

    // The caller validated all rows. Each iteration consumes 32 Y values,
    // 16 or 32 samples per chroma plane and writes 32 complete pixels per row.
    let mut cx = start_cx;
    let mut ux = start_ux;
    while cx + 32 <= width {
        let chroma = coeffs.load_chroma(planes, ux, halved);
        for i in 0..ROWS {
            coeffs.store::<DESTINATION_CHANNELS, FULL>(
                y[i].as_ptr().add(cx),
                dst[i].as_mut_ptr().add(cx * channels),
                chroma,
            );
        }
        cx += 32;
        ux += pair_size * if halved { 16 } else { 32 };
    }
    if cx < width {
        let n = width - cx;
        let uv_n = pair_size * if halved { n.div_ceil(2) } else { n };
        let mut buf = [0; 64];
        let tail = match planes {
            ChromaPlanes::Planar(u, v) => {
                let (u_buf, v_buf) = buf.split_at_mut(32);
                u_buf[..uv_n].copy_from_slice(&u[ux..ux + uv_n]);
                v_buf[..uv_n].copy_from_slice(&v[ux..ux + uv_n]);
                ChromaPlanes::Planar(u_buf, v_buf)
            }
            ChromaPlanes::Interleaved(uv, order) => {
                buf[..uv_n].copy_from_slice(&uv[ux..ux + uv_n]);
                ChromaPlanes::Interleaved(&buf, order)
            }
        };
        let chroma = coeffs.load_chroma(tail, 0, halved);
        for i in 0..ROWS {
            let mut y_buf = [0; 32];
            let mut dst_buf = [0; 32 * 4];
            y_buf[..n].copy_from_slice(&y[i][cx..width]);
            coeffs.store::<DESTINATION_CHANNELS, FULL>(
                y_buf.as_ptr(),
                dst_buf.as_mut_ptr(),
                chroma,
            );
            dst[i][cx * channels..width * channels].copy_from_slice(&dst_buf[..n * channels]);
        }
        cx = width;
        ux += uv_n;
    }
    ProcessedOffset { cx, ux }
}

struct Coefficients {
    split_pairs: bool,
    y_bias: __m256i,
    uv_bias: i16,
    y_coef: __m256i,
    cr: __m256i,
    cb: __m256i,
    g1: __m256i,
    g2: __m256i,
}

impl Coefficients {
    #[inline(always)]
    unsafe fn chroma(&self, u: __m256i, v: __m256i) -> Chroma {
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
    unsafe fn load_422(&self, ptr: *const u8) -> __m256i {
        let samples = _mm256_cvtepu8_epi16(_mm_loadu_si128(ptr.cast()));
        _mm256_sub_epi16(
            _mm256_slli_epi16::<2>(samples),
            _mm256_set1_epi16(self.uv_bias << 2),
        )
    }

    #[inline(always)]
    unsafe fn load_444(&self, ptr: *const u8) -> (__m256i, __m256i) {
        let x = _mm256_sub_epi8(
            _mm256_loadu_si256(ptr.cast()),
            _mm256_set1_epi8(self.uv_bias as i8),
        );
        if self.split_pairs {
            return Self::split_scaled(x);
        }
        // Put the signed difference in the high byte, then sign-extend
        // and scale by four for the 13-bit coefficients.
        let zero = _mm256_setzero_si256();
        (
            _mm256_srai_epi16::<6>(_mm256_unpacklo_epi8(zero, x)),
            _mm256_srai_epi16::<6>(_mm256_unpackhi_epi8(zero, x)),
        )
    }

    #[inline(always)]
    unsafe fn split_scaled(x: __m256i) -> (__m256i, __m256i) {
        // PMADDUBSW takes unsigned weights and signed chroma. The pairs
        // [4, 0] and [0, 4] widen and scale alternating samples.
        (
            _mm256_maddubs_epi16(_mm256_set1_epi16(4), x),
            _mm256_maddubs_epi16(_mm256_set1_epi16(4 << 8), x),
        )
    }

    #[inline(always)]
    unsafe fn interleaved_chroma(&self, uv: __m256i, order: YuvNVOrder) -> Chroma {
        let centered = _mm256_sub_epi8(uv, _mm256_set1_epi8(self.uv_bias as i8));
        let (a, b) = Self::split_scaled(centered);
        if order == YuvNVOrder::VU {
            self.chroma(b, a)
        } else {
            self.chroma(a, b)
        }
    }

    #[inline(always)]
    unsafe fn load_chroma(
        &self,
        planes: ChromaPlanes<'_>,
        ux: usize,
        halved: bool,
    ) -> (Chroma, Chroma) {
        let c = match planes {
            ChromaPlanes::Planar(u, v) => {
                let up = u.as_ptr().add(ux);
                let vp = v.as_ptr().add(ux);
                if !halved {
                    let (u0, u1) = self.load_444(up);
                    let (v0, v1) = self.load_444(vp);
                    return (self.chroma(u0, v0), self.chroma(u1, v1));
                }
                self.chroma(self.load_422(up), self.load_422(vp))
            }
            ChromaPlanes::Interleaved(uv, order) => {
                let ptr = uv.as_ptr().add(ux);
                let a = _mm256_loadu_si256(ptr.cast());
                if !halved {
                    // Match the lane-local unpack of Y (0..8, 16..24 first).
                    let b = _mm256_loadu_si256(ptr.add(32).cast());
                    return (
                        self.interleaved_chroma(_mm256_permute2x128_si256::<0x20>(a, b), order),
                        self.interleaved_chroma(_mm256_permute2x128_si256::<0x31>(a, b), order),
                    );
                }
                self.interleaved_chroma(a, order)
            }
        };
        // Each rounded contribution is shared by two pixels in 4:2:2
        // and by both rows of a 2x2 block in 4:2:0.
        if self.split_pairs {
            return (c, c);
        }
        let lo = Chroma {
            r: _mm256_unpacklo_epi16(c.r, c.r),
            g: _mm256_unpacklo_epi16(c.g, c.g),
            b: _mm256_unpacklo_epi16(c.b, c.b),
        };
        let hi = Chroma {
            r: _mm256_unpackhi_epi16(c.r, c.r),
            g: _mm256_unpackhi_epi16(c.g, c.g),
            b: _mm256_unpackhi_epi16(c.b, c.b),
        };
        (lo, hi)
    }

    #[inline(always)]
    unsafe fn luma<const FULL: bool>(&self, samples: __m256i) -> (__m256i, __m256i) {
        if FULL {
            if self.split_pairs {
                return (
                    _mm256_and_si256(samples, _mm256_set1_epi16(255)),
                    _mm256_srli_epi16::<8>(samples),
                );
            }
            let zero = _mm256_setzero_si256();
            return (
                _mm256_unpacklo_epi8(samples, zero),
                _mm256_unpackhi_epi8(samples, zero),
            );
        }
        let y = _mm256_subs_epu8(samples, self.y_bias);
        let (y0, y1) = if self.split_pairs {
            // Luma is unsigned, so the weights go in the signed operand.
            (
                _mm256_maddubs_epi16(y, _mm256_set1_epi16(4)),
                _mm256_maddubs_epi16(y, _mm256_set1_epi16(4 << 8)),
            )
        } else {
            _mm256_expand8_unordered_to_10(y)
        };
        (
            _mm256_mulhrs_epi16(y0, self.y_coef),
            _mm256_mulhrs_epi16(y1, self.y_coef),
        )
    }

    #[inline(always)]
    unsafe fn store<const DESTINATION_CHANNELS: u8, const FULL: bool>(
        &self,
        yp: *const u8,
        dst: *mut u8,
        (c0, c1): (Chroma, Chroma),
    ) {
        let (y0, y1) = self.luma::<FULL>(_mm256_loadu_si256(yp.cast()));
        let r = _mm256_packus_epi16(_mm256_add_epi16(y0, c0.r), _mm256_add_epi16(y1, c1.r));
        let g = _mm256_packus_epi16(_mm256_sub_epi16(y0, c0.g), _mm256_sub_epi16(y1, c1.g));
        let b = _mm256_packus_epi16(_mm256_add_epi16(y0, c0.b), _mm256_add_epi16(y1, c1.b));
        let (r, g, b) = if self.split_pairs {
            // PACKUSWB places eight even bytes before eight odd bytes in each lane.
            #[rustfmt::skip]
            let order = _mm256_setr_epi8(
                0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
                0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
            );
            let r = _mm256_shuffle_epi8(r, order);
            let g = _mm256_shuffle_epi8(g, order);
            let b = _mm256_shuffle_epi8(b, order);
            (r, g, b)
        } else {
            (r, g, b)
        };
        _mm256_store_interleave_rgb_for_yuv::<DESTINATION_CHANNELS>(
            dst,
            r,
            g,
            b,
            _mm256_set1_epi8(-1),
        );
    }
}
