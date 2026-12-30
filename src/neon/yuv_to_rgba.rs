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

use crate::internals::ProcessedOffset;
use crate::neon::utils::*;
use crate::yuv_support::{
    CbCrInverseTransform, YuvChromaRange, YuvChromaSubsampling, YuvSourceChannels,
};
use std::arch::aarch64::*;

#[inline(always)]
pub(super) unsafe fn expand_luma<const FULL: bool, const R: bool>(
    y: uint8x16_t,
    bias: uint8x16_t,
    weights: int16x8_t,
) -> (int16x8_t, int16x8_t) {
    if FULL {
        return (
            vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y))),
            vreinterpretq_s16_u16(vmovl_high_u8(y)),
        );
    }
    let y = vqsubq_u8(y, bias);
    let lo = vreinterpretq_s16_u16(vexpand8_to_10(vget_low_u8(y)));
    let hi = vreinterpretq_s16_u16(vexpand_high_8_to_10(y));
    (
        xqdmulhq_laneq_s16::<0, R>(lo, weights),
        xqdmulhq_laneq_s16::<0, R>(hi, weights),
    )
}

#[inline(always)]
pub(super) unsafe fn load_chroma_422(ptr: *const u8, bias: uint8x16_t) -> int8x16_t {
    let c = vsub_u8(vld1_u8(ptr), vget_low_u8(bias));
    // ZIP1 duplicates all eight chroma samples in one instruction.
    let c = vcombine_u8(c, c);
    vreinterpretq_s8_u8(vzip1q_u8(c, c))
}

#[inline(always)]
unsafe fn load_chroma_32(
    ptr: *const u8,
    bias: uint8x16_t,
    subsampled: bool,
) -> (int8x16_t, int8x16_t) {
    let lo = vsubq_u8(vld1q_u8(ptr), bias);
    if subsampled {
        (
            vreinterpretq_s8_u8(vzip1q_u8(lo, lo)),
            vreinterpretq_s8_u8(vzip2q_u8(lo, lo)),
        )
    } else {
        let hi = vsubq_u8(vld1q_u8(ptr.add(16)), bias);
        (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi))
    }
}

#[inline(always)]
pub(super) unsafe fn convert_16<const DESTINATION_CHANNELS: u8, const FULL: bool, const R: bool>(
    dst: *mut u8,
    y: uint8x16_t,
    u: int8x16_t,
    v: int8x16_t,
    y_corr: uint8x16_t,
    v_weights: int16x8_t,
) {
    let (y_low, y_high) = expand_luma::<FULL, R>(y, y_corr, v_weights);
    let u_low = vshll_n_s8::<2>(vget_low_s8(u));
    let v_low = vshll_n_s8::<2>(vget_low_s8(v));
    let u_high = vshll_high_n_s8::<2>(u);
    let v_high = vshll_high_n_s8::<2>(v);
    let r_low = xqdmlahq_laneq_s16::<1, R>(y_low, v_low, v_weights);
    let b_low = xqdmlahq_laneq_s16::<2, R>(y_low, u_low, v_weights);
    let g_low = xqdmlahq_laneq_s16::<3, R>(y_low, v_low, v_weights);
    let g_low = xqdmlahq_laneq_s16::<4, R>(g_low, u_low, v_weights);
    let r_high = xqdmlahq_laneq_s16::<1, R>(y_high, v_high, v_weights);
    let b_high = xqdmlahq_laneq_s16::<2, R>(y_high, u_high, v_weights);
    let g_high = xqdmlahq_laneq_s16::<3, R>(y_high, v_high, v_weights);
    let g_high = xqdmlahq_laneq_s16::<4, R>(g_high, u_high, v_weights);

    neon_store_rgb8::<DESTINATION_CHANNELS>(
        dst,
        vcombine_u8(vqmovun_s16(r_low), vqmovun_s16(r_high)),
        vcombine_u8(vqmovun_s16(g_low), vqmovun_s16(g_high)),
        vcombine_u8(vqmovun_s16(b_low), vqmovun_s16(b_high)),
        vdupq_n_u8(255),
    );
}

#[cfg(feature = "rdm")]
#[target_feature(enable = "rdm")]
pub(crate) unsafe fn neon_yuv_to_rgba_row_rdm<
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
    neon_yuv_to_rgba_row_rdm_impl::<DESTINATION_CHANNELS, SAMPLING, FULL, true>(
        range, transform, y_plane, u_plane, v_plane, rgba, start_cx, start_ux, width,
    )
}

pub(crate) unsafe fn neon_yuv_to_rgba_row<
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
    neon_yuv_to_rgba_row_rdm_impl::<DESTINATION_CHANNELS, SAMPLING, FULL, false>(
        range, transform, y_plane, u_plane, v_plane, rgba, start_cx, start_ux, width,
    )
}

#[inline(always)]
unsafe fn neon_yuv_to_rgba_row_rdm_impl<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const FULL: bool,
    const R: bool,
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
    let chroma_subsampling: YuvChromaSubsampling = SAMPLING.into();
    let destination_channels: YuvSourceChannels = DESTINATION_CHANNELS.into();
    let channels = destination_channels.get_channels_count();

    let mut cx = start_cx;
    let mut uv_x = start_ux;

    let y_ptr = y_plane.as_ptr();
    let u_ptr = u_plane.as_ptr();
    let v_ptr = v_plane.as_ptr();
    let rgba_ptr = rgba.as_mut_ptr();

    const SCALE: i32 = 2;

    let y_corr = vdupq_n_u8(range.bias_y as u8);
    let uv_corr = vdupq_n_u8(range.bias_uv as u8);
    let v_alpha = vdupq_n_u8(255u8);

    let weights_arr: [i16; 8] = [
        transform.y_coef as i16,
        transform.cr_coef as i16,
        transform.cb_coef as i16,
        -transform.g_coeff_1 as i16,
        -transform.g_coeff_2 as i16,
        0,
        0,
        0,
    ];

    let v_weights = vld1q_s16(weights_arr.as_ptr());

    let subsampled = chroma_subsampling != YuvChromaSubsampling::Yuv444;
    while cx + 32 <= width {
        let y_set = xvld1q_u8_x2(y_ptr.add(cx));
        let (u_low_u8, u_high_u8) = load_chroma_32(u_ptr.add(uv_x), uv_corr, subsampled);
        let (v_low_u8, v_high_u8) = load_chroma_32(v_ptr.add(uv_x), uv_corr, subsampled);

        convert_16::<DESTINATION_CHANNELS, FULL, R>(
            rgba_ptr.add(cx * channels),
            y_set.0,
            u_low_u8,
            v_low_u8,
            y_corr,
            v_weights,
        );
        convert_16::<DESTINATION_CHANNELS, FULL, R>(
            rgba_ptr.add((cx + 16) * channels),
            y_set.1,
            u_high_u8,
            v_high_u8,
            y_corr,
            v_weights,
        );

        cx += 32;
        uv_x += if subsampled { 16 } else { 32 };
    }

    if cx + 16 <= width {
        let y = vld1q_u8(y_ptr.add(cx));
        let (u, v) = if subsampled {
            (
                load_chroma_422(u_ptr.add(uv_x), uv_corr),
                load_chroma_422(v_ptr.add(uv_x), uv_corr),
            )
        } else {
            (
                vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(u_ptr.add(uv_x)), uv_corr)),
                vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(v_ptr.add(uv_x)), uv_corr)),
            )
        };
        convert_16::<DESTINATION_CHANNELS, FULL, R>(
            rgba_ptr.add(cx * channels),
            y,
            u,
            v,
            y_corr,
            v_weights,
        );
        cx += 16;
        uv_x += if subsampled { 8 } else { 16 };
    }

    if cx + 8 <= width {
        let yvl = vld1_u8(y_ptr.add(cx));
        let u_low_u8: int8x8_t;
        let v_low_u8: int8x8_t;

        match chroma_subsampling {
            YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => {
                let mut u_values = vreinterpret_u8_u32(vld1_dup_u32(u_ptr.add(uv_x) as *const u32));
                let mut v_values = vreinterpret_u8_u32(vld1_dup_u32(v_ptr.add(uv_x) as *const u32));

                u_values = vsub_u8(u_values, vget_low_u8(uv_corr));
                v_values = vsub_u8(v_values, vget_low_u8(uv_corr));

                u_low_u8 = vreinterpret_s8_u8(vzip1_u8(u_values, u_values));
                v_low_u8 = vreinterpret_s8_u8(vzip1_u8(v_values, v_values));
            }
            YuvChromaSubsampling::Yuv444 => {
                let mut u_values = vld1_u8(u_ptr.add(uv_x));
                let mut v_values = vld1_u8(v_ptr.add(uv_x));

                u_values = vsub_u8(u_values, vget_low_u8(uv_corr));
                v_values = vsub_u8(v_values, vget_low_u8(uv_corr));

                u_low_u8 = vreinterpret_s8_u8(u_values);
                v_low_u8 = vreinterpret_s8_u8(v_values);
            }
        }
        let y_values = vqsub_u8(yvl, vget_low_u8(y_corr));

        let u_low = vshll_n_s8::<SCALE>(u_low_u8);
        let v_low = vshll_n_s8::<SCALE>(v_low_u8);
        let ylw = vreinterpretq_s16_u16(vexpand8_to_10(y_values));

        let y_low = xqdmulhq_laneq_s16::<0, R>(ylw, v_weights);

        let rlc = xqdmlahq_laneq_s16::<1, R>(y_low, v_low, v_weights);
        let blc = xqdmlahq_laneq_s16::<2, R>(y_low, u_low, v_weights);
        let glc0 = xqdmlahq_laneq_s16::<3, R>(y_low, v_low, v_weights);

        let r_low = vqmovun_s16(rlc);
        let b_low = vqmovun_s16(blc);
        let g_low = vqmovun_s16(xqdmlahq_laneq_s16::<4, R>(glc0, u_low, v_weights));

        let r_values = r_low;
        let g_values = g_low;
        let b_values = b_low;

        let dst_shift = cx * channels;

        neon_store_half_rgb8::<DESTINATION_CHANNELS>(
            rgba_ptr.add(dst_shift),
            r_values,
            g_values,
            b_values,
            vget_low_u8(v_alpha),
        );

        cx += 8;

        match chroma_subsampling {
            YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => {
                uv_x += 4;
            }
            YuvChromaSubsampling::Yuv444 => {
                uv_x += 8;
            }
        }
    }

    if cx < width {
        let diff = width - cx;

        assert!(diff <= 8);

        let mut dst_buffer: [u8; 8 * 4] = [0; 8 * 4];
        let mut y_buffer: [u8; 8] = [0; 8];
        let mut u_buffer: [u8; 8] = [0; 8];
        let mut v_buffer: [u8; 8] = [0; 8];

        std::ptr::copy_nonoverlapping(
            y_plane.get_unchecked(cx..).as_ptr(),
            y_buffer.as_mut_ptr().cast(),
            diff,
        );

        let ux_diff = match chroma_subsampling {
            YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => diff.div_ceil(2),
            YuvChromaSubsampling::Yuv444 => diff,
        };

        std::ptr::copy_nonoverlapping(
            u_plane.get_unchecked(uv_x..).as_ptr(),
            u_buffer.as_mut_ptr().cast(),
            ux_diff,
        );

        std::ptr::copy_nonoverlapping(
            v_plane.get_unchecked(uv_x..).as_ptr(),
            v_buffer.as_mut_ptr().cast(),
            ux_diff,
        );

        let yvl = vld1_u8(y_buffer.as_ptr().cast());
        let u_low_u8: int8x8_t;
        let v_low_u8: int8x8_t;

        match chroma_subsampling {
            YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => {
                let mut u_values =
                    vreinterpret_u8_u32(vld1_dup_u32(u_buffer.as_ptr() as *const u32));
                let mut v_values =
                    vreinterpret_u8_u32(vld1_dup_u32(v_buffer.as_ptr() as *const u32));

                u_values = vsub_u8(u_values, vget_low_u8(uv_corr));
                v_values = vsub_u8(v_values, vget_low_u8(uv_corr));

                u_low_u8 = vreinterpret_s8_u8(vzip1_u8(u_values, u_values));
                v_low_u8 = vreinterpret_s8_u8(vzip1_u8(v_values, v_values));
            }
            YuvChromaSubsampling::Yuv444 => {
                let mut u_values = vld1_u8(u_buffer.as_ptr().cast());
                let mut v_values = vld1_u8(v_buffer.as_ptr().cast());

                u_values = vsub_u8(u_values, vget_low_u8(uv_corr));
                v_values = vsub_u8(v_values, vget_low_u8(uv_corr));

                u_low_u8 = vreinterpret_s8_u8(u_values);
                v_low_u8 = vreinterpret_s8_u8(v_values);
            }
        }
        let y_values = vqsub_u8(yvl, vget_low_u8(y_corr));

        let u_low = vshll_n_s8::<SCALE>(u_low_u8);
        let v_low = vshll_n_s8::<SCALE>(v_low_u8);
        let ylw = vreinterpretq_s16_u16(vexpand8_to_10(y_values));

        let y_low = xqdmulhq_laneq_s16::<0, R>(ylw, v_weights);

        let rlc = xqdmlahq_laneq_s16::<1, R>(y_low, v_low, v_weights);
        let blc = xqdmlahq_laneq_s16::<2, R>(y_low, u_low, v_weights);
        let glc0 = xqdmlahq_laneq_s16::<3, R>(y_low, v_low, v_weights);

        let r_low = vqmovun_s16(rlc);
        let b_low = vqmovun_s16(blc);
        let g_low = vqmovun_s16(xqdmlahq_laneq_s16::<4, R>(glc0, u_low, v_weights));

        let r_values = r_low;
        let g_values = g_low;
        let b_values = b_low;

        neon_store_half_rgb8::<DESTINATION_CHANNELS>(
            dst_buffer.as_mut_ptr().cast(),
            r_values,
            g_values,
            b_values,
            vget_low_u8(v_alpha),
        );

        let dst_shift = cx * channels;
        std::ptr::copy_nonoverlapping(
            dst_buffer.as_mut_ptr().cast(),
            rgba.get_unchecked_mut(dst_shift..).as_mut_ptr(),
            diff * channels,
        );

        cx += diff;
        uv_x += ux_diff;
    }

    ProcessedOffset { cx, ux: uv_x }
}

#[cfg(all(test, feature = "rdm"))]
mod tests {
    use super::*;
    use crate::yuv_support::{
        get_yuv_range, search_inverse_transform, YuvRange, YuvStandardMatrix,
    };

    /// Regression: the baseline kernels emulated the RDM multiply-accumulate with a
    /// truncating `SQDMULH` plus a *wrapping* add, so the same binary produced
    /// different pixels on CPUs with and without `FEAT_RDM`.
    #[test]
    fn test_rdm_and_baseline_neon_rows_agree() {
        if !std::arch::is_aarch64_feature_detected!("rdm") {
            return;
        }
        let width = 67usize;
        let y: Vec<u8> = (0..width).map(|x| ((x * 37 + 11) % 256) as u8).collect();
        let u: Vec<u8> = (0..width).map(|x| ((x * 91 + 5) % 256) as u8).collect();
        let v: Vec<u8> = (0..width).map(|x| ((x * 53 + 7) % 256) as u8).collect();

        let matrix = YuvStandardMatrix::Bt601;
        let range = get_yuv_range(8, YuvRange::Limited);
        let transform =
            search_inverse_transform(13, 8, YuvRange::Limited, matrix, range, matrix.get_kr_kb());

        let mut rdm = vec![0u8; width * 3];
        let mut baseline = vec![0u8; width * 3];
        unsafe {
            neon_yuv_to_rgba_row_rdm::<
                { YuvSourceChannels::Rgb as u8 },
                { YuvChromaSubsampling::Yuv444 as u8 },
                false,
            >(&range, &transform, &y, &u, &v, &mut rdm, 0, 0, width);
            neon_yuv_to_rgba_row::<
                { YuvSourceChannels::Rgb as u8 },
                { YuvChromaSubsampling::Yuv444 as u8 },
                false,
            >(&range, &transform, &y, &u, &v, &mut baseline, 0, 0, width);
        }
        assert!(
            rdm.iter().any(|&p| p != 0),
            "the row kernels did not write any pixel"
        );
        assert_eq!(rdm, baseline);
    }
}
