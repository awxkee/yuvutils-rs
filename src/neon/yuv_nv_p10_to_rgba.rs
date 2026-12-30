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

use crate::neon::utils::{neon_store_half_rgb8, vfrommsbq_u16, vldq_s16_endian};
use crate::yuv_support::{
    CbCrInverseTransform, YuvBytesPacking, YuvChromaRange, YuvChromaSubsampling, YuvEndianness,
    YuvNVOrder, YuvSourceChannels,
};
use std::arch::aarch64::*;

#[inline(always)]
pub(crate) unsafe fn deinterleave_10_bit_uv<
    const NV_ORDER: u8,
    const SAMPLING: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
>(
    uv_buffer: &[u16],
    uv_corr_q: int16x8_t,
) -> (int16x4_t, int16x4_t, int16x4_t, int16x4_t) {
    let uv_order: YuvNVOrder = NV_ORDER.into();
    let chroma_subsampling: YuvChromaSubsampling = SAMPLING.into();
    let _endianness: YuvEndianness = ENDIANNESS.into();
    let bytes_position: YuvBytesPacking = BYTES_POSITION.into();

    let u_high: int16x4_t;
    let v_high: int16x4_t;
    let u_low: int16x4_t;
    let v_low: int16x4_t;

    match chroma_subsampling {
        YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => {
            // One vector holds four UV pairs. Transposing it with itself
            // gives each luma sample its own copy of the corresponding U and V.
            let mut uv = vld1q_u16(uv_buffer.as_ptr());
            #[cfg(all(feature = "big_endian", target_endian = "little"))]
            if _endianness == YuvEndianness::BigEndian {
                uv = vreinterpretq_u16_u8(vrev16q_u8(vreinterpretq_u8_u16(uv)));
            }
            if bytes_position == YuvBytesPacking::MostSignificantBytes {
                uv = vfrommsbq_u16::<BIT_DEPTH>(uv);
            }
            let samples = vsubq_s16(vreinterpretq_s16_u16(uv), uv_corr_q);
            let even = vtrn1q_s16(samples, samples);
            let odd = vtrn2q_s16(samples, samples);
            let (u, v) = if uv_order == YuvNVOrder::VU {
                (odd, even)
            } else {
                (even, odd)
            };
            u_low = vget_low_s16(u);
            u_high = vget_high_s16(u);
            v_low = vget_low_s16(v);
            v_high = vget_high_s16(v);
        }
        YuvChromaSubsampling::Yuv444 => {
            let mut uv_values_u = vld2q_u16(uv_buffer.as_ptr());

            if uv_order == YuvNVOrder::VU {
                uv_values_u = uint16x8x2_t(uv_values_u.1, uv_values_u.0);
            }
            let mut u_vl = uv_values_u.0;
            #[cfg(all(feature = "big_endian", target_endian = "little"))]
            if _endianness == YuvEndianness::BigEndian {
                u_vl = vreinterpretq_u16_u8(vrev16q_u8(vreinterpretq_u8_u16(u_vl)));
            }
            let mut v_vl = uv_values_u.1;
            #[cfg(all(feature = "big_endian", target_endian = "little"))]
            if _endianness == YuvEndianness::BigEndian {
                v_vl = vreinterpretq_u16_u8(vrev16q_u8(vreinterpretq_u8_u16(v_vl)));
            }
            if bytes_position == YuvBytesPacking::MostSignificantBytes {
                u_vl = vfrommsbq_u16::<BIT_DEPTH>(u_vl);
                v_vl = vfrommsbq_u16::<BIT_DEPTH>(v_vl);
            }
            let u_values_c = vsubq_s16(vreinterpretq_s16_u16(u_vl), uv_corr_q);
            let v_values_c = vsubq_s16(vreinterpretq_s16_u16(v_vl), uv_corr_q);
            u_high = vget_high_s16(u_values_c);
            v_high = vget_high_s16(v_values_c);
            u_low = vget_low_s16(u_values_c);
            v_low = vget_low_s16(v_values_c);
        }
    }
    (u_low, v_low, u_high, v_high)
}

pub(crate) unsafe fn neon_yuv_nv12_p10_to_rgba_row<
    const DESTINATION_CHANNELS: u8,
    const NV_ORDER: u8,
    const SAMPLING: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const PRECISION: i32,
    const BIT_DEPTH: usize,
>(
    y_plane: &[u16],
    uv_plane: &[u16],
    bgra: &mut [u8],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    let destination_channels: YuvSourceChannels = DESTINATION_CHANNELS.into();
    let channels = destination_channels.get_channels_count();
    let chroma_subsampling: YuvChromaSubsampling = SAMPLING.into();
    let dst_ptr = bgra.as_mut_ptr();

    let bias_y = range.bias_y as i32;
    let bias_uv = range.bias_uv as i32;

    let y_corr = vdupq_n_u16(bias_y as u16);
    let uv_corr_q = vdupq_n_s16(bias_uv as i16);

    let v_weights = super::yuv_p16_to_rgba8::weights(transform);
    let v_alpha = vdup_n_u8(255u8);
    let luma = |y| {
        // Retain the 10-bit NEON path's below-black behavior.
        vreinterpretq_s16_u16(if BIT_DEPTH == 10 {
            vqsubq_u16(y, y_corr)
        } else {
            vsubq_u16(y, y_corr)
        })
    };

    let mut cx = 0;
    let mut ux = 0;

    let block = |y: *const u16, uv: &[u16]| {
        let y_vl =
            vreinterpretq_u16_s16(vldq_s16_endian::<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(y));

        let y_values: int16x8_t = luma(y_vl);

        let (u_low, v_low, u_high, v_high) =
            deinterleave_10_bit_uv::<NV_ORDER, SAMPLING, ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(
                uv, uv_corr_q,
            );

        super::yuv_p16_to_rgba8::convert_8::<BIT_DEPTH, PRECISION, true>(
            y_values,
            vcombine_s16(u_low, u_high),
            vcombine_s16(v_low, v_high),
            v_weights,
        )
    };
    let uv_step = if chroma_subsampling == YuvChromaSubsampling::Yuv444 {
        16
    } else {
        8
    };
    while cx + 8 <= y_plane.len() {
        let (r_values, g_values, b_values) = block(y_plane.as_ptr().add(cx), &uv_plane[ux..]);
        neon_store_half_rgb8::<DESTINATION_CHANNELS>(
            dst_ptr.add(cx * channels),
            r_values,
            g_values,
            b_values,
            v_alpha,
        );

        cx += 8;

        ux += uv_step;
    }

    if cx < y_plane.len() {
        let diff = y_plane.len() - cx;

        assert!(diff <= 8);

        let mut dst_buffer: [u8; 8 * 4] = [0; 8 * 4];
        let mut y_buffer: [u16; 8] = [0; 8];
        let mut uv_buffer: [u16; 8 * 2] = [0; 8 * 2];

        std::ptr::copy_nonoverlapping(
            y_plane.get_unchecked(cx..).as_ptr(),
            y_buffer.as_mut_ptr().cast(),
            diff,
        );

        let ux_size = match chroma_subsampling {
            YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => diff.div_ceil(2) * 2,
            YuvChromaSubsampling::Yuv444 => diff * 2,
        };

        std::ptr::copy_nonoverlapping(
            uv_plane.get_unchecked(ux..).as_ptr(),
            uv_buffer.as_mut_ptr().cast(),
            ux_size,
        );

        let (r_values, g_values, b_values) = block(y_buffer.as_ptr(), &uv_buffer);
        neon_store_half_rgb8::<DESTINATION_CHANNELS>(
            dst_buffer.as_mut_ptr().cast(),
            r_values,
            g_values,
            b_values,
            v_alpha,
        );

        let dst_shift = cx * channels;
        std::ptr::copy_nonoverlapping(
            dst_buffer.as_mut_ptr().cast(),
            bgra.get_unchecked_mut(dst_shift..).as_mut_ptr(),
            diff * channels,
        );
    }
}

pub(crate) unsafe fn neon_p_to_rgb8_420<const DEST: u8, const DEPTH: usize>(
    y: [&[u16]; 2],
    uv: &[u16],
    dst: [&mut [u8]; 2],
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    use super::yuv_p16_to_rgba8::{subsampled, weights, Planes};
    const ENDIAN: u8 = YuvEndianness::LittleEndian as u8;
    const POS: u8 = YuvBytesPacking::MostSignificantBytes as u8;
    let [d0, d1] = dst;
    let x = subsampled::<DEST, ENDIAN, POS, DEPTH, 2>(
        y,
        Planes::Interleaved(uv),
        [d0, d1],
        vdupq_n_u16(range.bias_y as u16),
        vdupq_n_s16(range.bias_uv as i16),
        weights(t),
    );
    if x < y[0].len() {
        let channels = YuvSourceChannels::from(DEST).get_channels_count();
        for (y, dst) in y.into_iter().zip([d0, d1]) {
            neon_yuv_nv12_p10_to_rgba_row::<
                DEST,
                { YuvNVOrder::UV as u8 },
                { YuvChromaSubsampling::Yuv420 as u8 },
                ENDIAN,
                POS,
                13,
                DEPTH,
            >(&y[x..], &uv[x..], &mut dst[x * channels..], range, t);
        }
    }
}
