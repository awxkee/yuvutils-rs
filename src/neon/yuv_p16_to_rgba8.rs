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

use crate::neon::utils::{neon_store_half_rgb8, vld_s16_endian, vldq_s16_endian, vpackq_n_shift16};
use crate::yuv_support::{
    CbCrInverseTransform, YuvChromaRange, YuvChromaSubsampling, YuvSourceChannels,
};
use std::arch::aarch64::*;

pub(crate) fn neon_yuv_p16_to_rgba_row<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
    const PRECISION: i32,
>(
    y_ld_ptr: &[u16],
    u_ld_ptr: &[u16],
    v_ld_ptr: &[u16],
    rgba: &mut [u8],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    unsafe {
        neon_yuv_p16_to_rgba_row_impl::<
            DESTINATION_CHANNELS,
            SAMPLING,
            ENDIANNESS,
            BYTES_POSITION,
            BIT_DEPTH,
            PRECISION,
        >(y_ld_ptr, u_ld_ptr, v_ld_ptr, rgba, range, transform);
    }
}

#[target_feature(enable = "neon")]
unsafe fn neon_yuv_p16_to_rgba_row_impl<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
    const PRECISION: i32,
>(
    y_ld_ptr: &[u16],
    u_ld_ptr: &[u16],
    v_ld_ptr: &[u16],
    rgba: &mut [u8],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    let destination_channels: YuvSourceChannels = DESTINATION_CHANNELS.into();
    let channels = destination_channels.get_channels_count();
    let chroma_subsampling: YuvChromaSubsampling = SAMPLING.into();

    let y_corr = vdupq_n_u16(range.bias_y as u16);
    let uv_corr = vdupq_n_s16(range.bias_uv as i16);

    let v_weights = weights(transform);

    let v_alpha = vdup_n_u8(255u8);
    let x = if chroma_subsampling != YuvChromaSubsampling::Yuv444 {
        subsampled::<DESTINATION_CHANNELS, ENDIANNESS, BYTES_POSITION, BIT_DEPTH, 1>(
            [y_ld_ptr],
            Planes::Planar(u_ld_ptr, v_ld_ptr),
            [rgba],
            y_corr,
            uv_corr,
            v_weights,
        )
    } else {
        0
    };
    let y_ld_ptr = &y_ld_ptr[x..];
    let u_ld_ptr = &u_ld_ptr[x / 2..];
    let v_ld_ptr = &v_ld_ptr[x / 2..];
    let rgba = &mut rgba[x * channels..];

    let y_chunks = y_ld_ptr.chunks_exact(8);

    // For chroma, chunk size depends on subsampling
    let uv_chunk_size = match chroma_subsampling {
        YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => 4,
        YuvChromaSubsampling::Yuv444 => 8,
    };

    let u_chunks = u_ld_ptr.chunks_exact(uv_chunk_size);
    let v_chunks = v_ld_ptr.chunks_exact(uv_chunk_size);

    let dst_chunks = rgba.chunks_exact_mut(8 * channels);

    let remainder_y = y_chunks.remainder();
    // The tail's chroma starts where the luma chunks stop. With 4:2:0 and 4:2:2, an odd
    // width one short of a full luma chunk leaves a full chroma chunk that the loop below
    // never reaches, so the chroma chunks' own remainder is empty.
    let uv_tail_start = y_chunks.len() * uv_chunk_size;
    let remainder_u = &u_ld_ptr[uv_tail_start..];
    let remainder_v = &v_ld_ptr[uv_tail_start..];

    for (((y_chunk, u_chunk), v_chunk), dst_chunk) in
        y_chunks.zip(u_chunks).zip(v_chunks).zip(dst_chunks)
    {
        let y_values: int16x8_t = vreinterpretq_s16_u16(vqsubq_u16(
            vreinterpretq_u16_s16(vldq_s16_endian::<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(
                y_chunk.as_ptr(),
            )),
            y_corr,
        ));

        let u_high: int16x4_t;
        let v_high: int16x4_t;
        let u_low: int16x4_t;
        let v_low: int16x4_t;

        if chroma_subsampling == YuvChromaSubsampling::Yuv444 {
            let mut u_values_l =
                vldq_s16_endian::<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(u_chunk.as_ptr());
            let mut v_values_l =
                vldq_s16_endian::<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(v_chunk.as_ptr());

            u_values_l = vsubq_s16(u_values_l, uv_corr);
            v_values_l = vsubq_s16(v_values_l, uv_corr);

            u_high = vget_high_s16(u_values_l);
            u_low = vget_low_s16(u_values_l);
            v_high = vget_high_s16(v_values_l);
            v_low = vget_low_s16(v_values_l);
        } else {
            let mut u_values_l =
                vld_s16_endian::<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(u_chunk.as_ptr());
            let mut v_values_l =
                vld_s16_endian::<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(v_chunk.as_ptr());
            u_values_l = vsub_s16(u_values_l, vget_low_s16(uv_corr));
            v_values_l = vsub_s16(v_values_l, vget_low_s16(uv_corr));

            u_high = vzip2_s16(u_values_l, u_values_l);
            v_high = vzip2_s16(v_values_l, v_values_l);

            u_low = vzip1_s16(u_values_l, u_values_l);
            v_low = vzip1_s16(v_values_l, v_values_l);
        }

        let (r_values, g_values, b_values) = convert_8::<BIT_DEPTH, PRECISION, false>(
            y_values,
            vcombine_s16(u_low, u_high),
            vcombine_s16(v_low, v_high),
            v_weights,
        );
        neon_store_half_rgb8::<DESTINATION_CHANNELS>(
            dst_chunk.as_mut_ptr(),
            r_values,
            g_values,
            b_values,
            v_alpha,
        );
    }

    let dst_chunks = rgba.chunks_exact_mut(8 * channels).into_remainder();

    if !remainder_y.is_empty() {
        let diff = remainder_y.len();
        assert!(diff <= 8);

        let mut y_buffer: [u16; 8] = [0; 8];
        let mut u_buffer: [u16; 8] = [0; 8];
        let mut v_buffer: [u16; 8] = [0; 8];

        let mut rgba: [u8; 8 * 4] = [0; 8 * 4];
        let (cut_rgba, _) = rgba.split_at_mut(channels * 8);

        y_buffer[..diff].copy_from_slice(remainder_y);
        match chroma_subsampling {
            YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => {
                let uv_size = diff.div_ceil(2);
                u_buffer[..uv_size].copy_from_slice(&remainder_u[..uv_size]);
                v_buffer[..uv_size].copy_from_slice(&remainder_v[..uv_size]);
            }
            YuvChromaSubsampling::Yuv444 => {
                u_buffer[..diff].copy_from_slice(remainder_u);
                v_buffer[..diff].copy_from_slice(remainder_v);
            }
        }

        neon_yuv_p16_to_rgba_row_impl::<
            DESTINATION_CHANNELS,
            SAMPLING,
            ENDIANNESS,
            BYTES_POSITION,
            BIT_DEPTH,
            PRECISION,
        >(&y_buffer, &u_buffer, &v_buffer, cut_rgba, range, transform);

        dst_chunks.copy_from_slice(&cut_rgba[..dst_chunks.len()]);
    }
}

#[inline(always)]
pub(super) unsafe fn convert_8<const DEPTH: usize, const PRECISION: i32, const BIPLANAR: bool>(
    y: int16x8_t,
    u: int16x8_t,
    v: int16x8_t,
    w: int16x8_t,
) -> (uint8x8_t, uint8x8_t, uint8x8_t) {
    let yl = vmull_laneq_s16::<0>(vget_low_s16(y), w);
    let yh = vmull_high_laneq_s16::<0>(y, w);
    let rl = vmlal_laneq_s16::<1>(yl, vget_low_s16(v), w);
    let rh = vmlal_high_laneq_s16::<1>(yh, v, w);
    let bl = vmlal_laneq_s16::<2>(yl, vget_low_s16(u), w);
    let bh = vmlal_high_laneq_s16::<2>(yh, u, w);
    let gl = vmlal_laneq_s16::<3>(yl, vget_low_s16(v), w);
    let gh = vmlal_high_laneq_s16::<3>(yh, v, w);
    let gl = vmlal_laneq_s16::<4>(gl, vget_low_s16(u), w);
    let gh = vmlal_high_laneq_s16::<4>(gh, u, w);
    let pack = |lo, hi| narrow::<DEPTH, PRECISION>(lo, hi, BIPLANAR && DEPTH == 12);
    (pack(rl, rh), pack(gl, gh), pack(bl, bh))
}

#[inline(always)]
unsafe fn narrow<const DEPTH: usize, const PRECISION: i32>(
    lo: int32x4_t,
    hi: int32x4_t,
    direct: bool,
) -> uint8x8_t {
    if direct {
        // A 17-bit narrowing shift is unavailable. Drop the 13 fractional
        // bits first and round only the final four bits for P012/P212/P412.
        let words = vcombine_s16(vshrn_n_s32::<PRECISION>(lo), vshrn_n_s32::<PRECISION>(hi));
        return vqrshrun_n_s16::<4>(words);
    }
    // Round to the original component depth before discarding low bits.
    let words = vcombine_u16(
        vqrshrun_n_s32::<PRECISION>(lo),
        vqrshrun_n_s32::<PRECISION>(hi),
    );
    vpackq_n_shift16::<DEPTH>(words)
}

#[inline(always)]
pub(super) unsafe fn weights(transform: &CbCrInverseTransform<i32>) -> int16x8_t {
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

    vld1q_s16(weights_arr.as_ptr())
}

pub(crate) fn neon_yuv_p16_to_rgba8_420<
    const DEST: u8,
    const ENDIAN: u8,
    const POS: u8,
    const DEPTH: usize,
>(
    y: [&[u16]; 2],
    u: &[u16],
    v: &[u16],
    dst: [&mut [u8]; 2],
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    let channels = YuvSourceChannels::from(DEST).get_channels_count();
    unsafe {
        let [d0, d1] = dst;
        let x = subsampled::<DEST, ENDIAN, POS, DEPTH, 2>(
            y,
            Planes::Planar(u, v),
            [d0, d1],
            vdupq_n_u16(range.bias_y as u16),
            vdupq_n_s16(range.bias_uv as i16),
            weights(t),
        );
        if x < y[0].len() {
            for (y, d) in y.into_iter().zip([d0, d1]) {
                neon_yuv_p16_to_rgba_row_impl::<
                    DEST,
                    { YuvChromaSubsampling::Yuv420 as u8 },
                    ENDIAN,
                    POS,
                    DEPTH,
                    13,
                >(
                    &y[x..],
                    &u[x / 2..],
                    &v[x / 2..],
                    &mut d[x * channels..],
                    range,
                    t,
                );
            }
        }
    }
}

pub(super) enum Planes<'a> {
    Planar(&'a [u16], &'a [u16]),
    Interleaved(&'a [u16]),
}

// Treat the even and odd pixels separately. In 4:2:0 each chroma
// contribution can be applied to four luma samples before narrowing.
#[inline(always)]
pub(super) unsafe fn subsampled<
    const DEST: u8,
    const ENDIAN: u8,
    const POS: u8,
    const DEPTH: usize,
    const ROWS: usize,
>(
    ys: [&[u16]; ROWS],
    planes: Planes,
    dst: [&mut [u8]; ROWS],
    bias: uint16x8_t,
    uv_corr: int16x8_t,
    w: int16x8_t,
) -> usize {
    let channels = YuvSourceChannels::from(DEST).get_channels_count();
    let mut x = 0;
    while x + 16 <= ys[0].len() {
        let (u, v) = match planes {
            Planes::Planar(us, vs) => (
                vldq_s16_endian::<ENDIAN, POS, DEPTH>(us.as_ptr().add(x / 2)),
                vldq_s16_endian::<ENDIAN, POS, DEPTH>(vs.as_ptr().add(x / 2)),
            ),
            Planes::Interleaved(uv) => {
                let pair = vld2q_u16(uv.as_ptr().add(x));
                (
                    vreinterpretq_s16_u16(super::utils::vfrommsbq_u16::<DEPTH>(pair.0)),
                    vreinterpretq_s16_u16(super::utils::vfrommsbq_u16::<DEPTH>(pair.1)),
                )
            }
        };
        let u = vsubq_s16(u, uv_corr);
        let v = vsubq_s16(v, uv_corr);
        let rl = vmull_laneq_s16::<1>(vget_low_s16(v), w);
        let rh = vmull_high_laneq_s16::<1>(v, w);
        let bl = vmull_laneq_s16::<2>(vget_low_s16(u), w);
        let bh = vmull_high_laneq_s16::<2>(u, w);
        let gl = vmull_laneq_s16::<3>(vget_low_s16(v), w);
        let gh = vmull_high_laneq_s16::<3>(v, w);
        let gl = vmlal_laneq_s16::<4>(gl, vget_low_s16(u), w);
        let gh = vmlal_high_laneq_s16::<4>(gh, u, w);

        for i in 0..ROWS {
            let y = vld2q_u16(ys[i].as_ptr().add(x));
            let mut a = y.0;
            let mut b = y.1;
            #[cfg(all(feature = "big_endian", target_endian = "little"))]
            if crate::yuv_support::YuvEndianness::from(ENDIAN)
                == crate::yuv_support::YuvEndianness::BigEndian
            {
                a = vreinterpretq_u16_u8(vrev16q_u8(vreinterpretq_u8_u16(a)));
                b = vreinterpretq_u16_u8(vrev16q_u8(vreinterpretq_u8_u16(b)));
            }
            if crate::yuv_support::YuvBytesPacking::from(POS)
                == crate::yuv_support::YuvBytesPacking::MostSignificantBytes
            {
                a = super::utils::vfrommsbq_u16::<DEPTH>(a);
                b = super::utils::vfrommsbq_u16::<DEPTH>(b);
            }
            let direct = DEPTH == 12 && matches!(planes, Planes::Interleaved(_));
            let luma = |x| {
                vreinterpretq_s16_u16(if direct {
                    vsubq_u16(x, bias)
                } else {
                    vqsubq_u16(x, bias)
                })
            };
            let a = luma(a);
            let b = luma(b);
            let y0 = (
                vmull_laneq_s16::<0>(vget_low_s16(a), w),
                vmull_high_laneq_s16::<0>(a, w),
            );
            let y1 = (
                vmull_laneq_s16::<0>(vget_low_s16(b), w),
                vmull_high_laneq_s16::<0>(b, w),
            );
            let r = pack_pairs::<DEPTH>(y0, y1, direct, rl, rh);
            let g = pack_pairs::<DEPTH>(y0, y1, direct, gl, gh);
            let b = pack_pairs::<DEPTH>(y0, y1, direct, bl, bh);
            super::utils::neon_store_rgb8::<DEST>(
                dst[i].as_mut_ptr().add(x * channels),
                r,
                g,
                b,
                vdupq_n_u8(255),
            );
        }
        x += 16;
    }
    x
}

#[inline(always)]
unsafe fn pack_pairs<const DEPTH: usize>(
    y0: (int32x4_t, int32x4_t),
    y1: (int32x4_t, int32x4_t),
    direct: bool,
    lo: int32x4_t,
    hi: int32x4_t,
) -> uint8x16_t {
    let a = narrow::<DEPTH, 13>(vaddq_s32(y0.0, lo), vaddq_s32(y0.1, hi), direct);
    let b = narrow::<DEPTH, 13>(vaddq_s32(y1.0, lo), vaddq_s32(y1.1, hi), direct);
    let indices = vld1q_u8([0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15].as_ptr());
    vqtbl1q_u8(vcombine_u8(a, b), indices)
}
