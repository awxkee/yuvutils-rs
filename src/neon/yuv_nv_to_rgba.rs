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
use super::yuv_to_rgba::convert_16;
use crate::internals::ProcessedOffset;
use crate::yuv_support::{
    CbCrInverseTransform, YuvChromaRange, YuvChromaSubsampling, YuvNVOrder, YuvSourceChannels,
};
use std::arch::aarch64::*;

#[cfg(feature = "rdm")]
#[target_feature(enable = "rdm")]
pub(crate) unsafe fn neon_yuv_nv_to_rgba_row_rdm<
    const UV_ORDER: u8,
    const DESTINATION_CHANNELS: u8,
    const YUV_CHROMA_SAMPLING: u8,
    const FULL: bool,
>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y_plane: &[u8],
    uv_plane: &[u8],
    rgba: &mut [u8],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    neon_yuv_nv_to_rgba_row_impl::<UV_ORDER, DESTINATION_CHANNELS, YUV_CHROMA_SAMPLING, FULL, true>(
        range, transform, y_plane, uv_plane, rgba, start_cx, start_ux, width,
    )
}

pub(crate) unsafe fn neon_yuv_nv_to_rgba_row<
    const UV_ORDER: u8,
    const DESTINATION_CHANNELS: u8,
    const YUV_CHROMA_SAMPLING: u8,
    const FULL: bool,
>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y_plane: &[u8],
    uv_plane: &[u8],
    rgba: &mut [u8],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    neon_yuv_nv_to_rgba_row_impl::<UV_ORDER, DESTINATION_CHANNELS, YUV_CHROMA_SAMPLING, FULL, false>(
        range, transform, y_plane, uv_plane, rgba, start_cx, start_ux, width,
    )
}

#[inline(always)]
unsafe fn neon_yuv_nv_to_rgba_row_impl<
    const UV_ORDER: u8,
    const DESTINATION_CHANNELS: u8,
    const YUV_CHROMA_SAMPLING: u8,
    const FULL: bool,
    const R: bool,
>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y_plane: &[u8],
    uv_plane: &[u8],
    rgba: &mut [u8],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    let destination_channels: YuvSourceChannels = DESTINATION_CHANNELS.into();
    let chroma_subsampling: YuvChromaSubsampling = YUV_CHROMA_SAMPLING.into();
    let channels = destination_channels.get_channels_count();

    let uv_ptr = uv_plane.as_ptr();

    let y_corr = vdupq_n_u8(range.bias_y as u8);
    let uv_corr = vdupq_n_u8(range.bias_uv as u8);

    let mut cx = start_cx;
    let mut ux = start_ux;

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

    let halved = chroma_subsampling != YuvChromaSubsampling::Yuv444;
    while cx + 16 <= width {
        let (u, v) = load_uv_16::<UV_ORDER>(uv_ptr.add(ux), uv_corr, halved, false);
        convert_16::<DESTINATION_CHANNELS, FULL, R>(
            rgba.as_mut_ptr().add(cx * channels),
            vld1q_u8(y_plane.as_ptr().add(cx)),
            u,
            v,
            y_corr,
            v_weights,
        );
        cx += 16;
        ux += if halved { 16 } else { 32 };
    }
    if cx < width {
        let n = width - cx;
        let uv_n = if halved { n.div_ceil(2) * 2 } else { n * 2 };
        if cx > start_cx {
            // Recompute the last full block in place. All loads and stores
            // stay inside the active row even with no trailing padding.
            cx = width - 16;
            let (u, v) = load_uv_16::<UV_ORDER>(
                uv_ptr.add(ux + uv_n - if halved { 16 } else { 32 }),
                uv_corr,
                halved,
                n % 2 != 0,
            );
            convert_16::<DESTINATION_CHANNELS, FULL, R>(
                rgba.as_mut_ptr().add(cx * channels),
                vld1q_u8(y_plane.as_ptr().add(cx)),
                u,
                v,
                y_corr,
                v_weights,
            );
        } else {
            let mut uv_buf = [0; 32];
            let mut y_buf = [0; 16];
            let mut dst = [0; 16 * 4];
            uv_buf[..uv_n].copy_from_slice(&uv_plane[ux..ux + uv_n]);
            y_buf[..n].copy_from_slice(&y_plane[cx..width]);
            let (u, v) = load_uv_16::<UV_ORDER>(uv_buf.as_ptr(), uv_corr, halved, false);
            convert_16::<DESTINATION_CHANNELS, FULL, R>(
                dst.as_mut_ptr(),
                vld1q_u8(y_buf.as_ptr()),
                u,
                v,
                y_corr,
                v_weights,
            );
            rgba[cx * channels..width * channels].copy_from_slice(&dst[..n * channels]);
        }
        cx = width;
        ux += uv_n;
    }
    ProcessedOffset { cx, ux }
}

#[inline(always)]
pub(super) unsafe fn load_uv_16<const UV_ORDER: u8>(
    ptr: *const u8,
    bias: uint8x16_t,
    halved: bool,
    odd_start: bool,
) -> (int8x16_t, int8x16_t) {
    let (even, odd) = if halved {
        // Transposing a vector with itself duplicates each even or odd byte.
        // One 16-byte load supplies eight chroma pairs for 16 luma samples.
        let uv = vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(ptr), bias));
        // The overlapping final block of an odd row spans nine pairs.
        // Stagger the inputs by one pair to produce U0 U1 U1 U2 ... U7 U8.
        let first = if odd_start {
            vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(ptr.sub(2)), bias))
        } else {
            uv
        };
        (vtrn1q_s8(first, uv), vtrn2q_s8(first, uv))
    } else {
        let uv = vld2q_u8(ptr);
        (
            vreinterpretq_s8_u8(vsubq_u8(uv.0, bias)),
            vreinterpretq_s8_u8(vsubq_u8(uv.1, bias)),
        )
    };
    if YuvNVOrder::from(UV_ORDER) == YuvNVOrder::VU {
        (odd, even)
    } else {
        (even, odd)
    }
}
