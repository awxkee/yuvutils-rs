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

use super::yuv_nv_to_rgba::load_uv_16;
use super::yuv_to_rgba420::convert_420_16;
use crate::internals::ProcessedOffset;
use crate::yuv_support::{CbCrInverseTransform, YuvChromaRange, YuvSourceChannels};
use std::arch::aarch64::*;

#[cfg(feature = "rdm")]
#[target_feature(enable = "rdm")]
/// Special path for BiPlanar YUV 4:2:0 for aarch64 with RDM available
pub(crate) unsafe fn neon_yuv_nv_to_rgba_row_rdm420<
    const UV_ORDER: u8,
    const DESTINATION_CHANNELS: u8,
    const FULL: bool,
>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y_plane0: &[u8],
    y_plane1: &[u8],
    uv_plane: &[u8],
    rgba0: &mut [u8],
    rgba1: &mut [u8],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    neon_yuv_nv_to_rgba_row_h_impl::<UV_ORDER, DESTINATION_CHANNELS, FULL, true>(
        range, transform, y_plane0, y_plane1, uv_plane, rgba0, rgba1, start_cx, start_ux, width,
    )
}

pub(crate) unsafe fn neon_yuv_nv_to_rgba_row420<
    const UV_ORDER: u8,
    const DESTINATION_CHANNELS: u8,
    const FULL: bool,
>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y_plane0: &[u8],
    y_plane1: &[u8],
    uv_plane: &[u8],
    rgba0: &mut [u8],
    rgba1: &mut [u8],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    neon_yuv_nv_to_rgba_row_h_impl::<UV_ORDER, DESTINATION_CHANNELS, FULL, false>(
        range, transform, y_plane0, y_plane1, uv_plane, rgba0, rgba1, start_cx, start_ux, width,
    )
}

#[inline(always)]
unsafe fn neon_yuv_nv_to_rgba_row_h_impl<
    const UV_ORDER: u8,
    const DESTINATION_CHANNELS: u8,
    const FULL: bool,
    const R: bool,
>(
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
    y_plane0: &[u8],
    y_plane1: &[u8],
    uv_plane: &[u8],
    rgba0: &mut [u8],
    rgba1: &mut [u8],
    start_cx: usize,
    start_ux: usize,
    width: usize,
) -> ProcessedOffset {
    let destination_channels: YuvSourceChannels = DESTINATION_CHANNELS.into();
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
        transform.g_coeff_1 as i16,
        transform.g_coeff_2 as i16,
        0,
        0,
        0,
    ];

    let v_weights = vld1q_s16(weights_arr.as_ptr());

    while cx + 16 <= width {
        let (u, v) = load_uv_16::<UV_ORDER>(uv_ptr.add(ux), uv_corr, true, false);
        convert_420_16::<DESTINATION_CHANNELS, FULL, R>(
            rgba0.as_mut_ptr().add(cx * channels),
            rgba1.as_mut_ptr().add(cx * channels),
            vld1q_u8(y_plane0.as_ptr().add(cx)),
            vld1q_u8(y_plane1.as_ptr().add(cx)),
            u,
            v,
            y_corr,
            v_weights,
        );
        cx += 16;
        ux += 16;
    }
    if cx < width {
        let n = width - cx;
        let uv_n = n.div_ceil(2) * 2;
        if cx > start_cx {
            // Recompute the last full block in place. All loads and stores
            // stay inside the active row even with no trailing padding.
            cx = width - 16;
            let (u, v) =
                load_uv_16::<UV_ORDER>(uv_ptr.add(ux + uv_n - 16), uv_corr, true, n % 2 != 0);
            convert_420_16::<DESTINATION_CHANNELS, FULL, R>(
                rgba0.as_mut_ptr().add(cx * channels),
                rgba1.as_mut_ptr().add(cx * channels),
                vld1q_u8(y_plane0.as_ptr().add(cx)),
                vld1q_u8(y_plane1.as_ptr().add(cx)),
                u,
                v,
                y_corr,
                v_weights,
            );
        } else {
            let mut uv_buf = [0; 16];
            let mut y0 = [0; 16];
            let mut y1 = [0; 16];
            let mut dst0 = [0; 16 * 4];
            let mut dst1 = [0; 16 * 4];
            uv_buf[..uv_n].copy_from_slice(&uv_plane[ux..ux + uv_n]);
            y0[..n].copy_from_slice(&y_plane0[cx..width]);
            y1[..n].copy_from_slice(&y_plane1[cx..width]);
            let (u, v) = load_uv_16::<UV_ORDER>(uv_buf.as_ptr(), uv_corr, true, false);
            convert_420_16::<DESTINATION_CHANNELS, FULL, R>(
                dst0.as_mut_ptr(),
                dst1.as_mut_ptr(),
                vld1q_u8(y0.as_ptr()),
                vld1q_u8(y1.as_ptr()),
                u,
                v,
                y_corr,
                v_weights,
            );
            rgba0[cx * channels..width * channels].copy_from_slice(&dst0[..n * channels]);
            rgba1[cx * channels..width * channels].copy_from_slice(&dst1[..n * channels]);
        }
        cx = width;
        ux += uv_n;
    }
    ProcessedOffset { cx, ux }
}
