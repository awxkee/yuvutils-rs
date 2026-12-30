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
    _mm256_interleave_rgba, _mm256_store_interleave_rgb_for_yuv, _mm256_store_shr_epi16_epi8,
    avx2_pack_u16,
};
use super::yuv_p16_to_rgb16::{Chroma, Transform};
use crate::yuv_support::{
    CbCrInverseTransform, YuvChromaRange, YuvChromaSubsampling, YuvSourceChannels,
};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub(crate) fn avx_yuv_p16_to_rgba8_row<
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
    bgra: &mut [u8],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    unsafe {
        avx_yuv_p16_to_rgba_row8_impl::<
            DESTINATION_CHANNELS,
            SAMPLING,
            ENDIANNESS,
            BYTES_POSITION,
            BIT_DEPTH,
            PRECISION,
        >(y_plane, u_plane, v_plane, bgra, range, transform)
    }
}

#[inline(always)]
unsafe fn store<
    const DESTINATION_CHANNELS: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
>(
    coeff: &Transform<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>,
    src: *const u16,
    dst: *mut u8,
    [c0, c1]: [Chroma; 2],
) {
    let destination_channels = YuvSourceChannels::from(DESTINATION_CHANNELS);
    let v_alpha = _mm256_set1_epi8(-1);
    let (r_vals0, g_vals0, b_vals0) = coeff.rgb::<true>(src, c0);
    let (r_vals1, g_vals1, b_vals1) = coeff.rgb::<true>(src.add(16), c1);

    let pack = |lo, hi| {
        let lo = _mm256_store_shr_epi16_epi8::<BIT_DEPTH>(lo);
        let hi = _mm256_store_shr_epi16_epi8::<BIT_DEPTH>(hi);
        if destination_channels.has_alpha() {
            _mm256_packus_epi16(lo, hi)
        } else {
            avx2_pack_u16(lo, hi)
        }
    };
    let r = pack(r_vals0, r_vals1);
    let g = pack(g_vals0, g_vals1);
    let b = pack(b_vals0, b_vals1);

    if destination_channels.has_alpha() {
        // PACK keeps groups of eight pixels in order 0, 2, 1, 3.
        // Swap the middle stores instead of permuting all three channels.
        let (r, b) = if destination_channels == YuvSourceChannels::Bgra {
            (b, r)
        } else {
            (r, b)
        };
        let (p0, p2, p1, p3) = _mm256_interleave_rgba(r, g, b, v_alpha);
        _mm256_storeu_si256(dst.cast(), p0);
        _mm256_storeu_si256(dst.add(32).cast(), p1);
        _mm256_storeu_si256(dst.add(64).cast(), p2);
        _mm256_storeu_si256(dst.add(96).cast(), p3);
    } else {
        _mm256_store_interleave_rgb_for_yuv::<DESTINATION_CHANNELS>(dst, r, g, b, v_alpha);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx_yuv_p16_to_rgba_row8_impl<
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
    bgra: &mut [u8],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    let destination_channels: YuvSourceChannels = DESTINATION_CHANNELS.into();
    let channels = destination_channels.get_channels_count();
    let chroma_subsampling: YuvChromaSubsampling = SAMPLING.into();
    let coeff = Transform::<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>::new(range, transform);

    // For chroma, chunk size depends on subsampling
    let uv_chunk_size = match chroma_subsampling {
        YuvChromaSubsampling::Yuv420 | YuvChromaSubsampling::Yuv422 => 16,
        YuvChromaSubsampling::Yuv444 => 32,
    };

    let y_chunks = y_plane.chunks_exact(32);

    let u_chunks = u_plane.chunks_exact(uv_chunk_size);
    let v_chunks = v_plane.chunks_exact(uv_chunk_size);

    let dst_chunks = bgra.chunks_exact_mut(32 * channels);

    let remainder_y = y_chunks.remainder();
    // The tail's chroma starts where the luma chunks stop. With 4:2:0 and 4:2:2, an odd
    // width one short of a full luma chunk leaves a full chroma chunk that the loop below
    // never reaches, so the chroma chunks' own remainder is empty.
    let uv_tail_start = y_chunks.len() * uv_chunk_size;
    let remainder_u = &u_plane[uv_tail_start..];
    let remainder_v = &v_plane[uv_tail_start..];

    for (((y_chunk, u_chunk), v_chunk), dst_chunk) in
        y_chunks.zip(u_chunks).zip(v_chunks).zip(dst_chunks)
    {
        let chroma = coeff.chroma32(
            u_chunk.as_ptr(),
            v_chunk.as_ptr(),
            chroma_subsampling != YuvChromaSubsampling::Yuv444,
        );
        store::<DESTINATION_CHANNELS, ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(
            &coeff,
            y_chunk.as_ptr(),
            dst_chunk.as_mut_ptr(),
            chroma,
        );
    }

    let dst_chunks = bgra.chunks_exact_mut(32 * channels).into_remainder();

    if !remainder_y.is_empty() {
        let diff = remainder_y.len();
        assert!(diff <= 32);

        let mut y_buffer: [u16; 32] = [0; 32];
        let mut u_buffer: [u16; 32] = [0; 32];
        let mut v_buffer: [u16; 32] = [0; 32];

        let mut rgba: [u8; 32 * 4] = [0; 32 * 4];
        let (cut_rgba, _) = rgba.split_at_mut(channels * 32);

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

        avx_yuv_p16_to_rgba_row8_impl::<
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

pub(crate) fn avx_yuv_p16_to_rgba8_420<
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
    unsafe { avx_420::<DEST, ENDIAN, POS, DEPTH>(y, u, v, dst, range, t) }
}

#[target_feature(enable = "avx2")]
unsafe fn avx_420<
    const DESTINATION_CHANNELS: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
>(
    y: [&[u16]; 2],
    u: &[u16],
    v: &[u16],
    dst: [&mut [u8]; 2],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
) {
    let destination_channels = YuvSourceChannels::from(DESTINATION_CHANNELS);
    let channels = destination_channels.get_channels_count();

    let coeff = Transform::<ENDIANNESS, BYTES_POSITION, BIT_DEPTH>::new(range, transform);
    let width = y[0].len();
    let mut x = 0;

    while x + 32 <= width {
        let chroma = coeff.chroma32(u.as_ptr().add(x / 2), v.as_ptr().add(x / 2), true);
        for i in 0..2 {
            store::<DESTINATION_CHANNELS, ENDIANNESS, BYTES_POSITION, BIT_DEPTH>(
                &coeff,
                y[i].as_ptr().add(x),
                dst[i].as_mut_ptr().add(x * channels),
                chroma,
            );
        }
        x += 32;
    }
    if x < width {
        for i in 0..2 {
            avx_yuv_p16_to_rgba_row8_impl::<
                DESTINATION_CHANNELS,
                { YuvChromaSubsampling::Yuv420 as u8 },
                ENDIANNESS,
                BYTES_POSITION,
                BIT_DEPTH,
                13,
            >(
                &y[i][x..],
                &u[x / 2..],
                &v[x / 2..],
                &mut dst[i][x * channels..],
                range,
                transform,
            );
        }
    }
}
