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
use crate::images::projected_rgba_plane_mut;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use crate::neon::neon_yuv_p16_to_rgba_row;
use crate::numerics::to_ne;
use crate::yuv_error::check_rgba_destination;
use crate::yuv_support::{
    get_yuv_range, search_inverse_transform, CbCrInverseTransform, YuvBytesPacking, YuvChromaRange,
    YuvChromaSubsampling, YuvEndianness, YuvRange, YuvSourceChannels, YuvStandardMatrix,
};
use crate::{YuvError, YuvPlanarImage};
#[cfg(feature = "rayon")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
#[cfg(feature = "rayon")]
use rayon::prelude::{ParallelSlice, ParallelSliceMut};

type RowHandler = fn(
    y_ld_ptr: &[u16],
    u_ld_ptr: &[u16],
    v_ld_ptr: &[u16],
    rgba: &mut [u8],
    range: &YuvChromaRange,
    transform: &CbCrInverseTransform<i32>,
);

type PairHandler =
    fn([&[u16]; 2], &[u16], &[u16], [&mut [u8]; 2], &YuvChromaRange, &CbCrInverseTransform<i32>);

fn pair_handler<const DEST: u8, const ENDIAN: u8, const POS: u8, const DEPTH: usize>(
) -> Option<PairHandler> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        Some(crate::neon::neon_yuv_p16_to_rgba8_420::<DEST, ENDIAN, POS, DEPTH>)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx"))]
        {
            // Keep the selected AVX-512 row implementation when available.
            #[cfg(feature = "nightly_avx512")]
            if std::arch::is_x86_feature_detected!("avx512bw") {
                return None;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return Some(crate::avx2::avx_yuv_p16_to_rgba8_420::<DEST, ENDIAN, POS, DEPTH>);
            }
        }
        None
    }
}

fn make_simd_row_executor<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
    const PRECISION: i32,
>() -> Option<RowHandler> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        {
            #[cfg(feature = "nightly_avx512")]
            if std::arch::is_x86_feature_detected!("avx512bw") {
                use crate::avx512bw::avx512_yuv_p16_to_rgba8_row;
                if std::arch::is_x86_feature_detected!("avx512vbmi") {
                    return Some(
                        avx512_yuv_p16_to_rgba8_row::<
                            DESTINATION_CHANNELS,
                            SAMPLING,
                            ENDIANNESS,
                            BYTES_POSITION,
                            BIT_DEPTH,
                            PRECISION,
                            true,
                        >,
                    );
                } else {
                    return Some(
                        avx512_yuv_p16_to_rgba8_row::<
                            DESTINATION_CHANNELS,
                            SAMPLING,
                            ENDIANNESS,
                            BYTES_POSITION,
                            BIT_DEPTH,
                            PRECISION,
                            false,
                        >,
                    );
                }
            }
            #[cfg(feature = "avx")]
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::avx2::avx_yuv_p16_to_rgba8_row;
                return Some(
                    avx_yuv_p16_to_rgba8_row::<
                        DESTINATION_CHANNELS,
                        SAMPLING,
                        ENDIANNESS,
                        BYTES_POSITION,
                        BIT_DEPTH,
                        PRECISION,
                    >,
                );
            }
            #[cfg(feature = "sse")]
            if std::arch::is_x86_feature_detected!("sse4.1") {
                use crate::sse::sse_yuv_p16_to_rgba8_row;

                return Some(
                    sse_yuv_p16_to_rgba8_row::<
                        DESTINATION_CHANNELS,
                        SAMPLING,
                        ENDIANNESS,
                        BYTES_POSITION,
                        BIT_DEPTH,
                        PRECISION,
                    >,
                );
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        Some(
            neon_yuv_p16_to_rgba_row::<
                DESTINATION_CHANNELS,
                SAMPLING,
                ENDIANNESS,
                BYTES_POSITION,
                BIT_DEPTH,
                PRECISION,
            >,
        )
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        None
    }
}

fn yuv_p16_to_image_ant<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const ENDIANNESS: u8,
    const BYTES_POSITION: u8,
    const BIT_DEPTH: usize,
>(
    image: &YuvPlanarImage<u16>,
    rgba: &mut [u8],
    rgba_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let dst_chans: YuvSourceChannels = DESTINATION_CHANNELS.into();
    let channels = dst_chans.get_channels_count();

    let chroma_subsampling: YuvChromaSubsampling = SAMPLING.into();

    assert!(
        BIT_DEPTH == 10 || BIT_DEPTH == 12,
        "YUV16 -> RGB8 implemented only 10 and 12 bit depth"
    );

    image.check_constraints(chroma_subsampling)?;
    check_rgba_destination(rgba, rgba_stride, image.width, image.height, channels)?;

    let chroma_range = get_yuv_range(BIT_DEPTH as u32, range);
    let kr_kb = matrix.get_kr_kb();
    const PRECISION: i32 = 13;
    let i_transform =
        search_inverse_transform(13, BIT_DEPTH as u32, range, matrix, chroma_range, kr_kb);
    let cr_coef = i_transform.cr_coef;
    let cb_coef = i_transform.cb_coef;
    let y_coef = i_transform.y_coef;
    let g_coef_1 = i_transform.g_coeff_1;
    let g_coef_2 = i_transform.g_coeff_2;

    let bias_y = chroma_range.bias_y as i32;
    let bias_uv = chroma_range.bias_uv as i32;

    let msb_shift = (16 - BIT_DEPTH) as i32;

    #[inline(always)]
    /// Saturating rounding shift right against bit depth
    fn qrshr<const BIT_DEPTH: usize>(val: i32) -> i32 {
        let total_shift = PRECISION + (BIT_DEPTH as i32 - 8);
        let rounding: i32 = 1 << (total_shift - 1);
        ((val + rounding) >> total_shift).clamp(0, u8::MAX as i32)
    }

    let wide_row_handler = make_simd_row_executor::<
        DESTINATION_CHANNELS,
        SAMPLING,
        ENDIANNESS,
        BYTES_POSITION,
        BIT_DEPTH,
        PRECISION,
    >();

    let process_halved_chroma_row = |y_plane: &[u16],
                                     u_plane: &[u16],
                                     v_plane: &[u16],
                                     rgba: &mut [u8]| {
        if let Some(handler) = wide_row_handler {
            return handler(y_plane, u_plane, v_plane, rgba, &chroma_range, &i_transform);
        }

        for (((rgba, y_src), &u_src), &v_src) in rgba
            .chunks_exact_mut(channels * 2)
            .zip(y_plane.chunks_exact(2))
            .zip(u_plane.iter())
            .zip(v_plane.iter())
        {
            let y_value0 =
                (to_ne::<ENDIANNESS, BYTES_POSITION>(y_src[0], msb_shift) as i32 - bias_y) * y_coef;
            let cb_value = to_ne::<ENDIANNESS, BYTES_POSITION>(u_src, msb_shift) as i32 - bias_uv;
            let cr_value = to_ne::<ENDIANNESS, BYTES_POSITION>(v_src, msb_shift) as i32 - bias_uv;

            let r0 = qrshr::<BIT_DEPTH>(y_value0 + cr_coef * cr_value);
            let b0 = qrshr::<BIT_DEPTH>(y_value0 + cb_coef * cb_value);
            let g0 = qrshr::<BIT_DEPTH>(y_value0 - g_coef_1 * cr_value - g_coef_2 * cb_value);

            let rgba0 = &mut rgba[..channels];

            rgba0[dst_chans.get_r_channel_offset()] = r0 as u8;
            rgba0[dst_chans.get_g_channel_offset()] = g0 as u8;
            rgba0[dst_chans.get_b_channel_offset()] = b0 as u8;
            if dst_chans.has_alpha() {
                rgba0[dst_chans.get_a_channel_offset()] = 255;
            }

            let y_value1 =
                (to_ne::<ENDIANNESS, BYTES_POSITION>(y_src[1], msb_shift) as i32 - bias_y) * y_coef;

            let r1 = qrshr::<BIT_DEPTH>(y_value1 + cr_coef * cr_value);
            let b1 = qrshr::<BIT_DEPTH>(y_value1 + cb_coef * cb_value);
            let g1 = qrshr::<BIT_DEPTH>(y_value1 - g_coef_1 * cr_value - g_coef_2 * cb_value);

            let rgba1 = &mut rgba[channels..channels * 2];

            rgba1[dst_chans.get_r_channel_offset()] = r1 as u8;
            rgba1[dst_chans.get_g_channel_offset()] = g1 as u8;
            rgba1[dst_chans.get_b_channel_offset()] = b1 as u8;
            if dst_chans.has_alpha() {
                rgba1[dst_chans.get_a_channel_offset()] = 255;
            }
        }

        if image.width & 1 != 0 {
            let y_value0 = (to_ne::<ENDIANNESS, BYTES_POSITION>(*y_plane.last().unwrap(), msb_shift)
                as i32
                - bias_y)
                * y_coef;
            let cb_value = to_ne::<ENDIANNESS, BYTES_POSITION>(*u_plane.last().unwrap(), msb_shift)
                as i32
                - bias_uv;
            let cr_value = to_ne::<ENDIANNESS, BYTES_POSITION>(*v_plane.last().unwrap(), msb_shift)
                as i32
                - bias_uv;
            let rgba = rgba.chunks_exact_mut(channels).last().unwrap();
            let rgba0 = &mut rgba[..channels];

            let r0 = qrshr::<BIT_DEPTH>(y_value0 + cr_coef * cr_value);
            let b0 = qrshr::<BIT_DEPTH>(y_value0 + cb_coef * cb_value);
            let g0 = qrshr::<BIT_DEPTH>(y_value0 - g_coef_1 * cr_value - g_coef_2 * cb_value);
            rgba0[dst_chans.get_r_channel_offset()] = r0 as u8;
            rgba0[dst_chans.get_g_channel_offset()] = g0 as u8;
            rgba0[dst_chans.get_b_channel_offset()] = b0 as u8;
            if dst_chans.has_alpha() {
                rgba0[dst_chans.get_a_channel_offset()] = 255;
            }
        }
    };

    let (y_plane, u_plane, v_plane) = image.projected_planes(chroma_subsampling);
    let rgba = projected_rgba_plane_mut(rgba, image.width, image.height, rgba_stride, dst_chans);

    if !cfg!(feature = "rayon")
        && image.has_contiguous_rows(chroma_subsampling)
        && rgba_stride as usize == image.width as usize * channels
    {
        if let Some(handler) = wide_row_handler {
            handler(y_plane, u_plane, v_plane, rgba, &chroma_range, &i_transform);
            return Ok(());
        }
    }

    if chroma_subsampling == YuvChromaSubsampling::Yuv444 {
        let iter;
        #[cfg(feature = "rayon")]
        {
            iter = rgba
                .par_chunks_mut(rgba_stride as usize)
                .zip(y_plane.par_chunks(image.y_stride as usize))
                .zip(u_plane.par_chunks(image.u_stride as usize))
                .zip(v_plane.par_chunks(image.v_stride as usize));
        }
        #[cfg(not(feature = "rayon"))]
        {
            iter = rgba
                .chunks_mut(rgba_stride as usize)
                .zip(y_plane.chunks(image.y_stride as usize))
                .zip(u_plane.chunks(image.u_stride as usize))
                .zip(v_plane.chunks(image.v_stride as usize));
        }
        iter.for_each(|(((rgba, y_plane), u_plane), v_plane)| {
            let y_plane = &y_plane[..image.width as usize];
            let u_plane = &u_plane[..image.width as usize];
            let v_plane = &v_plane[..image.width as usize];
            // Row handlers size their tail from `rgba.len()`, so drop the stride padding.
            let rgba = &mut rgba[..image.width as usize * channels];
            if let Some(handler) = wide_row_handler {
                return handler(y_plane, u_plane, v_plane, rgba, &chroma_range, &i_transform);
            }

            for (((rgba, &y_src), &u_src), &v_src) in rgba
                .chunks_exact_mut(channels)
                .zip(y_plane.iter())
                .zip(u_plane.iter())
                .zip(v_plane.iter())
            {
                let y_value = (to_ne::<ENDIANNESS, BYTES_POSITION>(y_src, msb_shift) as i32
                    - bias_y)
                    * y_coef;
                let cb_value =
                    to_ne::<ENDIANNESS, BYTES_POSITION>(u_src, msb_shift) as i32 - bias_uv;
                let cr_value =
                    to_ne::<ENDIANNESS, BYTES_POSITION>(v_src, msb_shift) as i32 - bias_uv;

                let r = qrshr::<BIT_DEPTH>(y_value + cr_coef * cr_value);
                let b = qrshr::<BIT_DEPTH>(y_value + cb_coef * cb_value);
                let g = qrshr::<BIT_DEPTH>(y_value - g_coef_1 * cr_value - g_coef_2 * cb_value);

                rgba[dst_chans.get_r_channel_offset()] = r as u8;
                rgba[dst_chans.get_g_channel_offset()] = g as u8;
                rgba[dst_chans.get_b_channel_offset()] = b as u8;
                if dst_chans.has_alpha() {
                    rgba[dst_chans.get_a_channel_offset()] = 255;
                }
            }
        });
    } else if chroma_subsampling == YuvChromaSubsampling::Yuv422 {
        let iter;
        #[cfg(feature = "rayon")]
        {
            iter = rgba
                .par_chunks_mut(rgba_stride as usize)
                .zip(y_plane.par_chunks(image.y_stride as usize))
                .zip(u_plane.par_chunks(image.u_stride as usize))
                .zip(v_plane.par_chunks(image.v_stride as usize));
        }
        #[cfg(not(feature = "rayon"))]
        {
            iter = rgba
                .chunks_mut(rgba_stride as usize)
                .zip(y_plane.chunks(image.y_stride as usize))
                .zip(u_plane.chunks(image.u_stride as usize))
                .zip(v_plane.chunks(image.v_stride as usize));
        }
        iter.for_each(|(((rgba, y_plane), u_plane), v_plane)| {
            process_halved_chroma_row(
                &y_plane[..image.width as usize],
                &u_plane[..(image.width as usize).div_ceil(2)],
                &v_plane[..(image.width as usize).div_ceil(2)],
                &mut rgba[..image.width as usize * channels],
            );
        });
    } else if chroma_subsampling == YuvChromaSubsampling::Yuv420 {
        let iter;
        #[cfg(feature = "rayon")]
        {
            iter = rgba
                .par_chunks_mut(rgba_stride as usize * 2)
                .zip(y_plane.par_chunks(image.y_stride as usize * 2))
                .zip(u_plane.par_chunks(image.u_stride as usize))
                .zip(v_plane.par_chunks(image.v_stride as usize));
        }
        #[cfg(not(feature = "rayon"))]
        {
            iter = rgba
                .chunks_mut(rgba_stride as usize * 2)
                .zip(y_plane.chunks(image.y_stride as usize * 2))
                .zip(u_plane.chunks(image.u_stride as usize))
                .zip(v_plane.chunks(image.v_stride as usize));
        }
        let pair = pair_handler::<DESTINATION_CHANNELS, ENDIANNESS, BYTES_POSITION, BIT_DEPTH>();
        let w = image.width as usize;
        iter.take(image.height as usize / 2)
            .for_each(|(((rgba, y_plane), u_plane), v_plane)| {
                let (y0, y1) = y_plane.split_at(image.y_stride as usize);
                let (d0, d1) = rgba.split_at_mut(rgba_stride as usize);
                let ys = [&y0[..w], &y1[..w]];
                let dst = [&mut d0[..w * channels], &mut d1[..w * channels]];
                let u = &u_plane[..w.div_ceil(2)];
                let v = &v_plane[..w.div_ceil(2)];
                if let Some(f) = pair {
                    f(ys, u, v, dst, &chroma_range, &i_transform);
                } else {
                    for (y, d) in ys.into_iter().zip(dst) {
                        process_halved_chroma_row(y, u, v, d);
                    }
                }
            });

        if image.height & 1 != 0 {
            let rgba = rgba.chunks_mut(rgba_stride as usize).last().unwrap();
            let u_plane = u_plane.chunks(image.u_stride as usize).last().unwrap();
            let v_plane = v_plane.chunks(image.v_stride as usize).last().unwrap();
            let y_plane = y_plane.chunks(image.y_stride as usize).last().unwrap();
            process_halved_chroma_row(
                &y_plane[..image.width as usize],
                &u_plane[..(image.width as usize).div_ceil(2)],
                &v_plane[..(image.width as usize).div_ceil(2)],
                &mut rgba[..image.width as usize * channels],
            );
        }
    } else {
        unreachable!();
    }

    Ok(())
}

macro_rules! build_cnv {
    ($method: ident, $sampling: expr, $px_fmt: expr, $bit_depth: expr, $sampling_written: expr, $px_written: expr, $px_written_small: expr, $endian: expr) => {
        #[doc = concat!("
Convert ",$sampling_written, " planar format with ", $bit_depth," bit pixel format to ", $px_written," 8-bit format.

This function takes ", $sampling_written, " planar data with ",$bit_depth," bit precision.
and converts it to ", $px_written," format with 8 bit-depth precision per channel

# Arguments

* `planar_image` - Source ",$sampling_written," planar image.
* `", $px_written_small, "` - A mutable slice to store the converted ", $px_written," 8 bit-depth format.
* `", $px_written_small, "_stride` - The stride (components per row) for ", $px_written," 8 bit-depth format.
* `range` - The YUV range (limited or full).
* `matrix` - The YUV standard matrix (BT.601 or BT.709 or BT.2020 or other).

# Errors

Returns an error for invalid dimensions, strides or buffer lengths.")]
        pub fn $method(
            planar_image: &YuvPlanarImage<u16>,
            dst: &mut [u8],
            dst_stride: u32,
            range: YuvRange,
            matrix: YuvStandardMatrix,
        ) -> Result<(), YuvError> {
             yuv_p16_to_image_ant::<{ $px_fmt as u8 }, { $sampling as u8 }, { $endian as u8 }, { YuvBytesPacking::LeastSignificantBytes as u8 }, $bit_depth>(
                planar_image,
                dst,
                dst_stride,
                range,
                matrix,
             )
        }
    };
}

build_cnv!(
    i010_to_rgba,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Rgba,
    10,
    "YUV 420 10-bit",
    "RGBA",
    "rgba",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i010_be_to_rgba,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Rgba,
    10,
    "YUV 420 10-bit",
    "RGBA",
    "rgba",
    YuvEndianness::BigEndian
);

build_cnv!(
    i010_to_bgra,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Bgra,
    10,
    "YUV 420 10-bit",
    "BGRA",
    "bgra",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i010_be_to_bgra,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Bgra,
    10,
    "YUV 420 10-bit",
    "BGRA",
    "bgra",
    YuvEndianness::BigEndian
);

build_cnv!(
    i010_to_rgb,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Rgb,
    10,
    "YUV 420 10-bit",
    "RGB",
    "rgb",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i010_be_to_rgb,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Rgb,
    10,
    "YUV 420 10-bit",
    "RGB",
    "rgb",
    YuvEndianness::BigEndian
);

build_cnv!(
    i010_to_bgr,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Bgr,
    10,
    "YUV 420 10-bit",
    "BGR",
    "bgr",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i010_be_to_bgr,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Bgr,
    10,
    "YUV 420 10-bit",
    "BGR",
    "bgr",
    YuvEndianness::BigEndian
);

build_cnv!(
    i210_to_rgba,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Rgba,
    10,
    "YUV 422 10-bit",
    "RGBA",
    "rgba",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i210_be_to_rgba,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Rgba,
    10,
    "YUV 422 10-bit",
    "RGBA",
    "rgba",
    YuvEndianness::BigEndian
);

build_cnv!(
    i210_to_bgra,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Bgra,
    10,
    "YUV 422 10-bit",
    "BGRA",
    "bgra",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i210_be_to_bgra,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Bgra,
    10,
    "YUV 422 10-bit",
    "BGRA",
    "bgra",
    YuvEndianness::BigEndian
);

build_cnv!(
    i210_to_rgb,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Rgb,
    10,
    "YUV 422 10-bit",
    "RGB",
    "rgb",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i210_be_to_rgb,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Rgb,
    10,
    "YUV 422 10-bit",
    "RGB",
    "rgb",
    YuvEndianness::BigEndian
);

build_cnv!(
    i210_to_bgr,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Bgr,
    10,
    "YUV 422 10-bit",
    "BGR",
    "bgr",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i210_be_to_bgr,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Bgr,
    10,
    "YUV 422 10-bit",
    "BGR",
    "bgr",
    YuvEndianness::BigEndian
);

build_cnv!(
    i012_to_rgba,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Rgba,
    12,
    "YUV 420 12-bit",
    "RGBA",
    "rgba",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i012_be_to_rgba,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Rgba,
    12,
    "YUV 420 12-bit",
    "RGBA",
    "rgba",
    YuvEndianness::BigEndian
);

build_cnv!(
    i012_to_bgra,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Bgra,
    12,
    "YUV 420 12-bit",
    "BGRA",
    "bgra",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i012_be_to_bgra,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Bgra,
    12,
    "YUV 420 12-bit",
    "BGRA",
    "bgra",
    YuvEndianness::BigEndian
);

build_cnv!(
    i012_to_rgb,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Rgb,
    12,
    "YUV 420 12-bit",
    "RGB",
    "rgb",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i012_be_to_rgb,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Rgb,
    12,
    "YUV 420 12-bit",
    "RGB",
    "rgb",
    YuvEndianness::BigEndian
);

build_cnv!(
    i012_to_bgr,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Bgr,
    12,
    "YUV 420 12-bit",
    "BGR",
    "bgr",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i012_be_to_bgr,
    YuvChromaSubsampling::Yuv420,
    YuvSourceChannels::Bgr,
    12,
    "YUV 420 12-bit",
    "BGR",
    "bgr",
    YuvEndianness::BigEndian
);

build_cnv!(
    i212_to_rgba,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Rgba,
    12,
    "YUV 422 12-bit",
    "RGBA",
    "rgba",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i212_be_to_rgba,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Rgba,
    12,
    "YUV 422 12-bit",
    "RGBA",
    "rgba",
    YuvEndianness::BigEndian
);

build_cnv!(
    i212_to_bgra,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Bgra,
    12,
    "YUV 422 12-bit",
    "BGRA",
    "bgra",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i212_be_to_bgra,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Bgra,
    12,
    "YUV 422 12-bit",
    "BGRA",
    "bgra",
    YuvEndianness::BigEndian
);

build_cnv!(
    i212_to_rgb,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Rgb,
    12,
    "YUV 422 12-bit",
    "RGB",
    "rgb",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i212_be_to_rgb,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Rgb,
    12,
    "YUV 422 12-bit",
    "RGB",
    "rgb",
    YuvEndianness::BigEndian
);

build_cnv!(
    i212_to_bgr,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Bgr,
    12,
    "YUV 422 12-bit",
    "BGR",
    "bgr",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i212_be_to_bgr,
    YuvChromaSubsampling::Yuv422,
    YuvSourceChannels::Bgr,
    12,
    "YUV 422 12-bit",
    "BGR",
    "bgr",
    YuvEndianness::BigEndian
);

build_cnv!(
    i410_to_rgb,
    YuvChromaSubsampling::Yuv444,
    YuvSourceChannels::Rgb,
    10,
    "YUV 444 10-bit",
    "RGB",
    "rgb",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i410_be_to_rgb,
    YuvChromaSubsampling::Yuv444,
    YuvSourceChannels::Rgb,
    10,
    "YUV 444 10-bit",
    "RGB",
    "rgb",
    YuvEndianness::BigEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i412_be_to_rgb,
    YuvChromaSubsampling::Yuv444,
    YuvSourceChannels::Rgb,
    12,
    "YUV 444 12-bit",
    "RGB",
    "rgb",
    YuvEndianness::BigEndian
);
build_cnv!(
    i410_to_rgba,
    YuvChromaSubsampling::Yuv444,
    YuvSourceChannels::Rgba,
    10,
    "YUV 444 10-bit",
    "RGBA",
    "rgba",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i410_be_to_rgba,
    YuvChromaSubsampling::Yuv444,
    YuvSourceChannels::Rgba,
    10,
    "YUV 444 10-bit",
    "RGBA",
    "rgba",
    YuvEndianness::BigEndian
);

build_cnv!(
    i412_to_rgb,
    YuvChromaSubsampling::Yuv444,
    YuvSourceChannels::Rgb,
    12,
    "YUV 444 12-bit",
    "RGB",
    "rgb",
    YuvEndianness::LittleEndian
);
build_cnv!(
    i412_to_rgba,
    YuvChromaSubsampling::Yuv444,
    YuvSourceChannels::Rgba,
    12,
    "YUV 444 12-bit",
    "RGBA",
    "rgba",
    YuvEndianness::LittleEndian
);
#[cfg(feature = "big_endian")]
build_cnv!(
    i412_be_to_rgba,
    YuvChromaSubsampling::Yuv444,
    YuvSourceChannels::Rgba,
    12,
    "YUV 444 12-bit",
    "RGBA",
    "rgba",
    YuvEndianness::BigEndian
);

#[cfg(test)]
mod tests {
    use super::*;

    type Converter = fn(
        &YuvPlanarImage<u16>,
        &mut [u8],
        u32,
        YuvRange,
        YuvStandardMatrix,
    ) -> Result<(), YuvError>;

    #[cfg(feature = "big_endian")]
    #[test]
    fn big_endian_channel_order() {
        let cases: [(Converter, Converter, u16); 6] = [
            (i010_to_bgra, i010_be_to_bgra, 10),
            (i210_to_bgra, i210_be_to_bgra, 10),
            (i012_to_bgra, i012_be_to_bgra, 12),
            (i212_to_bgra, i212_be_to_bgra, 12),
            (i410_to_rgb, i410_be_to_rgb, 10),
            (i412_to_rgb, i412_be_to_rgb, 12),
        ];
        for (le, be, depth) in cases {
            let run = |decode: Converter, word: fn(u16) -> u16| {
                let scale = 1 << (depth - 8);
                let image = YuvPlanarImage {
                    width: 33,
                    height: 1,
                    y_plane: &[word(120 * scale); 33],
                    y_stride: 33,
                    u_plane: &[word(60 * scale); 33],
                    u_stride: 33,
                    v_plane: &[word(160 * scale); 33],
                    v_stride: 33,
                };
                let mut out = [0; 33 * 4];
                decode(
                    &image,
                    &mut out,
                    33 * 4,
                    YuvRange::Full,
                    YuvStandardMatrix::Bt709,
                )
                .unwrap();
                out
            };
            let expected = run(le, u16::to_le);
            assert_ne!(expected[0], expected[2]);
            assert_eq!(expected, run(be, u16::to_be));
        }
    }

    #[test]
    fn highlights_saturate_at_eight_bits() {
        for (depth, decode) in [(10, i410_to_rgb as Converter), (12, i412_to_rgb)] {
            let max = (1u16 << depth) - 1;
            let image = YuvPlanarImage {
                width: 1,
                height: 1,
                y_plane: &[max],
                y_stride: 1,
                u_plane: &[max],
                u_stride: 1,
                v_plane: &[max],
                v_stride: 1,
            };
            let mut rgb = [0; 3];
            decode(
                &image,
                &mut rgb,
                3,
                YuvRange::Full,
                YuvStandardMatrix::Bt709,
            )
            .unwrap();
            assert_eq!((rgb[0], rgb[2]), (255, 255));
        }
    }

    #[test]
    fn p16_to_rgb8_any_width_matches_wider_image() {
        // More than twice the widest SIMD row chunk (64 pixels with AVX-512), so every tail
        // length is converted both with and without full chunks in front of it.
        const WIDE: usize = 160;
        const HEIGHT: usize = 3;

        let cases: [(Converter, YuvChromaSubsampling, usize, u32); 5] = [
            (i010_to_rgb, YuvChromaSubsampling::Yuv420, 3, 10),
            (i012_to_bgra, YuvChromaSubsampling::Yuv420, 4, 12),
            (i210_to_rgba, YuvChromaSubsampling::Yuv422, 4, 10),
            (i212_to_bgr, YuvChromaSubsampling::Yuv422, 3, 12),
            (i410_to_rgba, YuvChromaSubsampling::Yuv444, 4, 10),
        ];

        for (convert, subsampling, channels, bit_depth) in cases {
            let (chroma_width, chroma_height) = match subsampling {
                YuvChromaSubsampling::Yuv420 => (WIDE / 2, HEIGHT.div_ceil(2)),
                YuvChromaSubsampling::Yuv422 => (WIDE / 2, HEIGHT),
                YuvChromaSubsampling::Yuv444 => (WIDE, HEIGHT),
            };
            let max = (1u32 << bit_depth) - 1;
            let plane = |len: usize, seed: u32| -> Vec<u16> {
                (0..len as u32)
                    .map(|i| ((i.wrapping_mul(2654435761).wrapping_add(seed) >> 13) & max) as u16)
                    .collect()
            };
            let y = plane(WIDE * HEIGHT, 1);
            let u = plane(chroma_width * chroma_height, 2);
            let v = plane(chroma_width * chroma_height, 3);

            // A narrower image is the left part of the wide one: same planes and strides.
            let image = |width: usize| YuvPlanarImage {
                y_plane: &y,
                y_stride: WIDE as u32,
                u_plane: &u,
                u_stride: chroma_width as u32,
                v_plane: &v,
                v_stride: chroma_width as u32,
                width: width as u32,
                height: HEIGHT as u32,
            };

            for range in [YuvRange::Limited, YuvRange::Full] {
                let matrix = YuvStandardMatrix::Bt709;
                let wide_stride = WIDE * channels;
                let mut wide_rgb = vec![0u8; wide_stride * HEIGHT];
                convert(
                    &image(WIDE),
                    &mut wide_rgb,
                    wide_stride as u32,
                    range,
                    matrix,
                )
                .unwrap();

                for width in 1..WIDE {
                    let stride = width * channels;
                    let mut rgb = vec![0u8; stride * HEIGHT];
                    convert(&image(width), &mut rgb, stride as u32, range, matrix).unwrap();
                    for row in 0..HEIGHT {
                        assert_eq!(
                            rgb[row * stride..(row + 1) * stride],
                            wide_rgb[row * wide_stride..row * wide_stride + stride],
                            "{subsampling:?} {bit_depth}-bit, width {width}, row {row}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn p16_to_rgb8_keeps_row_padding() {
        let cases: [(Converter, YuvChromaSubsampling, usize); 6] = [
            (i010_to_rgba, YuvChromaSubsampling::Yuv420, 4),
            (i210_to_rgb, YuvChromaSubsampling::Yuv422, 3),
            (i410_to_rgba, YuvChromaSubsampling::Yuv444, 4),
            (i412_to_rgb, YuvChromaSubsampling::Yuv444, 3),
            (i412_to_rgba, YuvChromaSubsampling::Yuv444, 4),
            (i212_to_bgra, YuvChromaSubsampling::Yuv422, 4),
        ];
        for (convert, subsampling, channels) in cases {
            for width in [1usize, 3, 7, 8, 9, 15, 17, 33, 65] {
                let height = 3;
                let chroma_width = match subsampling {
                    YuvChromaSubsampling::Yuv444 => width,
                    _ => width.div_ceil(2),
                };
                let y = vec![256u16; width * height];
                let uv = vec![512u16; chroma_width * height];
                let image = YuvPlanarImage {
                    y_plane: &y,
                    y_stride: width as u32,
                    u_plane: &uv,
                    u_stride: chroma_width as u32,
                    v_plane: &uv,
                    v_stride: chroma_width as u32,
                    width: width as u32,
                    height: height as u32,
                };
                let row = width * channels;
                for padding in [1, 3, 5, 64] {
                    let stride = row + padding;
                    let mut dst = vec![0xA5u8; stride * (height - 1) + row];
                    convert(
                        &image,
                        &mut dst,
                        stride as u32,
                        YuvRange::Full,
                        YuvStandardMatrix::Bt709,
                    )
                    .unwrap();
                    for (r, line) in dst.chunks(stride).enumerate() {
                        assert!(
                            line[row..].iter().all(|&x| x == 0xA5),
                            "{subsampling:?}, {channels} channels, width {width}, padding {padding}: row {r} padding overwritten"
                        );
                    }
                }
            }
        }
    }
}
