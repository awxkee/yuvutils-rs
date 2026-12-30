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
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use crate::neon::neon_yuv_nv_p16_to_rgba_row;
use crate::numerics::{qrshr_n, to_ne};
use crate::yuv_error::check_rgba_destination;
use crate::yuv_support::*;
use crate::{YuvBiPlanarImage, YuvError};
#[cfg(feature = "rayon")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
#[cfg(feature = "rayon")]
use rayon::prelude::ParallelSliceMut;

/// Iterate validated rows, including the final row when the caller omitted
/// its trailing padding. Two adjacent 4:2:0 rows use the same UV row.
#[inline]
pub(crate) fn for_each_biplanar_row<T: Send>(
    image: &YuvBiPlanarImage<u16>,
    dst: &mut [T],
    stride: u32,
    channels: usize,
    sampling: YuvChromaSubsampling,
    convert: impl Fn(&[u16], &[u16], &mut [T]) + Send + Sync,
) {
    let width = image.width as usize;
    let uv_width = match sampling {
        YuvChromaSubsampling::Yuv444 => 2 * width,
        _ => 2 * width.div_ceil(2),
    };
    let dst =
        crate::yuv_error::split_rgba_destination(dst, stride, image.width, image.height, channels);
    #[cfg(feature = "rayon")]
    let rows = dst.par_chunks_mut(stride as usize);
    #[cfg(not(feature = "rayon"))]
    let rows = dst.chunks_mut(stride as usize);
    rows.enumerate().for_each(|(i, row)| {
        let y = i * image.y_stride as usize;
        let uv_row = if sampling == YuvChromaSubsampling::Yuv420 {
            i / 2
        } else {
            i
        };
        let uv = uv_row * image.uv_stride as usize;
        convert(
            &image.y_plane[y..y + width],
            &image.uv_plane[uv..uv + uv_width],
            &mut row[..width * channels],
        );
    });
}

// A handler consumes all active samples, including a final unpaired pixel.
pub(super) type PRow<T> =
    unsafe fn(&[u16], &[u16], &mut [T], &YuvChromaRange, &CbCrInverseTransform<i32>);

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(feature = "avx", feature = "sse")
    )
))]
#[inline(never)]
pub(crate) unsafe fn p_tail<const N: usize, T: Copy + Default>(
    handler: PRow<T>,
    y: &[u16],
    uv: &[u16],
    dst: &mut [T],
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    use crate::internals::padded_block;
    // Start on a chroma pair boundary. A 4:4:4 block has two UV words per Y.
    let luma = padded_block::<N, _>(y);
    let pairs = padded_block::<32, _>(uv);
    let mut out = [[T::default(); 4]; N];
    let out = out.as_flattened_mut();
    handler(&luma, &pairs, out, range, t);
    dst.copy_from_slice(&out[..dst.len()]);
}

fn row_handler<const DEST: u8, const SAMPLING: u8, const DEPTH: usize>() -> Option<PRow<u16>> {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx"))]
    if DEPTH == 10 && std::arch::is_x86_feature_detected!("avx2") {
        return Some(crate::avx2::avx2_p10_to_rgb10::<DEST, SAMPLING>);
    }
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        return Some(
            crate::sse::sse_yuv_nv_p16_to_rgba_row::<DEST, UV, SAMPLING, LE, MSB, DEPTH, 13>,
        );
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        #[cfg(feature = "rdm")]
        if std::arch::is_aarch64_feature_detected!("rdm") {
            return Some(
                crate::neon::neon_yuv_nv_p16_to_rgba_row_rdm::<
                    DEST,
                    UV,
                    SAMPLING,
                    LE,
                    MSB,
                    DEPTH,
                    13,
                >,
            );
        }
        Some(neon_yuv_nv_p16_to_rgba_row::<DEST, UV, SAMPLING, LE, MSB, DEPTH, 13>)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    None
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse")
))]
const UV: u8 = YuvNVOrder::UV as u8;
const LE: u8 = YuvEndianness::LittleEndian as u8;
const MSB: u8 = YuvBytesPacking::MostSignificantBytes as u8;

fn yuv_nv_p16_to_image_impl<
    const DESTINATION_CHANNELS: u8,
    const SAMPLING: u8,
    const BIT_DEPTH: usize,
>(
    image: &YuvBiPlanarImage<u16>,
    bgra: &mut [u16],
    bgra_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let dst_chans: YuvSourceChannels = DESTINATION_CHANNELS.into();
    let channels = dst_chans.get_channels_count();
    let chroma_subsampling: YuvChromaSubsampling = SAMPLING.into();
    let chroma_range = get_yuv_range(BIT_DEPTH as u32, range);
    let kr_kb = matrix.get_kr_kb();
    let max_range = ((1u32 << (BIT_DEPTH as u32)) - 1u32) as i32;

    image.check_constraints(chroma_subsampling)?;
    check_rgba_destination(bgra, bgra_stride, image.width, image.height, channels)?;

    const PRECISION: i32 = 13;
    let i_transform = search_inverse_transform(
        PRECISION,
        BIT_DEPTH as u32,
        range,
        matrix,
        chroma_range,
        kr_kb,
    );
    let handler = if i_transform.fits_signed_words() {
        row_handler::<DESTINATION_CHANNELS, SAMPLING, BIT_DEPTH>()
    } else {
        None
    };
    let pixels_per_pair = if chroma_subsampling == YuvChromaSubsampling::Yuv444 {
        1
    } else {
        2
    };
    let sample = |x| to_ne::<LE, MSB>(x, (16 - BIT_DEPTH) as i32) as i32;
    for_each_biplanar_row(
        image,
        bgra,
        bgra_stride,
        channels,
        chroma_subsampling,
        |y, uv, rgb| {
            if let Some(f) = handler {
                // SAFETY: the selected backend is available and all slices are active rows.
                return unsafe { f(y, uv, rgb, &chroma_range, &i_transform) };
            }
            for ((luma, uv), out) in y
                .chunks(pixels_per_pair)
                .zip(uv.chunks_exact(2))
                .zip(rgb.chunks_mut(channels * pixels_per_pair))
            {
                let u = sample(uv[0]) - chroma_range.bias_uv as i32;
                let v = sample(uv[1]) - chroma_range.bias_uv as i32;
                let r = i_transform.cr_coef * v;
                let g = -i_transform.g_coeff_1 * v - i_transform.g_coeff_2 * u;
                let b = i_transform.cb_coef * u;
                for (&y, px) in luma.iter().zip(out.chunks_exact_mut(channels)) {
                    let y = (sample(y) - chroma_range.bias_y as i32) * i_transform.y_coef;
                    px[dst_chans.get_r_channel_offset()] =
                        qrshr_n::<PRECISION>(y + r, max_range) as u16;
                    px[dst_chans.get_g_channel_offset()] =
                        qrshr_n::<PRECISION>(y + g, max_range) as u16;
                    px[dst_chans.get_b_channel_offset()] =
                        qrshr_n::<PRECISION>(y + b, max_range) as u16;
                    if dst_chans.has_alpha() {
                        px[3] = max_range as u16;
                    }
                }
            }
        },
    );
    Ok(())
}

macro_rules! d_cnv {
    ($method: ident, $px_fmt: expr, $subsampling: expr, $yuv_name: expr, $px_name: expr, $bit_precision: expr) => {
        #[doc = concat!("Convert ", $yuv_name," format to ", $px_name, stringify!($bit_precision)," format.

This function takes ", $yuv_name," data with ", stringify!($bit_precision),"-bit precision
and converts it to ", $px_name, stringify!($bit_precision)," format with ", $bit_precision," bit-depth precision.

# Arguments

* `bi_planar_image` - Source ", stringify!($bit_precision)," bit-depth ", $yuv_name," image.
* `dst` - A mutable slice to store the converted ", $px_name," ", $bit_precision," bit-depth data.
* `dst_stride` - The stride (components per row) for the ", $px_name," image data.
* `range` - range of YUV, see [YuvRange] for more info.
* `matrix` - The YUV standard matrix (BT.601 or BT.709 or BT.2020 or other).

# Panics

This function panics if the lengths of the planes or the input ", $px_name," data are not valid based
on the specified width, height, and strides, or if invalid YUV range or matrix is provided.")]
        pub fn $method(
            bi_planar_image: &YuvBiPlanarImage<u16>,
            rgba: &mut [u16],
            rgba_stride: u32,
            range: YuvRange,
            matrix: YuvStandardMatrix,
        ) -> Result<(), YuvError> {
            let dispatcher = yuv_nv_p16_to_image_impl::<
                    { $px_fmt as u8 },
                    { $subsampling as u8 },
                    $bit_precision,
                >;
            dispatcher(bi_planar_image, rgba, rgba_stride, range, matrix)
        }
    };
}

d_cnv!(
    p010_to_rgba10,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv420,
    "P010",
    "RGBA",
    10
);
d_cnv!(
    p010_to_rgb10,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv420,
    "P010",
    "RGB",
    10
);
d_cnv!(
    p210_to_rgba10,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv422,
    "P210",
    "RGBA",
    10
);
d_cnv!(
    p210_to_rgb10,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv422,
    "P210",
    "RGB",
    10
);
d_cnv!(
    p410_to_rgba10,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv444,
    "P410",
    "RGBA",
    10
);
d_cnv!(
    p410_to_rgb10,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv444,
    "P410",
    "RGB",
    10
);

d_cnv!(
    p012_to_rgba12,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv420,
    "P012",
    "RGBA",
    12
);
d_cnv!(
    p012_to_rgb12,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv420,
    "P012",
    "RGB",
    12
);
d_cnv!(
    p212_to_rgba12,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv422,
    "P212",
    "RGBA",
    12
);
d_cnv!(
    p212_to_rgb12,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv422,
    "P212",
    "RGB",
    12
);
d_cnv!(
    p412_to_rgba12,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv444,
    "P412",
    "RGBA",
    12
);
d_cnv!(
    p412_to_rgb12,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv444,
    "P412",
    "RGB",
    12
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biplanar_rows_without_final_padding() {
        use YuvChromaSubsampling::*;
        let y: Vec<u16> = (0..13).collect();
        let uv: Vec<u16> = (100..122).collect();
        for (sampling, uv_width, uv_len) in [(Yuv420, 4, 12), (Yuv422, 4, 20), (Yuv444, 6, 22)] {
            let image = YuvBiPlanarImage {
                width: 3,
                height: 3,
                y_plane: &y,
                y_stride: 5,
                uv_plane: &uv[..uv_len],
                uv_stride: 8,
            };
            image.check_constraints(sampling).unwrap();
            for len in [13, 15, 21] {
                let mut dst = vec![0xffff; len];
                for_each_biplanar_row(&image, &mut dst, 5, 1, sampling, |y, uv, row| {
                    assert_eq!(uv.len(), uv_width);
                    row.copy_from_slice(&[y[0], y[2], uv[0]]);
                });
                let mut expected = vec![0xffff; len];
                for i in 0..3 {
                    let j = if sampling == Yuv420 { i / 2 } else { i };
                    expected[i * 5..i * 5 + 3].copy_from_slice(&[
                        y[i * 5],
                        y[i * 5 + 2],
                        uv[j * 8],
                    ]);
                }
                assert_eq!(dst, expected);
            }
        }
    }

    // Compute Q13 directly. Even a one-pixel input now runs the selected SIMD kernel.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn p10_simd_matches_scalar_pixels() {
        use crate::{p010_to_rgba, p210_to_rgba, p410_to_rgba, YuvConversionMode::Balanced};
        type To8 = fn(
            &YuvBiPlanarImage<u16>,
            &mut [u8],
            u32,
            YuvRange,
            YuvStandardMatrix,
            YuvConversionMode,
        ) -> Result<(), YuvError>;
        type To10 = fn(
            &YuvBiPlanarImage<u16>,
            &mut [u16],
            u32,
            YuvRange,
            YuvStandardMatrix,
        ) -> Result<(), YuvError>;
        let y: Vec<u16> = (0..33).map(|i| ((i * 173 % 1024) << 6) | 31).collect();
        let uv: Vec<u16> = (0..66).map(|i| ((i * 317 % 1024) << 6) | 17).collect();
        // The custom matrix needs wider coefficients than PMADDWD accepts.
        for matrix in [
            YuvStandardMatrix::Bt709,
            YuvStandardMatrix::Custom(0.49, 0.49),
        ] {
            for width in 1..=33u32 {
                for range in [YuvRange::Limited, YuvRange::Full] {
                    for (step, to8, to10) in [
                        (2, p010_to_rgba as To8, p010_to_rgba10 as To10),
                        (2, p210_to_rgba, p210_to_rgba10),
                        (1, p410_to_rgba, p410_to_rgba10),
                    ] {
                        let image = YuvBiPlanarImage {
                            width,
                            height: 1,
                            y_plane: &y,
                            y_stride: width,
                            uv_plane: &uv,
                            uv_stride: 2 * width.div_ceil(step),
                        };
                        let mut out8 = [0; 33 * 4];
                        let mut out10 = [0; 33 * 4];
                        to8(&image, &mut out8, width * 4, range, matrix, Balanced).unwrap();
                        to10(&image, &mut out10, width * 4, range, matrix).unwrap();
                        let bias = get_yuv_range(10, range);
                        let t = search_inverse_transform(
                            13,
                            10,
                            range,
                            matrix,
                            bias,
                            matrix.get_kr_kb(),
                        );
                        for x in 0..width as usize {
                            let j = (x / step as usize) * 2;
                            let u = (uv[j] >> 6) as i32 - bias.bias_uv as i32;
                            let v = (uv[j + 1] >> 6) as i32 - bias.bias_uv as i32;
                            let l = ((y[x] >> 6) as i32 - bias.bias_y as i32) * t.y_coef;
                            let [r, g, b] = [
                                l + t.cr_coef * v,
                                l - t.g_coeff_1 * v - t.g_coeff_2 * u,
                                l + t.cb_coef * u,
                            ];
                            let byte = |c: i32| ((c + 16384) >> 15).clamp(0, 255) as u8;
                            let word = |c: i32| ((c + 4096) >> 13).clamp(0, 1023) as u16;
                            let expected8 = [byte(r), byte(g), byte(b), 255];
                            let expected10 = [word(r), word(g), word(b), 1023];
                            assert_eq!(&out8[x * 4..][..4], &expected8);
                            assert_eq!(&out10[x * 4..][..4], &expected10);
                        }
                    }
                }
            }
        }
    }
}
