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
use crate::numerics::qrshr;
use crate::yuv_error::check_rgba_destination;
use crate::yuv_nv_p16_to_rgb16::{for_each_biplanar_row, PRow};
use crate::yuv_support::*;
use crate::{YuvBiPlanarImage, YuvError};

// P010/P210/P410 and P012/P212/P412 store little-endian MSB-aligned UV pairs.
fn row_handler<
    const DEST: u8,
    const SAMPLING: u8,
    const DEPTH: usize,
    const PRECISION: i32,
    const SHIFT: i32,
>(
    _t: &mut CbCrInverseTransform<i32>,
) -> Option<PRow<u8>> {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // AVX2 adds one unit separately to the blue channel for Q14.
        if PRECISION == 14 {
            _t.cb_coef = _t.cb_coef.saturating_sub(1 << 14);
        }
        if !_t.fits_signed_words() {
            return None;
        }
        return Some(crate::avx2::avx2_p10_to_rgb8::<DEST, SAMPLING, DEPTH, SHIFT>);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        const ORDER: u8 = YuvNVOrder::UV as u8;
        const ENDIAN: u8 = YuvEndianness::LittleEndian as u8;
        const POS: u8 = YuvBytesPacking::MostSignificantBytes as u8;
        #[cfg(feature = "professional_mode")]
        if PRECISION == 14 {
            return Some(
                crate::neon::neon_yuv_nv12_p10_to_rgba_row_prof::<
                    DEST,
                    ORDER,
                    SAMPLING,
                    ENDIAN,
                    POS,
                    DEPTH,
                >,
            );
        }
        Some(
            crate::neon::neon_yuv_nv12_p10_to_rgba_row::<
                DEST,
                ORDER,
                SAMPLING,
                ENDIAN,
                POS,
                PRECISION,
                DEPTH,
            >,
        )
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    None
}

fn convert<
    const DEST: u8,
    const SAMPLING: u8,
    const DEPTH: usize,
    const PRECISION: i32,
    const SHIFT: i32,
>(
    image: &YuvBiPlanarImage<u16>,
    dst: &mut [u8],
    stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let format = YuvSourceChannels::from(DEST);
    let channels = format.get_channels_count();
    let sampling = YuvChromaSubsampling::from(SAMPLING);
    image.check_constraints(sampling)?;
    check_rgba_destination(dst, stride, image.width, image.height, channels)?;
    let bias = get_yuv_range(DEPTH as u32, range);
    let t = search_inverse_transform(
        PRECISION,
        DEPTH as u32,
        range,
        matrix,
        bias,
        matrix.get_kr_kb(),
    );
    // Custom matrices can exceed the signed word range of the SIMD coefficients.
    let mut simd_t = t;
    let handler = if matches!(matrix, YuvStandardMatrix::Custom(..)) && DEPTH == 12 {
        None
    } else {
        row_handler::<DEST, SAMPLING, DEPTH, PRECISION, SHIFT>(&mut simd_t)
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if let (YuvChromaSubsampling::Yuv420, 13, Some(single_row)) = (sampling, PRECISION, handler) {
        #[cfg(feature = "rayon")]
        use rayon::prelude::*;
        let dst = crate::yuv_error::split_rgba_destination(
            dst,
            stride,
            image.width,
            image.height,
            channels,
        );
        let stride = stride as usize;
        let w = image.width as usize;
        #[cfg(feature = "rayon")]
        let rows = dst.par_chunks_mut(2 * stride);
        #[cfg(not(feature = "rayon"))]
        let rows = dst.chunks_mut(2 * stride);
        rows.enumerate().for_each(|(i, dst)| {
            let y = &image.y_plane[2 * i * image.y_stride as usize..];
            let uv = &image.uv_plane[i * image.uv_stride as usize..][..2 * w.div_ceil(2)];
            if dst.len() > stride {
                let (d0, d1) = dst.split_at_mut(stride);
                let (y0, y1) = y.split_at(image.y_stride as usize);
                unsafe {
                    crate::neon::neon_p_to_rgb8_420::<DEST, DEPTH>(
                        [&y0[..w], &y1[..w]],
                        uv,
                        [&mut d0[..w * channels], &mut d1[..w * channels]],
                        &bias,
                        &t,
                    )
                };
            } else {
                unsafe {
                    single_row(&y[..w], uv, dst, &bias, &t);
                }
            }
        });
        return Ok(());
    }
    let pixels_per_pair = if sampling == YuvChromaSubsampling::Yuv444 {
        1
    } else {
        2
    };
    let sample = |x: u16| (u16::from_le(x) >> (16 - DEPTH)) as i32;
    for_each_biplanar_row(image, dst, stride, channels, sampling, |y, uv, rgb| {
        if let Some(f) = handler {
            // SAFETY: the selected backend is available and all slices are active rows.
            return unsafe { f(y, uv, rgb, &bias, &simd_t) };
        }
        for ((luma, uv), out) in y
            .chunks(pixels_per_pair)
            .zip(uv.chunks_exact(2))
            .zip(rgb.chunks_mut(channels * pixels_per_pair))
        {
            let u = sample(uv[0]) - bias.bias_uv as i32;
            let v = sample(uv[1]) - bias.bias_uv as i32;
            let r = t.cr_coef * v;
            let g = -t.g_coeff_1 * v - t.g_coeff_2 * u;
            let b = t.cb_coef * u;
            for (&y, px) in luma.iter().zip(out.chunks_exact_mut(channels)) {
                let y = (sample(y) - bias.bias_y as i32) * t.y_coef;
                px[format.get_r_channel_offset()] = qrshr::<SHIFT, 8>(y + r) as u8;
                px[format.get_g_channel_offset()] = qrshr::<SHIFT, 8>(y + g) as u8;
                px[format.get_b_channel_offset()] = qrshr::<SHIFT, 8>(y + b) as u8;
                if format.has_alpha() {
                    px[3] = 255;
                }
            }
        }
    });
    Ok(())
}

macro_rules! d_cnv {
    ($method: ident, $px_fmt: expr, $subsampling: expr, $yuv_name: expr, $px_name: expr, $bit_precision: expr) => {
        #[doc = concat!("Convert ", $yuv_name," format to ", $px_name," format.

This function takes ", $yuv_name," data with ", stringify!($bit_precision),"-bit precision
and converts it to ", $px_name," format with 8-bit precision.

# Arguments

* `bi_planar_image` - Source ", stringify!($bit_precision),"-bit image. Samples occupy the most significant bits of little-endian 16-bit words.
* `rgba` - A mutable slice to store the converted ", $px_name," data.
* `rgba_stride` - The stride (components per row) for the ", $px_name," image data.
* `range` - range of YUV, see [YuvRange] for more info.
* `matrix` - The YUV standard matrix (BT.601 or BT.709 or BT.2020 or other).
* `mode` - See [YuvConversionMode] for more info.

# Errors

Returns an error for invalid dimensions, strides or buffer lengths.")]
        pub fn $method(
            bi_planar_image: &YuvBiPlanarImage<u16>,
            rgba: &mut [u8],
            rgba_stride: u32,
            range: YuvRange,
            matrix: YuvStandardMatrix,
            mode: YuvConversionMode,
        ) -> Result<(), YuvError> {
            let precision = match mode {
                #[cfg(feature="fast_mode")] YuvConversionMode::Fast => 13,
                YuvConversionMode::Balanced => 13,
                #[cfg(feature="professional_mode")] YuvConversionMode::Professional => 14,
            };
            if precision == 14 {
                return convert::<{ $px_fmt as u8 }, { $subsampling as u8 }, $bit_precision, 14, {14 + $bit_precision - 8}>(
                    bi_planar_image, rgba, rgba_stride, range, matrix,
                );
            }
            convert::<{ $px_fmt as u8 }, { $subsampling as u8 }, $bit_precision, 13, {13 + $bit_precision - 8}>(
                bi_planar_image, rgba, rgba_stride, range, matrix,
            )
        }
    };
}

d_cnv!(
    p010_to_rgba,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv420,
    "P010",
    "RGBA",
    10
);
d_cnv!(
    p010_to_rgb,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv420,
    "P010",
    "RGB",
    10
);
d_cnv!(
    p010_to_bgr,
    YuvSourceChannels::Bgr,
    YuvChromaSubsampling::Yuv420,
    "P010",
    "BGR",
    10
);
d_cnv!(
    p010_to_bgra,
    YuvSourceChannels::Bgra,
    YuvChromaSubsampling::Yuv420,
    "P010",
    "BGRA",
    10
);

d_cnv!(
    p210_to_rgba,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv422,
    "P210",
    "RGBA",
    10
);
d_cnv!(
    p210_to_rgb,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv422,
    "P210",
    "RGB",
    10
);
d_cnv!(
    p210_to_bgr,
    YuvSourceChannels::Bgr,
    YuvChromaSubsampling::Yuv422,
    "P210",
    "BGR",
    10
);
d_cnv!(
    p210_to_bgra,
    YuvSourceChannels::Bgra,
    YuvChromaSubsampling::Yuv422,
    "P210",
    "BGRA",
    10
);

d_cnv!(
    p410_to_rgba,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv444,
    "P410",
    "RGBA",
    10
);
d_cnv!(
    p410_to_rgb,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv444,
    "P410",
    "RGB",
    10
);
d_cnv!(
    p410_to_bgr,
    YuvSourceChannels::Bgr,
    YuvChromaSubsampling::Yuv444,
    "P410",
    "BGR",
    10
);
d_cnv!(
    p410_to_bgra,
    YuvSourceChannels::Bgra,
    YuvChromaSubsampling::Yuv444,
    "P410",
    "BGRA",
    10
);

d_cnv!(
    p012_to_rgba,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv420,
    "P012",
    "RGBA",
    12
);
d_cnv!(
    p012_to_rgb,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv420,
    "P012",
    "RGB",
    12
);
d_cnv!(
    p012_to_bgr,
    YuvSourceChannels::Bgr,
    YuvChromaSubsampling::Yuv420,
    "P012",
    "BGR",
    12
);
d_cnv!(
    p012_to_bgra,
    YuvSourceChannels::Bgra,
    YuvChromaSubsampling::Yuv420,
    "P012",
    "BGRA",
    12
);

d_cnv!(
    p212_to_rgba,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv422,
    "P212",
    "RGBA",
    12
);
d_cnv!(
    p212_to_rgb,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv422,
    "P212",
    "RGB",
    12
);
d_cnv!(
    p212_to_bgr,
    YuvSourceChannels::Bgr,
    YuvChromaSubsampling::Yuv422,
    "P212",
    "BGR",
    12
);
d_cnv!(
    p212_to_bgra,
    YuvSourceChannels::Bgra,
    YuvChromaSubsampling::Yuv422,
    "P212",
    "BGRA",
    12
);

d_cnv!(
    p412_to_rgba,
    YuvSourceChannels::Rgba,
    YuvChromaSubsampling::Yuv444,
    "P412",
    "RGBA",
    12
);
d_cnv!(
    p412_to_rgb,
    YuvSourceChannels::Rgb,
    YuvChromaSubsampling::Yuv444,
    "P412",
    "RGB",
    12
);
d_cnv!(
    p412_to_bgr,
    YuvSourceChannels::Bgr,
    YuvChromaSubsampling::Yuv444,
    "P412",
    "BGR",
    12
);
d_cnv!(
    p412_to_bgra,
    YuvSourceChannels::Bgra,
    YuvChromaSubsampling::Yuv444,
    "P412",
    "BGRA",
    12
);

#[cfg(test)]
mod tests {
    use super::*;

    type Decode = fn(
        &YuvBiPlanarImage<u16>,
        &mut [u8],
        u32,
        YuvRange,
        YuvStandardMatrix,
        YuvConversionMode,
    ) -> Result<(), YuvError>;

    #[test]
    fn p12_to_bytes_matches_scalar() {
        use YuvStandardMatrix::*;
        for matrix in [
            Bt601,
            Bt709,
            Bt2020,
            Smpte240,
            Bt470_6,
            Fcc,
            Custom(0.32, 0.117),
        ] {
            check_p12(matrix);
        }
    }

    fn check_p12(matrix: YuvStandardMatrix) {
        let formats: [(usize, usize, [Decode; 4]); 3] = [
            (2, 2, [p012_to_rgb, p012_to_rgba, p012_to_bgr, p012_to_bgra]),
            (2, 1, [p212_to_rgb, p212_to_rgba, p212_to_bgr, p212_to_bgra]),
            (1, 1, [p412_to_rgb, p412_to_rgba, p412_to_bgr, p412_to_bgra]),
        ];
        let modes = [
            (YuvConversionMode::Balanced, 13),
            #[cfg(feature = "fast_mode")]
            (YuvConversionMode::Fast, 13),
            #[cfg(feature = "professional_mode")]
            (YuvConversionMode::Professional, 14),
        ];
        for (dx, dy, decoders) in formats {
            // At width 18 AVX2 overlaps a vector. Width 19 requires a
            // padded block for subsampled chroma to keep pairs aligned.
            for w in [1usize, 7, 8, 15, 16, 17, 18, 19, 30, 31, 32, 33, 65] {
                let h = 3usize;
                let uv_width = 2 * w.div_ceil(dx);
                let ys = w + 3;
                let cs = uv_width + 1;
                // The low four bits are padding and the final row has no trailing padding.
                let plane = |len, step: usize| {
                    (0..len)
                        .map(|i| ((i * step + 11) as u16).to_le())
                        .collect::<Vec<_>>()
                };
                let y = plane(ys * (h - 1) + w, 10617);
                let uv = plane(cs * (h.div_ceil(dy) - 1) + uv_width, 23341);
                let image = YuvBiPlanarImage {
                    width: w as _,
                    height: h as _,
                    y_plane: &y,
                    y_stride: ys as _,
                    uv_plane: &uv,
                    uv_stride: cs as _,
                };
                for range in [YuvRange::Full, YuvRange::Limited] {
                    let bias = get_yuv_range(12, range);
                    for (mode, precision) in modes {
                        let t = search_inverse_transform(
                            precision,
                            12,
                            range,
                            matrix,
                            bias,
                            matrix.get_kr_kb(),
                        );
                        let shift = precision + 4;
                        let byte = |v: i32| ((v + (1 << (shift - 1))) >> shift).clamp(0, 255) as u8;
                        for (index, decode) in decoders.iter().enumerate() {
                            let channels = 3 + index % 2;
                            let stride = channels * w + 5;
                            let mut expected = vec![0xa5; stride * h];
                            let mut actual = expected.clone();
                            for row in 0..h {
                                for x in 0..w {
                                    let k = (row / dy) * cs + 2 * (x / dx);
                                    let sample = |w| (u16::from_le(w) >> 4) as i32;
                                    let l =
                                        (sample(y[row * ys + x]) - bias.bias_y as i32) * t.y_coef;
                                    let u = sample(uv[k]) - bias.bias_uv as i32;
                                    let v = sample(uv[k + 1]) - bias.bias_uv as i32;
                                    let mut px = [
                                        byte(l + t.cr_coef * v),
                                        byte(l - t.g_coeff_1 * v - t.g_coeff_2 * u),
                                        byte(l + t.cb_coef * u),
                                        255,
                                    ];
                                    if index >= 2 {
                                        px.swap(0, 2);
                                    }
                                    expected[row * stride + x * channels..][..channels]
                                        .copy_from_slice(&px[..channels]);
                                }
                            }
                            decode(
                                &image,
                                &mut actual[..stride * h - 5],
                                stride as _,
                                range,
                                matrix,
                                mode,
                            )
                            .unwrap();
                            assert_eq!(
                                actual, expected,
                                "{dx}x{dy}, {w} pixels, {matrix:?}, {mode:?}, {range:?}, order {index}"
                            );
                        }
                    }
                }
            }
        }
    }
}
