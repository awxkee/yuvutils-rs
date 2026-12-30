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
use crate::yuv_error::{check_rgba_destination, check_y8_channel, split_rgba_destination};
use crate::yuv_support::*;
use crate::{YuvError, YuvGrayImage};
use num_traits::AsPrimitive;
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use std::fmt::Debug;

// A selected backend consumes the entire row, including sub-vector widths.
// Alpha is empty when the caller requests opaque output or only RGB.
pub(super) type GrayRow<T> =
    unsafe fn(&[T], &[T], &mut [T], &YuvChromaRange, &CbCrInverseTransform<i32>);

// For rows too short to overlap the last vector, run the same kernel on
// one padded block. Only the active samples are read and written.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(feature = "avx", feature = "sse")
    )
))]
#[inline(never)]
pub(crate) unsafe fn short_gray_row<T: Copy + Default, const N: usize>(
    handler: GrayRow<T>,
    y: &[T],
    a: &[T],
    dst: &mut [T],
    range: &YuvChromaRange,
    t: &CbCrInverseTransform<i32>,
) {
    let luma = crate::internals::padded_block::<N, _>(y);
    let alpha = crate::internals::padded_block::<N, _>(a);
    let mut out = [[T::default(); 4]; N];
    let out = out.as_flattened_mut();
    handler(&luma, &alpha, out, range, t);
    dst.copy_from_slice(&out[..dst.len()]);
}

#[inline]
pub(super) fn gray_to_rgb<T, const CN: u8, const DEPTH: usize, const ALPHA: bool>(
    image: &YuvGrayImage<T>,
    alpha: Option<(&[T], u32)>,
    dst: &mut [T],
    stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
    handler: Option<GrayRow<T>>,
) -> Result<(), YuvError>
where
    T: AsPrimitive<i32> + Debug + Send + Sync,
    i32: AsPrimitive<T>,
{
    let channels = YuvSourceChannels::from(CN).get_channels_count();
    check_rgba_destination(dst, stride, image.width, image.height, channels)?;
    image.check_constraints()?;
    let (a, a_stride) = if let Some((a, step)) = alpha {
        check_y8_channel(a, step, image.width, image.height)?;
        (a, step as usize)
    } else {
        (&[][..], 0)
    };
    debug_assert_eq!(ALPHA, alpha.is_some() && channels == 4);
    let width = image.width as usize;
    let y_stride = image.y_stride as usize;
    let dst = split_rgba_destination(dst, stride, image.width, image.height, channels);
    let stride = stride as usize;
    let bias = get_yuv_range(DEPTH as u32, range);
    let t = search_inverse_transform(13, DEPTH as u32, range, matrix, bias, matrix.get_kr_kb());
    let max = (1 << DEPTH) - 1;
    // Keep the existing half-way rounding rule for high-bit-depth rows.
    let rounding =
        if DEPTH == 8 || (cfg!(all(target_arch = "aarch64", target_feature = "neon")) && !ALPHA) {
            4096
        } else {
            4095
        };

    let row = |y: &[T], a: &[T], dst: &mut [T]| {
        if let Some(f) = handler {
            // SAFETY: feature selection happens once per image. The row slices
            // contain the active samples, including alpha whenever ALPHA is set.
            return unsafe { f(y, a, dst, &bias, &t) };
        }
        let write = |px: &mut [T], v: T, i: usize| {
            px[0] = v;
            px[1] = v;
            px[2] = v;
            if channels == 4 {
                px[3] = if ALPHA { a[i] } else { max.as_() };
            }
        };
        let pixels = dst.chunks_exact_mut(channels).zip(y).enumerate();
        if range == YuvRange::Limited {
            for (i, (px, &v)) in pixels {
                let value = (v.as_() - bias.bias_y as i32) * t.y_coef;
                let value = ((value + rounding) >> 13).clamp(0, max);
                write(px, value.as_(), i);
            }
        } else {
            for (i, (px, &v)) in pixels {
                write(px, v, i);
            }
        }
    };

    // Contiguous planes have no gaps between rows. Dispatch just once and
    // handle a single partial block at the end of the image.
    if !cfg!(feature = "rayon")
        && y_stride == width
        && stride == width * channels
        && (!ALPHA || a_stride == width)
    {
        let n = width * image.height as usize;
        row(&image.y_plane[..n], if ALPHA { &a[..n] } else { &[] }, dst);
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    let rows = dst.par_chunks_mut(stride);
    #[cfg(not(feature = "rayon"))]
    let rows = dst.chunks_mut(stride);
    rows.enumerate().for_each(|(i, d)| {
        let y = &image.y_plane[i * y_stride..][..width];
        let a = if ALPHA {
            &a[i * a_stride..][..width]
        } else {
            &[]
        };
        row(y, a, &mut d[..width * channels]);
    });
    Ok(())
}

pub(super) fn handler8<const CN: u8, const ALPHA: bool>(range: YuvRange) -> Option<GrayRow<u8>> {
    let limited = range == YuvRange::Limited;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use crate::neon::neon_y_to_rgb_row;
        Some(if limited {
            neon_y_to_rgb_row::<CN, ALPHA, true>
        } else {
            neon_y_to_rgb_row::<CN, ALPHA, false>
        })
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            feature = "nightly_avx512"
        ))]
        if limited && !ALPHA && std::arch::is_x86_feature_detected!("avx512bw") {
            use crate::avx512bw::avx512_y_to_rgb_row;
            if std::arch::is_x86_feature_detected!("avx512vbmi") {
                return Some(|y, _, d, b, t| {
                    avx512_y_to_rgb_row::<CN, true>(b, t, y, d, 0, y.len());
                });
            }
            return Some(|y, _, d, b, t| {
                avx512_y_to_rgb_row::<CN, false>(b, t, y, d, 0, y.len());
            });
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            use crate::avx2::avx2_y_to_rgba_row;
            return Some(if limited {
                avx2_y_to_rgba_row::<CN, ALPHA, true>
            } else {
                avx2_y_to_rgba_row::<CN, ALPHA, false>
            });
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        if limited && std::arch::is_x86_feature_detected!("sse4.1") {
            return Some(crate::sse::sse_y_to_rgba_row::<CN, ALPHA>);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if limited && !ALPHA {
            return Some(|y, _, d, b, t| {
                unsafe { crate::wasm32::wasm_y_to_rgb_row::<CN>(b, t, y, d, 0, y.len()) };
            });
        }
        let _ = limited;
        None
    }
}

fn y_to_rgbx<const CN: u8>(
    image: &YuvGrayImage<u8>,
    dst: &mut [u8],
    stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    gray_to_rgb::<_, CN, 8, false>(
        image,
        None,
        dst,
        stride,
        range,
        matrix,
        handler8::<CN, false>(range),
    )
}

/// Convert YUV 400 planar format to RGB format.
///
/// This function takes YUV 400 planar format data with 8-bit precision,
/// and converts it to RGB format with 8-bit per channel precision.
///
/// # Arguments
///
/// * `gray_image` - Source YUV gray image.
/// * `rgb_data` - A mutable slice to store the converted RGB data.
/// * `range` - The YUV range (limited or full).
/// * `matrix` - The YUV standard matrix (BT.601 or BT.709 or BT.2020 or other).
///
/// # Errors
///
/// Returns an error for invalid dimensions, strides or buffer lengths.
///
pub fn yuv400_to_rgb(
    gray_image: &YuvGrayImage<u8>,
    rgb: &mut [u8],
    rgb_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    y_to_rgbx::<{ YuvSourceChannels::Rgb as u8 }>(gray_image, rgb, rgb_stride, range, matrix)
}

/// Convert YUV 400 planar format to BGR format.
///
/// This function takes YUV 400 planar format data with 8-bit precision,
/// and converts it to BGR format with 8-bit per channel precision.
///
/// # Arguments
///
/// * `gray_image` - Source YUV gray image.
/// * `rgb_data` - A mutable slice to store the converted BGR data.
/// * `range` - The YUV range (limited or full).
/// * `matrix` - The YUV standard matrix (BT.601 or BT.709 or BT.2020 or other).
///
/// # Errors
///
/// Returns an error for invalid dimensions, strides or buffer lengths.
///
pub fn yuv400_to_bgr(
    gray_image: &YuvGrayImage<u8>,
    bgr: &mut [u8],
    bgr_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    y_to_rgbx::<{ YuvSourceChannels::Rgb as u8 }>(gray_image, bgr, bgr_stride, range, matrix)
}

/// Convert YUV 400 planar format to RGBA format.
///
/// This function takes YUV 400 planar format data with 8-bit precision,
/// and converts it to RGBA format with 8-bit per channel precision.
///
/// # Arguments
///
/// * `gray_image` - Source YUV gray image.
/// * `rgba_data` - A mutable slice to store the converted RGBA data.
/// * `range` - The YUV range (limited or full).
/// * `matrix` - The YUV standard matrix (BT.601 or BT.709 or BT.2020 or other).
///
/// # Errors
///
/// Returns an error for invalid dimensions, strides or buffer lengths.
///
pub fn yuv400_to_rgba(
    gray_image: &YuvGrayImage<u8>,
    rgba: &mut [u8],
    rgba_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    y_to_rgbx::<{ YuvSourceChannels::Rgba as u8 }>(gray_image, rgba, rgba_stride, range, matrix)
}

/// Convert YUV 400 planar format to BGRA format.
///
/// This function takes YUV 400 planar format data with 8-bit precision,
/// and converts it to BGRA format with 8-bit per channel precision.
///
/// # Arguments
///
/// * `gray_image` - Source YUV gray image.
/// * `bgra_data` - A mutable slice to store the converted BGRA data.
/// * `range` - The YUV range (limited or full).
/// * `matrix` - The YUV standard matrix (BT.601 or BT.709 or BT.2020 or other).
///
/// # Errors
///
/// Returns an error for invalid dimensions, strides or buffer lengths.
///
pub fn yuv400_to_bgra(
    gray_image: &YuvGrayImage<u8>,
    bgra: &mut [u8],
    bgra_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    y_to_rgbx::<{ YuvSourceChannels::Rgba as u8 }>(gray_image, bgra, bgra_stride, range, matrix)
}

#[cfg(test)]
mod tests {
    use crate::*;
    use YuvStandardMatrix::Bt709;

    // Check every legal input code, including half-way values and headroom.
    macro_rules! check_depth {
        ($depth:literal, $t:ty, $rgb:ident, $rgba:ident, $drop:ident, $keep:ident) => {{
            let max = (1i32 << $depth) - 1;
            let y: Vec<$t> = (0..=max).map(|v| v as $t).collect();
            let a: Vec<$t> = y.iter().rev().copied().collect();
            let n = y.len() as u32;
            let src = YuvGrayAlphaImage {
                y_plane: &y,
                y_stride: n,
                a_plane: &a,
                a_stride: n,
                width: n,
                height: 1,
            };
            let mut rgb = vec![0; y.len() * 3];
            let mut rgba = vec![0; y.len() * 4];
            let mut drop = rgb.clone();
            let mut keep = rgba.clone();
            for range in [YuvRange::Limited, YuvRange::Full] {
                $rgb(&src.luma(), &mut rgb, n * 3, range, Bt709).unwrap();
                $rgba(&src.luma(), &mut rgba, n * 4, range, Bt709).unwrap();
                $drop(&src, &mut drop, n * 3, range, Bt709).unwrap();
                $keep(&src, &mut keep, n * 4, range, Bt709).unwrap();
                assert_eq!(drop, rgb);
                let bias = 16 << ($depth - 8);
                let span = 219 << ($depth - 8);
                let scale = (max * 8192 + span / 2) / span;
                for (i, &l) in y.iter().enumerate() {
                    let sample = |alpha: bool| {
                        if range == YuvRange::Full {
                            return l;
                        }
                        let round = if $depth == 8
                            || (!alpha
                                && cfg!(all(target_arch = "aarch64", target_feature = "neon")))
                        {
                            4096
                        } else {
                            4095
                        };
                        (((l as i32 - bias) * scale + round) >> 13).clamp(0, max) as $t
                    };
                    let v = sample(false);
                    assert_eq!(&rgb[i * 3..][..3], &[v; 3], "RGB at {i}");
                    assert_eq!(&rgba[i * 4..][..4], &[v, v, v, max as $t], "RGBA at {i}");
                    let v = sample(true);
                    assert_eq!(&keep[i * 4..][..4], &[v, v, v, a[i]], "YA at {i}");
                }
            }
        }};
    }

    #[test]
    fn gray_all_codes() {
        check_depth!(
            8,
            u8,
            yuv400_to_rgb,
            yuv400_to_rgba,
            yuv400_alpha_to_rgb,
            yuv400_alpha_to_rgba
        );
        check_depth!(
            10,
            u16,
            y010_to_rgb10,
            y010_to_rgba10,
            y010_alpha_to_rgb10,
            y010_alpha_to_rgba10
        );
        check_depth!(
            12,
            u16,
            y012_to_rgb12,
            y012_to_rgba12,
            y012_alpha_to_rgb12,
            y012_alpha_to_rgba12
        );
        check_depth!(
            14,
            u16,
            y014_to_rgb14,
            y014_to_rgba14,
            y014_alpha_to_rgb14,
            y014_alpha_to_rgba14
        );
        check_depth!(
            16,
            u16,
            y016_to_rgb16,
            y016_to_rgba16,
            y016_alpha_to_rgb16,
            y016_alpha_to_rgba16
        );
    }

    #[test]
    fn gray_strides_and_partial_rows() {
        for w in [1usize, 7, 8, 9, 15, 16, 17, 30, 31, 32, 33, 63, 64, 65, 97] {
            let ys = w + 3;
            let a_stride = w + 5;
            let stride = 4 * w + 7;
            let y: Vec<_> = (0..ys * 4).map(|i| (i * 61) as u8).collect();
            let a: Vec<_> = (0..a_stride * 4).map(|i| (i * 23) as u8).collect();
            for trim in [false, true] {
                let src = YuvGrayAlphaImage {
                    y_plane: &y[..if trim { 2 * ys + w } else { y.len() }],
                    y_stride: ys as _,
                    a_plane: &a[..if trim { 2 * a_stride + w } else { a.len() }],
                    a_stride: a_stride as _,
                    width: w as _,
                    height: 3,
                };
                for range in [YuvRange::Full, YuvRange::Limited] {
                    for alpha in [false, true] {
                        let mut data = vec![0x35; stride * 4];
                        let len = if trim { 2 * stride + 4 * w } else { data.len() };
                        let dst = &mut data[..len];
                        if alpha {
                            yuv400_alpha_to_bgra(&src, dst, stride as _, range, Bt709).unwrap();
                        } else {
                            yuv400_to_bgra(&src.luma(), dst, stride as _, range, Bt709).unwrap();
                        }
                        let mut expected = vec![0x35; stride * 4];
                        for row in 0..3 {
                            for i in 0..w {
                                let mut v = y[row * ys + i];
                                if range == YuvRange::Limited {
                                    v = (((v as i32 - 16) * 255 + 109) / 219).clamp(0, 255) as u8;
                                }
                                let opacity = if alpha { a[row * a_stride + i] } else { 255 };
                                expected[row * stride + i * 4..][..4]
                                    .copy_from_slice(&[v, v, v, opacity]);
                            }
                        }
                        assert_eq!(data, expected, "width {w}, alpha {alpha}, trimmed {trim}");
                    }
                }
            }
        }
    }

    #[test]
    fn gray_invalid_planes_return_errors() {
        let mut image = YuvGrayAlphaImage {
            y_plane: &[0u16; 6],
            y_stride: 3,
            a_plane: &[0u16; 5],
            a_stride: 3,
            width: 3,
            height: 2,
        };
        let mut dst = [5; 24];
        let full = YuvRange::Full;
        assert!(y012_alpha_to_rgb12(&image, &mut dst, 9, full, Bt709).is_err());
        assert!(y012_alpha_to_rgba12(&image, &mut dst, 12, full, Bt709).is_err());
        image.a_plane = &[0; 6];
        assert!(y012_alpha_to_rgba12(&image, &mut dst, 11, full, Bt709).is_err());
        assert!(y012_to_rgba12(&image.luma(), &mut dst[..23], 12, full, Bt709).is_err());
        image.y_plane = &[0; 5];
        assert!(y012_to_rgba12(&image.luma(), &mut dst, 12, full, Bt709).is_err());
        assert_eq!(dst, [5; 24]);
    }
}
