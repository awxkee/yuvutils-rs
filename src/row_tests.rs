/*
 * Copyright (c) Radzivon Bartoshyk, 12/2026. All rights reserved.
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
use crate::*;
use std::fmt::Debug;

const W: usize = 192;
const H: usize = 3;

// Match a prefix of an integral number of vectors, including below-black Y,
// unpaired chroma and the unpaired final row in 4:2:0. Leave output padding
// between rows and end the destination exactly at the last active pixel.
fn check_widths<T: Copy + Eq + Debug + From<u8>>(
    channels: usize,
    convert: impl Fn(u32, &mut [T], u32) -> Result<(), YuvError>,
) {
    let stride = W * channels + 5;
    let mut reference = vec![T::from(0); H * stride];
    convert(W as u32, &mut reference, stride as u32).unwrap();
    // Exercise every possible remainder through two 64-pixel blocks.
    for width in 1..=129 {
        let active = width * channels;
        let step = active + 5;
        let mut actual = vec![T::from(0xab); H * step - 5];
        convert(width as u32, &mut actual, step as u32).unwrap();
        for (i, (a, b)) in actual
            .chunks(step)
            .zip(reference.chunks(stride))
            .enumerate()
        {
            assert_eq!(&a[..active], &b[..active], "width {width}, row {i}");
            assert!(a[active..].iter().all(|&x| x == T::from(0xab)));
        }
    }
}

#[test]
fn planar_and_nv_tails_match_full_vectors() {
    let plane = |step: usize| (0..W * H).map(|i| (i * step + 3) as u8).collect::<Vec<_>>();
    let y = plane(59);
    let u = plane(113);
    let v = plane(37);
    let uv: Vec<_> = u.iter().zip(&v).flat_map(|(&a, &b)| [a, b]).collect();
    let matrix = YuvStandardMatrix::Bt709;
    for range in [YuvRange::Limited, YuvRange::Full] {
        use YuvChromaSubsampling::*;
        for sampling in [Yuv420, Yuv422, Yuv444] {
            let planar = match sampling {
                Yuv420 => yuv420_to_rgb,
                Yuv422 => yuv422_to_rgb,
                Yuv444 => yuv444_to_rgb,
            };
            check_widths(3, |width, out, stride| {
                let image = YuvPlanarImage {
                    y_plane: &y,
                    y_stride: W as u32,
                    u_plane: &u,
                    u_stride: W as u32,
                    v_plane: &v,
                    v_stride: W as u32,
                    width,
                    height: H as u32,
                };
                planar(&image, out, stride, range, matrix)
            });
            let nv = match sampling {
                Yuv420 => yuv_nv12_to_rgba,
                Yuv422 => yuv_nv16_to_rgba,
                Yuv444 => yuv_nv24_to_rgba,
            };
            for mode in [
                YuvConversionMode::Balanced,
                #[cfg(feature = "fast_mode")]
                YuvConversionMode::Fast,
                #[cfg(feature = "professional_mode")]
                YuvConversionMode::Professional,
            ] {
                check_widths(4, |width, out, stride| {
                    let image = YuvBiPlanarImage {
                        y_plane: &y,
                        y_stride: W as u32,
                        uv_plane: &uv,
                        uv_stride: 2 * W as u32,
                        width,
                        height: H as u32,
                    };
                    nv(&image, out, stride, range, matrix, mode)
                });
            }
        }
    }
}

#[test]
fn high_depth_tails_match_full_vectors() {
    let plane = |n, step: usize| {
        (0..n)
            .map(|i| ((i * step + 31) as u16).to_le())
            .collect::<Vec<_>>()
    };
    let y = plane(W * H, 10617);
    let uv = plane(2 * W * H, 23341);
    let matrix = YuvStandardMatrix::Bt709;
    for range in [YuvRange::Limited, YuvRange::Full] {
        let image = |width| YuvBiPlanarImage {
            y_plane: &y,
            y_stride: W as u32,
            uv_plane: &uv,
            uv_stride: 2 * W as u32,
            width,
            height: H as u32,
        };
        for to_words in [
            p010_to_rgb10,
            p210_to_rgb10,
            p410_to_rgb10,
            p012_to_rgb12,
            p212_to_rgb12,
            p412_to_rgb12,
        ] {
            check_widths(3, |width, out, stride| {
                to_words(&image(width), out, stride, range, matrix)
            });
        }
        for to_bytes in [
            p010_to_rgba,
            p210_to_rgba,
            p410_to_rgba,
            p012_to_rgba,
            p212_to_rgba,
            p412_to_rgba,
        ] {
            for mode in [
                YuvConversionMode::Balanced,
                #[cfg(feature = "professional_mode")]
                YuvConversionMode::Professional,
            ] {
                check_widths(4, |width, out, stride| {
                    to_bytes(&image(width), out, stride, range, matrix, mode)
                });
            }
        }
        check_widths(4, |width, out, stride| {
            let gray = YuvGrayAlphaImage {
                y_plane: &y,
                y_stride: W as u32,
                a_plane: &uv,
                a_stride: W as u32,
                width,
                height: H as u32,
            };
            y016_alpha_to_rgba16(&gray, out, stride, range, matrix)
        });
    }
}
