/*
 * Copyright (c) Radzivon Bartoshyk, 11/2024. All rights reserved.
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
use criterion::{criterion_group, criterion_main, Criterion};
use image::{GenericImageView, ImageReader};
use std::hint::black_box;
use yuv::{
    rgb10_to_i010, rgb10_to_i210, rgb10_to_i410, rgba10_to_i010, rgba10_to_i210, rgba10_to_i410,
    rgba12_to_i212, rgba12_to_i412, rgba16_to_i016, rgba16_to_i216, rgba16_to_i416,
    YuvBiPlanarImageMut, YuvChromaSubsampling, YuvConversionMode, YuvPlanarImageMut, YuvRange,
    YuvStandardMatrix,
};
use yuv_sys::{rs_I010ToABGR, rs_I210ToABGR};

pub fn criterion_benchmark(c: &mut Criterion) {
    let img = ImageReader::open("../assets/bench.jpg")
        .unwrap()
        .decode()
        .unwrap();
    let dimensions = img.dimensions();
    let components = 3;
    let stride = dimensions.0 as usize * components;
    let img_16 = img.to_rgb16();
    let src_bytes = img_16.iter().map(|&x| (x >> 6) as u16).collect::<Vec<_>>();

    let mut planar_image =
        YuvPlanarImageMut::<u16>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv420);

    rgb10_to_i010(
        &mut planar_image,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    let fixed_planar = planar_image.to_fixed();

    let rgba_image = img.to_rgba16().iter().map(|&x| x >> 6).collect::<Vec<_>>();

    c.bench_function("yuvutils RGB10 -> YUV10 4:2:0", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgb10_to_i010(
                &mut test_planar,
                &src_bytes,
                stride as u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA10 -> YUV10 4:2:0", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba10_to_i010(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA12 -> YUV12 4:2:0", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba10_to_i010(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA16 -> YUV16 4:2:0", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba16_to_i016(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA10 -> YUV10 4:2:2", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        );
        b.iter(|| {
            rgba10_to_i210(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA12 -> I212", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        );
        b.iter(|| {
            rgba12_to_i212(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA16 -> I216", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        );
        b.iter(|| {
            rgba16_to_i216(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA10 -> YUV 4:4:4", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv444,
        );
        b.iter(|| {
            rgba10_to_i410(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA12 -> I412", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv444,
        );
        b.iter(|| {
            rgba12_to_i412(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA16 -> I416", |b| {
        let mut test_planar = YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv444,
        );
        b.iter(|| {
            rgba16_to_i416(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    macro_rules! decode {
        ($name:expr, $image:ident, $convert:ident, $channels:literal $(, $mode:expr)?) => {{
            let stride = dimensions.0 * $channels;
            let mut dst = vec![Default::default(); stride as usize * dimensions.1 as usize];
            c.bench_function(concat!("yuvutils ", $name), |b| {
                b.iter(|| {
                    yuv::$convert(
                        black_box(&$image),
                        black_box(&mut dst),
                        stride,
                        YuvRange::Limited,
                        YuvStandardMatrix::Bt601,
                        $($mode,)?
                    )
                    .unwrap();
                })
            });
        }};
    }

    macro_rules! biplanar {
        ($name:literal, $sampling:ident, $samples:ident, $encode:ident, $rgb:ident, $rgba:ident $(, $rgb10:ident, $rgba10:ident)?) => {{
            let mut image = YuvBiPlanarImageMut::<u16>::alloc(
                dimensions.0,
                dimensions.1,
                YuvChromaSubsampling::$sampling,
            );
            yuv::$encode(
                &mut image,
                &$samples,
                stride as u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
            let src = image.to_fixed();
            decode!(
                concat!($name, " -> RGB8"),
                src,
                $rgb,
                3,
                YuvConversionMode::Balanced
            );
            decode!(
                concat!($name, " -> RGBA8"),
                src,
                $rgba,
                4,
                YuvConversionMode::Balanced
            );
            $(decode!(concat!($name, " -> RGB10"), src, $rgb10, 3);
            decode!(concat!($name, " -> RGBA10"), src, $rgba10, 4);)?
        }};
    }

    biplanar!(
        "P010",
        Yuv420,
        src_bytes,
        rgb10_to_p010,
        p010_to_rgb,
        p010_to_rgba,
        p010_to_rgb10,
        p010_to_rgba10
    );
    biplanar!(
        "P210",
        Yuv422,
        src_bytes,
        rgb10_to_p210,
        p210_to_rgb,
        p210_to_rgba,
        p210_to_rgb10,
        p210_to_rgba10
    );
    biplanar!(
        "P410",
        Yuv444,
        src_bytes,
        rgb10_to_p410,
        p410_to_rgb,
        p410_to_rgba,
        p410_to_rgb10,
        p410_to_rgba10
    );

    decode!("YUV10 4:2:0 -> RGB10", fixed_planar, i010_to_rgb10, 3);
    decode!("YUV10 4:2:0 -> RGBA10", fixed_planar, i010_to_rgba10, 4);
    decode!("YUV10 4:2:0 -> RGB8", fixed_planar, i010_to_rgb, 3);
    decode!("YUV10 4:2:0 -> RGBA8", fixed_planar, i010_to_rgba, 4);
    decode!(
        "YUV10 4:2:0 Bilinear -> RGBA10",
        fixed_planar,
        i010_to_rgba10_bilinear,
        4
    );
    decode!("YUV10 4:2:0 -> RGBAF16", fixed_planar, i010_to_rgba_f16, 4);

    c.bench_function("libyuv YUV10 4:2:0 -> RGBA8", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| unsafe {
            rs_I010ToABGR(
                fixed_planar.y_plane.as_ptr(),
                fixed_planar.y_stride as i32,
                fixed_planar.u_plane.as_ptr(),
                fixed_planar.u_stride as i32,
                fixed_planar.v_plane.as_ptr(),
                fixed_planar.v_stride as i32,
                rgb_bytes.as_mut_ptr(),
                dimensions.0 as i32 * 4i32,
                fixed_planar.width as i32,
                fixed_planar.height as i32,
            );
        })
    });

    let mut planar_image422 =
        YuvPlanarImageMut::<u16>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv422);

    rgb10_to_i210(
        &mut planar_image422,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    let fixed_planar422 = planar_image422.to_fixed();

    decode!("YUV10 4:2:2 -> RGB10", fixed_planar422, i210_to_rgb10, 3);
    decode!("YUV10 4:2:2 -> RGBA10", fixed_planar422, i210_to_rgba10, 4);
    decode!("YUV10 4:2:2 -> RGB8", fixed_planar422, i210_to_rgb, 3);
    decode!("YUV10 4:2:2 -> RGBA8", fixed_planar422, i210_to_rgba, 4);
    decode!(
        "YUV10 4:2:2 Bilinear -> RGBA10",
        fixed_planar422,
        i210_to_rgba10_bilinear,
        4
    );

    c.bench_function("libyuv YUV10 4:2:2 -> RGBA8", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| unsafe {
            rs_I210ToABGR(
                fixed_planar422.y_plane.as_ptr(),
                fixed_planar422.y_stride as i32,
                fixed_planar422.u_plane.as_ptr(),
                fixed_planar422.u_stride as i32,
                fixed_planar422.v_plane.as_ptr(),
                fixed_planar422.v_stride as i32,
                rgb_bytes.as_mut_ptr(),
                dimensions.0 as i32 * 4i32,
                fixed_planar422.width as i32,
                fixed_planar422.height as i32,
            );
        })
    });

    let mut planar_image444 =
        YuvPlanarImageMut::<u16>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv444);

    rgb10_to_i410(
        &mut planar_image444,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    let fixed_planar444 = planar_image444.to_fixed();

    decode!("YUV10 4:4:4 -> RGB10", fixed_planar444, i410_to_rgb10, 3);
    decode!("YUV10 4:4:4 -> RGBA10", fixed_planar444, i410_to_rgba10, 4);
    decode!("YUV10 4:4:4 -> RGB8", fixed_planar444, i410_to_rgb, 3);
    decode!("YUV10 4:4:4 -> RGBA8", fixed_planar444, i410_to_rgba, 4);
    let samples12 = img_16.iter().map(|x| x >> 4).collect::<Vec<_>>();
    macro_rules! planar12 {
        ($name:literal, $sampling:ident, $encode:ident, $rgb:ident, $rgba:ident) => {{
            let mut image = YuvPlanarImageMut::<u16>::alloc(
                dimensions.0,
                dimensions.1,
                YuvChromaSubsampling::$sampling,
            );
            yuv::$encode(
                &mut image,
                &samples12,
                stride as u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
            let src = image.to_fixed();
            decode!(concat!($name, " -> RGB8"), src, $rgb, 3);
            decode!(concat!($name, " -> RGBA8"), src, $rgba, 4);
        }};
    }
    planar12!(
        "YUV12 4:2:0",
        Yuv420,
        rgb12_to_i012,
        i012_to_rgb,
        i012_to_rgba
    );
    biplanar!(
        "P012",
        Yuv420,
        samples12,
        rgb12_to_p012,
        p012_to_rgb,
        p012_to_rgba
    );
    planar12!(
        "YUV12 4:2:2",
        Yuv422,
        rgb12_to_i212,
        i212_to_rgb,
        i212_to_rgba
    );
    biplanar!(
        "P212",
        Yuv422,
        samples12,
        rgb12_to_p212,
        p212_to_rgb,
        p212_to_rgba
    );
    planar12!(
        "YUV12 4:4:4",
        Yuv444,
        rgb12_to_i412,
        i412_to_rgb,
        i412_to_rgba
    );
    biplanar!(
        "P412",
        Yuv444,
        samples12,
        rgb12_to_p412,
        p412_to_rgb,
        p412_to_rgba
    );
    // Map luma to studio range and leave the independent alpha at full range.
    let luma = img.to_luma16();
    macro_rules! gray {
        ($depth:literal, $rgb:ident, $rgba:ident, $drop:ident, $keep:ident) => {{
            let scale = 1u32 << ($depth - 8);
            let y: Vec<u16> = luma
                .iter()
                .map(|&v| (16 * scale + (v as u32 * 219 * scale + 32767) / 65535) as u16)
                .collect();
            let alpha: Vec<_> = img_16
                .chunks_exact(3)
                .map(|px| px[1] >> (16 - $depth))
                .collect();
            let gray = yuv::YuvGrayImage {
                y_plane: &y,
                y_stride: dimensions.0,
                width: dimensions.0,
                height: dimensions.1,
            };
            let ya = yuv::YuvGrayAlphaImage {
                y_plane: &y,
                y_stride: dimensions.0,
                a_plane: &alpha,
                a_stride: dimensions.0,
                width: dimensions.0,
                height: dimensions.1,
            };
            decode!(concat!("Y0", $depth, " -> RGB", $depth), gray, $rgb, 3);
            decode!(concat!("Y0", $depth, " -> RGBA", $depth), gray, $rgba, 4);
            decode!(concat!("Y0", $depth, "A -> RGB", $depth), ya, $drop, 3);
            decode!(concat!("Y0", $depth, "A -> RGBA", $depth), ya, $keep, 4);
        }};
    }
    gray!(
        10,
        y010_to_rgb10,
        y010_to_rgba10,
        y010_alpha_to_rgb10,
        y010_alpha_to_rgba10
    );
    gray!(
        12,
        y012_to_rgb12,
        y012_to_rgba12,
        y012_alpha_to_rgb12,
        y012_alpha_to_rgba12
    );
    gray!(
        14,
        y014_to_rgb14,
        y014_to_rgba14,
        y014_alpha_to_rgb14,
        y014_alpha_to_rgba14
    );
    gray!(
        16,
        y016_to_rgb16,
        y016_to_rgba16,
        y016_alpha_to_rgb16,
        y016_alpha_to_rgba16
    );
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
