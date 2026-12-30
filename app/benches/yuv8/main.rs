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
    gbr_to_rgba, icgc_ro210_to_rgba, icgc_ro410_to_rgba, rdp_rgba_to_yuv444, rgb_to_gbr,
    rgb_to_icgc_ro410, rgb_to_yuv400, rgb_to_yuv420, rgb_to_yuv422, rgb_to_yuv444, rgb_to_yuv_nv12,
    rgb_to_yuv_nv16, rgb_to_yuv_nv24, rgba_to_icgc_ro210, rgba_to_icgc_ro410, rgba_to_yuv420,
    rgba_to_yuv422, rgba_to_yuv444, rgba_to_yuv_nv12, vyua_to_rgba, ycgco420_to_rgba,
    ycgco422_to_rgba, ycgco444_to_rgba, yuv400_to_rgba, yuv420_to_rgb, yuv420_to_rgba,
    yuv420_to_rgba_bilinear, yuv422_to_rgb, yuv422_to_rgba, yuv422_to_rgba_bilinear, yuv444_to_rgb,
    yuv444_to_rgba, yuv_nv12_to_rgb, yuv_nv12_to_rgba, yuv_nv16_to_rgb, yuv_nv16_to_rgba,
    yuv_nv24_to_rgb, yuv_nv24_to_rgba, YuvBiPlanarImage, YuvBiPlanarImageMut, YuvChromaSubsampling,
    YuvConversionMode, YuvGrayImageMut, YuvPackedImage, YuvPlanarImage, YuvPlanarImageMut,
    YuvRange, YuvStandardMatrix,
};
use yuv_sys::{
    rs_ABGRToI420, rs_ABGRToJ422, rs_ABGRToNV21, rs_I400ToARGB, rs_I420ToABGR, rs_I420ToRAW,
    rs_I422ToABGR, rs_I444ToABGR, rs_NV12ToRAW, rs_RAWToI420,
};

pub fn criterion_benchmark(c: &mut Criterion) {
    let mut c = c.benchmark_group("YUV 8");
    c.sample_size(500);
    c.measurement_time(std::time::Duration::from_secs(7));

    let img = ImageReader::open("../assets/bench.jpg")
        .unwrap()
        .decode()
        .unwrap();
    let dimensions = img.dimensions();
    let components = 3;
    let stride = dimensions.0 as usize * components;
    let src_bytes = img.as_bytes();

    let mut planar_image =
        YuvPlanarImageMut::<u8>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv420);

    let mut gbr_image =
        YuvPlanarImageMut::<u8>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv444);

    let mut bi_planar_image =
        YuvBiPlanarImageMut::<u8>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv420);

    let mut bi_planar_image422 =
        YuvBiPlanarImageMut::<u8>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv422);

    let mut gray_image = YuvGrayImageMut::<u8>::alloc(dimensions.0, dimensions.1);

    rgb_to_gbr(&mut gbr_image, &src_bytes, stride as u32, YuvRange::Limited).unwrap();

    rgb_to_yuv400(
        &mut gray_image,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    rgb_to_yuv420(
        &mut planar_image,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    rgb_to_yuv_nv12(
        &mut bi_planar_image,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    rgb_to_yuv_nv16(
        &mut bi_planar_image422,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    let mut bi_planar_image444 =
        YuvBiPlanarImageMut::<u8>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv444);
    rgb_to_yuv_nv24(
        &mut bi_planar_image444,
        src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();
    let fixed_bi_planar444 = bi_planar_image444.to_fixed();

    let fixed_bi_planar = bi_planar_image.to_fixed();

    let fixed_bi_planar422 = bi_planar_image422.to_fixed();

    let fixed_planar = planar_image.to_fixed();

    let rgba_image = img.to_rgba8();
    let fixed_gbr = gbr_image.to_fixed();

    let fixed_gray = gray_image.to_fixed();

    /*c.bench_function("yuvutils YCgCo-Re 4:4:4 -> RGBA", |b| {
        let mut rgb_bytes = vec![black_box(0u8); dimensions.0 as usize * 4 * dimensions.1 as usize];
        let mut image = black_box(YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv444,
        ));
        rgba_to_icgc_ro410(&mut image, &rgb_bytes, dimensions.0 * 4u32, YuvRange::Full).unwrap();
        let fixed_image = image.to_fixed();
        b.iter(|| {
            icgc_ro410_to_rgba(
                black_box(&fixed_image),
                black_box(&mut rgb_bytes),
                dimensions.0 * 4u32,
                YuvRange::Full,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YCgCo-Re 4:4:4 Limited -> RGBA", |b| {
        let mut rgb_bytes = vec![black_box(0u8); dimensions.0 as usize * 4 * dimensions.1 as usize];
        let mut image = black_box(YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv444,
        ));
        rgba_to_icgc_ro410(
            &mut image,
            &rgb_bytes,
            dimensions.0 * 4u32,
            YuvRange::Limited,
        )
        .unwrap();
        let fixed_image = image.to_fixed();
        b.iter(|| {
            icgc_ro410_to_rgba(
                black_box(&fixed_image),
                black_box(&mut rgb_bytes),
                dimensions.0 * 4u32,
                YuvRange::Limited,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YCgCo-Re 4:2:2 -> RGBA", |b| {
        let mut rgb_bytes = vec![black_box(0u8); dimensions.0 as usize * 4 * dimensions.1 as usize];
        let mut image = black_box(YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        ));
        rgba_to_icgc_ro210(&mut image, &rgb_bytes, dimensions.0 * 4u32, YuvRange::Full).unwrap();
        let fixed_image = image.to_fixed();
        b.iter(|| {
            icgc_ro210_to_rgba(
                black_box(&fixed_image),
                black_box(&mut rgb_bytes),
                dimensions.0 * 4u32,
                YuvRange::Full,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YCgCo-Re 4:2:2 Limited -> RGBA", |b| {
        let mut rgb_bytes = vec![black_box(0u8); dimensions.0 as usize * 4 * dimensions.1 as usize];
        let mut image = black_box(YuvPlanarImageMut::<u16>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        ));
        rgba_to_icgc_ro210(
            &mut image,
            &rgb_bytes,
            dimensions.0 * 4u32,
            YuvRange::Limited,
        )
        .unwrap();
        let fixed_image = image.to_fixed();
        b.iter(|| {
            icgc_ro210_to_rgba(
                black_box(&fixed_image),
                black_box(&mut rgb_bytes),
                dimensions.0 * 4u32,
                YuvRange::Limited,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils GBR -> RGBA Limited", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            gbr_to_rgba(
                &fixed_gbr,
                &mut rgb_bytes,
                dimensions.0 * 4,
                YuvRange::Limited,
            )
            .unwrap();
        })
    });

    */
    c.bench_function("yuvutils RGB -> YUV 4:2:0 Fast", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgb_to_yuv420(
                &mut test_planar,
                &src_bytes,
                stride as u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGB -> YUV 4:2:0 Balanced", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgb_to_yuv420(
                &mut test_planar,
                &src_bytes,
                stride as u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGB -> YUV 4:2:0 Professional", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgb_to_yuv420(
                &mut test_planar,
                &src_bytes,
                stride as u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Professional,
            )
            .unwrap();
        })
    });

    c.bench_function("libyuv RGB -> YUV 4:2:0", |b| {
        let mut dst = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| unsafe {
            rs_RAWToI420(
                src_bytes.as_ptr(),
                stride as i32,
                dst.y_plane.borrow_mut().as_mut_ptr(),
                dst.y_stride as i32,
                dst.u_plane.borrow_mut().as_mut_ptr(),
                dst.u_stride as i32,
                dst.v_plane.borrow_mut().as_mut_ptr(),
                dst.v_stride as i32,
                dst.width as i32,
                dst.height as i32,
            );
        });
    });

    c.bench_function("yuvutils RGBA -> YUV 4:2:0 Fast", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba_to_yuv420(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> YUV 4:2:0 Balanced", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba_to_yuv420(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> YUV 4:2:0 Professional", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba_to_yuv420(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Professional,
            )
            .unwrap();
        })
    });

    c.bench_function("libyuv RGBA -> YUV 4:2:0", |b| {
        let mut dst = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| unsafe {
            rs_ABGRToI420(
                rgba_image.as_ptr(),
                dimensions.0 as i32 * 4,
                dst.y_plane.borrow_mut().as_mut_ptr(),
                dst.y_stride as i32,
                dst.u_plane.borrow_mut().as_mut_ptr(),
                dst.u_stride as i32,
                dst.v_plane.borrow_mut().as_mut_ptr(),
                dst.v_stride as i32,
                dst.width as i32,
                dst.height as i32,
            );
        });
    });

    c.bench_function("yuvutils RGBA -> YUV 4:2:2 Fast", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        );
        b.iter(|| {
            rgba_to_yuv422(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> YUV 4:2:2 Balanced", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        );
        b.iter(|| {
            rgba_to_yuv422(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> YUV 4:2:2 Professional", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        );
        b.iter(|| {
            rgba_to_yuv422(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Professional,
            )
            .unwrap();
        })
    });

    c.bench_function("libyuv RGBA -> YUV 4:2:2", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv422,
        );
        b.iter(|| unsafe {
            rs_ABGRToJ422(
                rgba_image.as_ptr(),
                dimensions.0 as i32 * 4i32,
                test_planar.y_plane.borrow_mut().as_mut_ptr(),
                test_planar.y_stride as i32,
                test_planar.u_plane.borrow_mut().as_mut_ptr(),
                test_planar.u_stride as i32,
                test_planar.v_plane.borrow_mut().as_mut_ptr(),
                test_planar.v_stride as i32,
                test_planar.width as i32,
                test_planar.height as i32,
            );
        })
    });

    c.bench_function("yuvutils RGBA -> YUV 4:4:4 Fast", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv444,
        );
        b.iter(|| {
            rgba_to_yuv444(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> YUV 4:4:4 Balanced", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv444,
        );
        b.iter(|| {
            rgba_to_yuv444(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> YUV 4:4:4 Professional", |b| {
        let mut test_planar = YuvPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv444,
        );
        b.iter(|| {
            rgba_to_yuv444(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Professional,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YUV NV16 -> RGB", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 3 * dimensions.1 as usize];
        b.iter(|| {
            yuv_nv16_to_rgb(
                &fixed_bi_planar422,
                &mut rgb_bytes,
                dimensions.0 * 3u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGB -> NV21", |b| {
        let mut test_planar = YuvBiPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgb_to_yuv_nv12(
                &mut test_planar,
                &src_bytes,
                stride as u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> NV21 Fast", |b| {
        let mut test_planar = YuvBiPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba_to_yuv_nv12(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> NV21 Balanced", |b| {
        let mut test_planar = YuvBiPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba_to_yuv_nv12(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils RGBA -> NV21 Professional", |b| {
        let mut test_planar = YuvBiPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rgba_to_yuv_nv12(
                &mut test_planar,
                &rgba_image,
                dimensions.0 * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Professional,
            )
            .unwrap();
        })
    });

    c.bench_function("libyuv RGBA -> NV21", |b| unsafe {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        let mut test_bi_planar = YuvBiPlanarImageMut::<u8>::alloc(
            dimensions.0,
            dimensions.1,
            YuvChromaSubsampling::Yuv420,
        );
        b.iter(|| {
            rs_ABGRToNV21(
                rgb_bytes.as_ptr(),
                dimensions.0 as i32 * 4i32,
                test_bi_planar.y_plane.borrow_mut().as_mut_ptr(),
                test_bi_planar.y_stride as i32,
                test_bi_planar.uv_plane.borrow_mut().as_mut_ptr(),
                test_bi_planar.uv_stride as i32,
                dimensions.0 as i32,
                dimensions.1 as i32,
            );
        });
    });

    c.bench_function("yuvutils YUV NV12 -> RGB Fast", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 3 * dimensions.1 as usize];
        b.iter(|| {
            yuv_nv12_to_rgb(
                &fixed_bi_planar,
                &mut rgb_bytes,
                dimensions.0 * 3u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YUV NV12 -> RGB Professional", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 3 * dimensions.1 as usize];
        b.iter(|| {
            yuv_nv12_to_rgb(
                &fixed_bi_planar,
                &mut rgb_bytes,
                dimensions.0 * 3u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Professional,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YUV NV12 -> RGBA Fast", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            yuv_nv12_to_rgba(
                &fixed_bi_planar,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Fast,
            )
            .unwrap();
        })
    });

    type ConvertNv = fn(
        &YuvBiPlanarImage<u8>,
        &mut [u8],
        u32,
        YuvRange,
        YuvStandardMatrix,
        YuvConversionMode,
    ) -> Result<(), yuv::YuvError>;
    let bi_planar: [(_, _, ConvertNv, ConvertNv); 3] = [
        ("NV12", &fixed_bi_planar, yuv_nv12_to_rgb, yuv_nv12_to_rgba),
        (
            "NV16",
            &fixed_bi_planar422,
            yuv_nv16_to_rgb,
            yuv_nv16_to_rgba,
        ),
        (
            "NV24",
            &fixed_bi_planar444,
            yuv_nv24_to_rgb,
            yuv_nv24_to_rgba,
        ),
    ];
    for (sampling, image, rgb, rgba) in bi_planar {
        for (format, channels, convert) in [("RGB", 3, rgb), ("RGBA", 4, rgba)] {
            let stride = image.width * channels;
            let mut dst = vec![0; stride as usize * image.height as usize];
            for (range, suffix) in [(YuvRange::Limited, ""), (YuvRange::Full, " Full")] {
                let name = format!("yuvutils YUV {sampling}{suffix} -> {format} Balanced");
                c.bench_function(name, |b| {
                    b.iter(|| {
                        convert(
                            black_box(image),
                            black_box(&mut dst),
                            stride,
                            range,
                            YuvStandardMatrix::Bt601,
                            YuvConversionMode::Balanced,
                        )
                        .unwrap();
                    });
                });
            }
        }
    }

    // libyuv calls three-byte RGB in memory RAW and three-byte BGR RGB24.
    c.bench_function("libyuv YUV NV12 -> RGB", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 3 * dimensions.1 as usize];
        b.iter(|| unsafe {
            rs_NV12ToRAW(
                fixed_bi_planar.y_plane.as_ptr(),
                fixed_bi_planar.y_stride as i32,
                fixed_bi_planar.uv_plane.as_ptr(),
                fixed_bi_planar.uv_stride as i32,
                rgb_bytes.as_mut_ptr(),
                dimensions.0 as i32 * 3,
                fixed_bi_planar.width as i32,
                fixed_bi_planar.height as i32,
            );
        })
    });

    c.bench_function("libyuv YUV 4:2:0 -> RGB", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 3 * dimensions.1 as usize];
        b.iter(|| unsafe {
            rs_I420ToRAW(
                fixed_planar.y_plane.as_ptr(),
                fixed_planar.y_stride as i32,
                fixed_planar.u_plane.as_ptr(),
                fixed_planar.u_stride as i32,
                fixed_planar.v_plane.as_ptr(),
                fixed_planar.v_stride as i32,
                rgb_bytes.as_mut_ptr(),
                dimensions.0 as i32 * 3i32,
                fixed_planar.width as i32,
                fixed_planar.height as i32,
            );
        })
    });

    c.bench_function("yuvutils YCgCo 4:2:0 -> RGBA Full", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            ycgco420_to_rgba(
                &fixed_planar,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Full,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YCgCo 4:2:0 -> RGBA Limited", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            ycgco420_to_rgba(
                &fixed_planar,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Limited,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YUV 4:2:0 Bilinear -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            yuv420_to_rgba_bilinear(
                &fixed_planar,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("libyuv YUV 4:2:0 -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| unsafe {
            rs_I420ToABGR(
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
        YuvPlanarImageMut::<u8>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv422);

    rgb_to_yuv422(
        &mut planar_image422,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    let fixed_planar422 = planar_image422.to_fixed();

    c.bench_function("yuvutils YUV 4:2:2 Bilinear -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            yuv422_to_rgba_bilinear(
                &fixed_planar422,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Limited,
                YuvStandardMatrix::Bt601,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YCgCo 4:2:2 Full -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            ycgco422_to_rgba(
                &fixed_planar422,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Full,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YCgCo 4:2:2 Limited -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            ycgco422_to_rgba(
                &fixed_planar422,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Limited,
            )
            .unwrap();
        })
    });

    c.bench_function("libyuv YUV 4:2:2 -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| unsafe {
            rs_I422ToABGR(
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
        YuvPlanarImageMut::<u8>::alloc(dimensions.0, dimensions.1, YuvChromaSubsampling::Yuv444);

    rgb_to_yuv444(
        &mut planar_image444,
        &src_bytes,
        stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    let fixed_planar444 = planar_image444.to_fixed();

    let mut ayuv = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
    for (((dst, &y), &u), &v) in ayuv
        .chunks_exact_mut(4)
        .zip(fixed_planar444.y_plane.iter())
        .zip(fixed_planar444.u_plane.iter())
        .zip(fixed_planar444.v_plane.iter())
    {
        dst[0] = v;
        dst[1] = u;
        dst[2] = y;
        dst[3] = 255;
    }

    let packed_ayuv = YuvPackedImage {
        yuy: &ayuv,
        yuy_stride: dimensions.0 as u32 * 4,
        width: dimensions.0,
        height: dimensions.1 as u32,
    };

    c.bench_function("yuvutils AUV -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            vyua_to_rgba(
                &packed_ayuv,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Full,
                YuvStandardMatrix::Bt709,
                false,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YCgCo 4:4:4 Full -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            ycgco444_to_rgba(
                &fixed_planar444,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Full,
            )
            .unwrap();
        })
    });

    c.bench_function("yuvutils YCgCo 4:4:4 Limited -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| {
            ycgco444_to_rgba(
                &fixed_planar444,
                &mut rgb_bytes,
                dimensions.0 * 4u32,
                YuvRange::Limited,
            )
            .unwrap();
        })
    });

    type Convert = fn(
        &YuvPlanarImage<u8>,
        &mut [u8],
        u32,
        YuvRange,
        YuvStandardMatrix,
    ) -> Result<(), yuv::YuvError>;
    let planar: [(_, _, Convert, Convert); 3] = [
        ("4:2:0", &fixed_planar, yuv420_to_rgb, yuv420_to_rgba),
        ("4:2:2", &fixed_planar422, yuv422_to_rgb, yuv422_to_rgba),
        ("4:4:4", &fixed_planar444, yuv444_to_rgb, yuv444_to_rgba),
    ];
    for (sampling, image, rgb, rgba) in planar {
        for (format, channels, convert) in [("RGB", 3, rgb), ("RGBA", 4, rgba)] {
            let stride = image.width * channels;
            let mut dst = vec![0; stride as usize * image.height as usize];
            for (range, suffix) in [(YuvRange::Limited, ""), (YuvRange::Full, " Full")] {
                let name = format!("yuvutils YUV {sampling}{suffix} -> {format}");
                c.bench_function(name, |b| {
                    b.iter(|| {
                        convert(
                            black_box(image),
                            black_box(&mut dst),
                            stride,
                            range,
                            YuvStandardMatrix::Bt601,
                        )
                        .unwrap();
                    });
                });
            }
        }
    }

    c.bench_function("libyuv YUV 4:4:4 -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| unsafe {
            rs_I444ToABGR(
                fixed_planar444.y_plane.as_ptr(),
                fixed_planar444.y_stride as i32,
                fixed_planar444.u_plane.as_ptr(),
                fixed_planar444.u_stride as i32,
                fixed_planar444.v_plane.as_ptr(),
                fixed_planar444.v_stride as i32,
                rgb_bytes.as_mut_ptr(),
                dimensions.0 as i32 * 4i32,
                fixed_planar444.width as i32,
                fixed_planar444.height as i32,
            );
        })
    });

    // Use an independent, non-constant alpha plane. Prepare it outside
    // the timed loops just like the luma plane.
    let alpha: Vec<_> = src_bytes.chunks_exact(3).map(|rgb| rgb[1]).collect();
    let gray_alpha = yuv::YuvGrayAlphaImage {
        y_plane: fixed_gray.y_plane,
        y_stride: fixed_gray.y_stride,
        a_plane: &alpha,
        a_stride: dimensions.0,
        width: dimensions.0,
        height: dimensions.1,
    };
    macro_rules! gray {
        ($label:literal, $image:ident, $decode:path, $channels:literal) => {
            c.bench_function(concat!("yuvutils ", $label), |b| {
                let stride = dimensions.0 * $channels;
                let mut buf = vec![0; stride as usize * dimensions.1 as usize];
                b.iter(|| {
                    $decode(
                        black_box(&$image),
                        black_box(&mut buf),
                        stride,
                        YuvRange::Limited,
                        YuvStandardMatrix::Bt601,
                    )
                    .unwrap();
                })
            });
        };
    }
    gray!("YUV400 -> RGB", fixed_gray, yuv::yuv400_to_rgb, 3);
    gray!("YUV400 -> RGBA", fixed_gray, yuv400_to_rgba, 4);
    gray!("YUV400A -> RGB", gray_alpha, yuv::yuv400_alpha_to_rgb, 3);
    gray!("YUV400A -> RGBA", gray_alpha, yuv::yuv400_alpha_to_rgba, 4);

    c.bench_function("libyuv YUV 4:0:0 -> RGBA", |b| {
        let mut rgb_bytes = vec![0u8; dimensions.0 as usize * 4 * dimensions.1 as usize];
        b.iter(|| unsafe {
            rs_I400ToARGB(
                fixed_planar.y_plane.as_ptr(),
                fixed_planar.y_stride as i32,
                rgb_bytes.as_mut_ptr(),
                dimensions.0 as i32 * 4i32,
                fixed_planar.width as i32,
                fixed_planar.height as i32,
            );
        })
    });

    c.finish();
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
