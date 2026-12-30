# Rust utilities for YUV format handling and conversion.

[![crates.io](https://img.shields.io/crates/v/yuv.svg)](https://crates.io/crates/yuv)
[![Build](https://github.com/awxkee/yuvutils-rs/actions/workflows/build_push.yml/badge.svg)](https://github.com/awxkee/yuvutils-rs/actions)

Fast and simple YUV approximation conversion in pure Rust. At most the same as libyuv does.
Performance will be equal to libyuv or slightly higher on platforms where SIMD is implemented. Otherwise, equal or slower.

Mostly implemented AVX-512, AVX2, SSE, NEON, WASM.

x86 targets with SSE and AVX uses runtime dispatch to detect available cpu features.

Supports:
- [x] YCbCr ( aka YUV )
- [x] YCgCo
- [x] YCgCo-Re/YCgCo-Ro
- [x] YUY2
- [x] Identity ( GBR )
- [x] Sharp YUV

All the methods support RGB, BGR, BGRA and RGBA

#### Scaling

If need scaling support then [pic-scale](https://github.com/awxkee/pic-scale) is available.

# SIMD

Runtime dispatch is used for use if available `sse4.1`, `avx2`, `avx512bw`, `avx512vbmi`, `avx512vnni`, `avxvnni`, `rdm` for NEON. 

For the `sse4.1`, `avx2`, `rdm` there is no action needed, however for AVX-512 activated feature `nightly_avx512` along `nightly` rust channel is required.

Always consider to compile with `nightly_avx512` when compiling for x86, it adds noticeable gain on supported cpus. 

Wasm `simd128` as target feature should be enabled for implemented SIMD wasm paths support,

# Rayon 

Some paths have multi-threading support. However, YUV conversion usually makes more sense in single-threaded mode, thus use this feature with care.

### Adding to project

```bash
cargo add yuv
```

### RGB to YCbCr

```rust
let mut planar_image =
    YuvPlanarImageMut::<u8>::alloc(width as u32, height as u32, YuvChromaSubsampling::Yuv420);
rgb_to_yuv422(
    &mut planar_image,
    &src_bytes,
    rgba_stride as u32,
    YuvRange::Limited,
    YuvStandardMatrix::Bt601,
)
.unwrap();
```

### YCbCr to RGB

```rust
yuv420_to_rgb(
    &yuv_planar_image,
    &mut rgba,
    rgba_stride as u32,
    YuvRange::Limited,
    YuvStandardMatrix::Bt601,
)
.unwrap();
```

## HDR Formats

The following planar formats are used for HDR content, with either **10-bit** or **12-bit** color depth:

### Supported:

- **I010, I012, P010, P012, P016**  
  *Half width, half height*
- **I210, I212, P210, P212, P216**  
  *Half width, full height*
- **I410, I412, P410, P412**  
  *Full width, full height*

### Format Breakdown:

- **I**: Represents the color space (as defined above), and these formats use **3 planes**: Y (luminance), U (chrominance), and V (chrominance).
- **ICgC**: Represents the color space (as defined above), and these formats use **3 planes**: Y (luminance), Cg (chrominance), and Co (chrominance).
- **P**: A **biplanar format** (similar to **NV12**), but with **16-bit precision**, where the valid bits are stored in the high bits. This format has:
    - A **Y plane**
    - A **UV plane** (with U and V interleaved)
- **GB**: Represents the GBR planar format, which uses 3 separate planes for each of the red, green, and blue color components. This format has:
    - G plane (green channel)
    - B plane (blue channel)
    - R plane (red channel)

### Subsampling:

- **0**: Represents **4:2:0** chroma subsampling.
- **2**: Represents **4:2:2** chroma subsampling.
- **4**: Represents **4:4:4** chroma subsampling.

### Bit Depth:

- **10,12,14,16**: Indicates the **bits per channel**.

## Benchmarks

Tests performed on the image 1997x1331

YUV 8 bit-depth conversion

`aarch64` tested on Mac Pro M3.

AVX2 tests performed on `m4.large` with Ubuntu 24.04 droplet.
AVX2 Win test performed on Windows 11 Intel Core i9-14900HX.

```bash
cargo bench --bench yuv8 --manifest-path ./app/Cargo.toml --features fast_mode,professional_mode,rdm
```

AVX-512 tests performed on `AWS c5.large` with Ubuntu 24.04 instance with command

```bash
cargo +nightly bench --bench yuv8 --manifest-path ./app/Cargo.toml --features nightly_avx512,fast_mode,professional_mode
```

### Encoding 8-bit

| Conversion             | time(NEON) | Time(AVX2 Win) | Time(AVX2) | Time(AVX-512) |
|------------------------|:----------:|:--------------:|:----------:|:-------------:|
| utils RGB->YUV 4:2:0   |  255.25µs  |    354.25µs    |  525.34µs  |   722.87µs    |
| libyuv RGB->YUV 4:2:0  |  306.80µs  |     3.62ms     |  674.50µs  |   972.52µs    |
| utils RGBA->YUV 4:2:0  |  257.02µs  |    367.47µs    |  552.13µs  |   785.93µs    |
| libyuv RGBA->YUV 4:2:0 |  429.36µs  |     2.70ms     |  508.78µs  |   707.33µs    |
| utils RGBA->YUV 4:2:2  |  327.11µs  |    464.82µs    |  760.49µs  |   964.87µs    |
| libyuv RGBA->YUV 4:2:2 |  616.29µs  |    4.3003ms    |  763.29µs  |   947.97µs    |
| utils RGBA->YUV 4:4:4  |  378.49µs  |    534.87µs    |  917.78µs  |   974.29µs    |

### Decoding 8-bit

The Linux AVX2 libyuv benchmarks use `NV12ToRAW` and `I420ToRAW` for RGB output. The earlier harness used `NV21ToABGR` (four bytes per pixel) and `I420ToRGB24` (BGR) for those rows.

| Conversion             | time(NEON) | Time(AVX2 Win) | Time(AVX2) | Time(AVX-512) |
|------------------------|:----------:|:--------------:|:----------:|:-------------:|
| utils YUV NV12->RGBA   |  377.59µs  |    359.11µs    |  424.82µs  |   736.21µs    |
| utils YUV NV12->RGB    |  273.38µs  |    339.53µs    |  381.36µs  |   654.37µs    |
| libyuv YUV NV12->RGB   |  621.11µs  |     5.46ms     |  954.86µs  |   800.85µs    |
| utils YUV NV16->RGB    |     —      |       —        |  406.03µs  |       —       |
| utils YUV NV16->RGBA   |     —      |       —        |  444.38µs  |       —       |
| utils YUV NV24->RGB    |     —      |       —        |  453.25µs  |       —       |
| utils YUV NV24->RGBA   |     —      |       —        |  474.04µs  |       —       |
| utils YUV 4:2:0->RGB   |  346.13µs  |    375.34µs    |  379.38µs  |   614.19µs    |
| libyuv YUV 4:2:0->RGB  |  675.72µs  |    5.8231ms    |   1.01ms   |    1.16ms     |
| utils YUV 4:2:0->RGBA  |  396.58µs  |    380.13µs    |  412.08µs  |   733.88µs    |
| libyuv YUV 4:2:0->RGBA |  710.88µs  |    557.44µs    |  718.42µs  |   870.64µs    |
| utils YUV 4:2:2->RGB   |     —      |       —        |  389.61µs  |       —       |
| utils YUV 4:2:2->RGBA  |  438.19µs  |    410.71µs    |  459.58µs  |   824.69µs    |
| libyuv YUV 4:2:2->RGBA |  734.25µs  |    579.24µs    |  724.12µs  |   851.24µs    |
| utils YUV 4:4:4->RGB   |     —      |       —        |  393.77µs  |       —       |
| utils YUV 4:4:4->RGBA  |  429.60µs  |    366.85µs    |  424.46µs  |   819.17µs    |
| libyuv YUV 4:4:4->RGBA |  596.55µs  |    525.90µs    |  670.73µs  |   803.62µs    |
| utils YUV 4:0:0->RGB   |  141.10µs  |       —        |  172.48µs  |       —       |
| utils YUV 4:0:0->RGBA  |  186.21µs  |    254.83µs    |  238.21µs  |   600.43µs    |
| utils YA->RGB          |  140.70µs  |       —        |  174.03µs  |       —       |
| utils YA->RGBA         |  181.89µs  |       —        |  270.33µs  |       —       |
| libyuv YUV 4:0:0->RGBA |  522.71µs  |    1.8204ms    |  311.83µs  |   525.56µs    |

The 4:0:0 and YA timings use limited-range luma on an Apple M3 Pro (NEON) and AMD EPYC 7R13 (Linux AVX2). YA supplies a separate alpha plane. `yuv400_alpha_to_rgb` discards alpha without compositing, and `yuv400_alpha_to_rgba` copies it unchanged.

### Encoding 10-bit

libyuv does not implement these 10-bit encoders.

|                            | time(NEON) | Time(AVX2 Win) | Time(AVX2) | Time(AVX-512) |
|----------------------------|:----------:|:--------------:|:----------:|:-------------:|
| utils RGB10->YUV10 4:2:0   |  502.65µs  |    745.02µs    |  946.74µs  |    1.21ms     |
| libyuv RGB10->YUV10 4:2:0  |     x      |       x        |     x      |       x       |
| utils RGBA10->YUV10 4:2:0  |  605.45µs  |    807.89µs    |   1.15ms   |    1.57ms     |
| libyuv RGBA10->YUV10 4:2:0 |     x      |       x        |     x      |       x       |
| utils RGBA10->YUV10 4:2:2  |  769.08µs  |     1.04ms     |   1.41ms   |    1.83ms     |
| libyuv RGBA10->YUV10 4:2:2 |     x      |       x        |     x      |       x       |
| utils RGBA10->YUV10 4:4:4  |  600.56µs  |     1.12ms     |   1.45ms   |    2.03ms     |

### Decoding 10-bit

The yuvutils benchmarks use limited-range BT.601. RGB8 and RGBA8 store one byte per channel. RGB10 and RGBA10 store each 10-bit channel in a 16-bit word.

The RGB8 and RGBA8 timings below use a 1997 × 1331 frame on the Apple M3 Pro (NEON) and AMD EPYC 7R13 (Linux AVX2).

#### Planar

| Conversion                | Time(NEON) | Time(AVX2 Win) | Time(AVX2) | Time(AVX-512) |
|---------------------------|:----------:|:--------------:|:----------:|:-------------:|
| utils YUV10 4:2:0->RGB10  |  457.94µs  |    662.38µs    |  811.75µs  |    1.23ms     |
| utils YUV10 4:2:0->RGBA10 |  591.92µs  |    670.15µs    |  843.44µs  |    1.59ms     |
| utils YUV10 4:2:0->RGB8   |  629.71µs  |       —        |  605.25µs  |       —       |
| utils YUV10 4:2:0->RGBA8  |  671.30µs  |    492.63µs    |  530.23µs  |   900.10µs    |
| libyuv YUV10 4:2:0->RGBA8 |   1.36ms   |    6.8641ms    |  778.87µs  |   966.94µs    |
| utils YUV10 4:2:2->RGB10  |  560.44µs  |       —        |  873.06µs  |       —       |
| utils YUV10 4:2:2->RGBA10 |  678.57µs  |    787.41µs    |  962.60µs  |    1.61ms     |
| utils YUV10 4:2:2->RGB8   |  628.43µs  |       —        |  661.78µs  |       —       |
| utils YUV10 4:2:2->RGBA8  |  695.29µs  |    438.14µs    |  607.88µs  |   972.19µs    |
| libyuv YUV10 4:2:2->RGBA8 |   1.36ms   |    6.8374ms    |  777.54µs  |   991.23µs    |
| utils YUV10 4:4:4->RGB10  |  512.02µs  |       —        |  812.52µs  |       —       |
| utils YUV10 4:4:4->RGBA10 |  623.53µs  |    848.02µs    |   1.07ms   |   1.8639ms    |
| utils YUV10 4:4:4->RGB8   |  659.99µs  |       —        |  540.74µs  |       —       |
| utils YUV10 4:4:4->RGBA8  |  698.61µs  |       —        |  514.73µs  |       —       |

### Geometry and mirroring

|                          | time(NEON) | Time(AVX2 Win) | Time(AVX2) |
|--------------------------|:----------:|:--------------:|:----------:|
| utils Rotate 90 RGBA8    |  560.74µs  |    655.43µs    |   1.07ms   |
| libyuv Rotate 90 RGBA8   |   1.84ms   |     1.01ms     |   3.11ms   |
| utils Rotate 90 Plane8   |  215.43µs  |    387.44µs    |   1.16ms   |
| libyuv Rotate 90 Plane8  |  291.15µs  |    416.52µs    |  312.92µs  |
| utils Rotate 180 RGBA8   |  326.44µs  |    506.35µs    |  367.78µs  |
| libyuv Rotate 180 RGBA8  |  378.70µs  |    512.83µs    |  655.57µs  |
| utils Rotate 180 Plane8  |  61.02µs   |    127.26µs    |  105.25µs  |
| libyuv Rotate 180 Plane8 |  94.11µs   |    418.83µs    |  110.80µs  |
| utils Rotate 270 RGBA8   |  564.78µs  |    652.83µs    |   1.05ms   |
| libyuv Rotate 270 RGBA8  |   1.99ms   |     1.03ms     |   3.04ms   |

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](LICENSE-APACHE.md))

at your option.
