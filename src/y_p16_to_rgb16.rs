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
use crate::y_to_rgb::{gray_to_rgb, GrayRow};
use crate::yuv_support::*;
use crate::{YuvError, YuvGrayImage};

pub(super) fn handler16<const CN: u8, const DEPTH: usize, const ALPHA: bool>(
    range: YuvRange,
) -> Option<GrayRow<u16>> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use crate::neon::neon_y_p16_to_rgba16_row as convert;
        Some(if range == YuvRange::Limited {
            convert::<CN, DEPTH, ALPHA, true>
        } else {
            convert::<CN, DEPTH, ALPHA, false>
        })
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            use crate::avx2::avx2_y_to_rgba16_row as convert;
            return Some(if range == YuvRange::Limited {
                convert::<CN, DEPTH, ALPHA, true>
            } else {
                convert::<CN, DEPTH, ALPHA, false>
            });
        }
        let _ = range;
        None
    }
}

macro_rules! d_cnv {
    ($method: ident, $px_fmt: expr, $yuv_name: expr, $rgb_name: expr, $bit_depth: expr) => {
        #[doc = concat!("Convert ", $yuv_name," format to ", $rgb_name, " ", stringify!($bit_depth),"-bit format.

This function takes ", $yuv_name," format data with ", stringify!($bit_depth),"-bit precision,
and converts it to ", $rgb_name, " ", stringify!($bit_depth),"-bit per channel precision.

# Arguments

* `gray_image` - Source ", $yuv_name, " gray image.
* `dst` - A mutable slice to store the converted ", $rgb_name, stringify!($bit_depth)," data.
* `dst_stride` - Elements per row.
* `range` - The YUV range (limited or full).
* `matrix` - The YUV standard matrix (BT.601 or BT.709 or BT.2020 or other).

# Errors

Returns an error for invalid dimensions, strides or buffer lengths.")]
        pub fn $method(
            gray_image: &YuvGrayImage<u16>,
            dst: &mut [u16],
            dst_stride: u32,
            range: YuvRange,
            matrix: YuvStandardMatrix,
        ) -> Result<(), YuvError> {
            const CN: u8 = $px_fmt as u8;
            gray_to_rgb::<_, CN, $bit_depth, false>(
                gray_image,
                None,
                dst,
                dst_stride,
                range,
                matrix,
                handler16::<CN, $bit_depth, false>(range),
            )
        }
    };
}

d_cnv!(y010_to_rgba10, YuvSourceChannels::Rgba, "Y010", "RGBA", 10);
d_cnv!(y010_to_rgb10, YuvSourceChannels::Rgb, "Y010", "RGB", 10);
d_cnv!(y012_to_rgb12, YuvSourceChannels::Rgb, "Y012", "RGB", 12);
d_cnv!(y012_to_rgba12, YuvSourceChannels::Rgba, "Y012", "RGBA", 12);
d_cnv!(y014_to_rgb14, YuvSourceChannels::Rgb, "Y014", "RGB", 14);
d_cnv!(y014_to_rgba14, YuvSourceChannels::Rgba, "Y014", "RGBA", 14);
d_cnv!(y016_to_rgb16, YuvSourceChannels::Rgb, "Y016", "RGB", 16);
d_cnv!(y016_to_rgba16, YuvSourceChannels::Rgba, "Y016", "RGBA", 16);
