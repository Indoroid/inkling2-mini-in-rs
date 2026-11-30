use crate::{ALIGN, PATCH, PATCH_VALUES};
use anyhow::{Context, Result, bail, ensure};
use image::{ColorType, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage};
use stb_image::image::LoadResult;
use std::{
    io::{BufRead, Cursor, Read, Seek},
    path::Path,
};

const MAX_TOKENS: usize = 4096;
const MAX_PIXELS: usize = ALIGN * ALIGN * MAX_TOKENS;
const PRECISION: u32 = 22;

pub(crate) struct Patches {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

impl Patches {
    pub fn open(path: &Path, mean: [f32; 3], std: [f32; 3]) -> Result<Self> {
        let rgb = decode(ImageReader::open(path)?)
            .with_context(|| format!("decoding {}", path.display()))?;
        Self::from_rgb(rgb, mean, std)
    }

    /// Decodes an in-memory JPEG, PNG or WebP file.
    pub fn from_bytes(bytes: &[u8], mean: [f32; 3], std: [f32; 3]) -> Result<Self> {
        let rgb = decode(ImageReader::new(Cursor::new(bytes))).context("decoding image")?;
        Self::from_rgb(rgb, mean, std)
    }

    pub(crate) fn from_rgb(rgb: RgbImage, mean: [f32; 3], std: [f32; 3]) -> Result<Self> {
        ensure!(rgb.width() > 0 && rgb.height() > 0, "empty image");
        let [width, height] = [rgb.width() as usize, rgb.height() as usize];
        let target = resize_dimensions(width, height);
        let [width, height] = target.map(|n| n.next_multiple_of(ALIGN) / PATCH);
        let patch_count = width * height;
        ensure!(
            patch_count <= MAX_TOKENS * (ALIGN / PATCH).pow(2),
            "image aspect ratio exceeds Inkling2V's patch budget"
        );
        let rgb = if target == [rgb.width() as usize, rgb.height() as usize] {
            rgb
        } else {
            resize_bicubic(rgb, target)
        };
        let mean = mean.map(|v| v * 255.0);
        let std = std.map(|v| v * 255.0);
        let pixels = rgb.as_raw();
        let mut values = Vec::with_capacity(patch_count * PATCH_VALUES);
        for py in 0..height {
            for px in 0..width {
                for c in 0..3 {
                    for y in py * PATCH..(py + 1) * PATCH {
                        for x in px * PATCH..(px + 1) * PATCH {
                            let raw = if x < target[0] && y < target[1] {
                                f32::from(pixels[(y * target[0] + x) * 3 + c])
                            } else {
                                -1.0
                            };
                            // mtmd normalizes the negative padding too. Its F32
                            // patch filter consumes F16 im2col operands.
                            values.push(half::f16::from_f32((raw - mean[c]) / std[c]).to_f32());
                        }
                    }
                }
            }
        }
        Ok(Self {
            width,
            height,
            values,
        })
    }
}

/// Largest aggregate HTTP image prompt, in projected rows (four patches per row).
pub const HTTP_IMAGE_ROWS: usize = 512;

pub fn decode_http(bytes: &[u8], mime: &str, remaining_rows: usize) -> Result<(RgbImage, usize)> {
    const MAX_DIMENSION: u32 = 4096;
    const MAX_DECODED_PIXELS: u64 = 4 * 1024 * 1024;
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    ensure!(
        matches!(
            (mime, reader.format()),
            ("image/jpeg", Some(ImageFormat::Jpeg))
                | ("image/png", Some(ImageFormat::Png))
                | ("image/webp", Some(ImageFormat::WebP))
        ),
        "image type does not match JPEG, PNG or WebP data"
    );
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DIMENSION);
    limits.max_image_height = Some(MAX_DIMENSION);
    limits.max_alloc = Some(32 << 20);
    reader.limits(limits.clone());
    let decoder = reader.into_decoder()?;
    let (width, height) = decoder.dimensions();
    ensure!(
        width > 0
            && height > 0
            && width <= MAX_DIMENSION
            && height <= MAX_DIMENSION
            && u64::from(width) * u64::from(height) <= MAX_DECODED_PIXELS,
        "image dimensions exceed the server limit"
    );
    let rows = (width as usize).div_ceil(ALIGN) * (height as usize).div_ceil(ALIGN);
    ensure!(
        rows <= remaining_rows.min(HTTP_IMAGE_ROWS),
        "image patch budget exceeded"
    );
    limits.reserve(decoder.total_bytes())?;
    Ok((into_rgb8(image::DynamicImage::from_decoder(decoder)?), rows))
}

fn decode(reader: ImageReader<impl BufRead + Seek>) -> Result<RgbImage> {
    let reader = reader.with_guessed_format()?;
    if reader.format() == Some(ImageFormat::Jpeg) {
        decode_jpeg(reader.into_inner())
    } else {
        reader.decode().map(into_rgb8).map_err(Into::into)
    }
}

fn decode_jpeg(source: impl Read) -> Result<RgbImage> {
    // mtmd uses stb for JPEG. zune-jpeg's IDCT and RGB conversion can differ
    // by a few byte values, even with identical JPEG input and orientation.
    let mut limits = Limits::default();
    let max = limits.max_alloc.unwrap();
    let mut bytes = Vec::new();
    source.take(max + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= max,
        "JPEG exceeds the decoder input limit"
    );
    let (width, height) =
        ImageReader::with_format(Cursor::new(&bytes), ImageFormat::Jpeg).into_dimensions()?;
    limits.reserve_buffer(width, height, ColorType::Rgb8)?;

    match stb_image::image::load_from_memory_with_depth(&bytes, 3, true) {
        LoadResult::ImageU8(image)
            if (image.width, image.height) == (width as usize, height as usize) =>
        {
            RgbImage::from_raw(width, height, image.data).context("invalid JPEG RGB data")
        }
        LoadResult::Error(error) => bail!("{error}"),
        _ => bail!("unexpected JPEG decoder output"),
    }
}

fn into_rgb8(image: image::DynamicImage) -> RgbImage {
    // stb takes the upper byte of 16-bit PNG samples when decoding to RGB8.
    match image {
        image::DynamicImage::ImageLuma16(_)
        | image::DynamicImage::ImageLumaA16(_)
        | image::DynamicImage::ImageRgb16(_)
        | image::DynamicImage::ImageRgba16(_) => {
            let rgb = image.into_rgb16();
            let (width, height) = rgb.dimensions();
            let bytes = rgb.into_raw().into_iter().map(|v| (v >> 8) as u8).collect();
            RgbImage::from_raw(width, height, bytes).expect("same RGB dimensions")
        }
        image => image.into_rgb8(),
    }
}

fn resize_dimensions(width: usize, height: usize) -> [usize; 2] {
    if width.next_multiple_of(ALIGN) * height.next_multiple_of(ALIGN) <= MAX_PIXELS {
        return [width, height];
    }
    let align = ALIGN as f32;
    let rounded = [width, height].map(|n| ((n as f32 / align).round() as usize).max(1) * ALIGN);
    if rounded[0] * rounded[1] <= MAX_PIXELS {
        return rounded;
    }
    let shrink = (width as f32 * height as f32 / MAX_PIXELS as f32).sqrt();
    [width, height].map(|n| ((n as f32 / shrink / align).floor() as usize).max(1) * ALIGN)
}

// mtmd uses Pillow's fixed-point, antialiased bicubic filter. Quantize and
// clamp each pass to bytes before applying the next axis.
fn resize_bicubic(source: RgbImage, target: [usize; 2]) -> RgbImage {
    let [width, height] = [source.width() as usize, source.height() as usize];
    let pixels = source.into_raw();
    let horizontal = if width != target[0] {
        let coefficients = coefficients(width, target[0]);
        let mut out = vec![0; target[0] * height * 3];
        for (src, dst) in pixels
            .chunks_exact(width * 3)
            .zip(out.chunks_exact_mut(target[0] * 3))
        {
            for ((left, weights), pixel) in coefficients.iter().zip(dst.chunks_exact_mut(3)) {
                let mut sums = [1 << (PRECISION - 1); 3];
                for (sample, &weight) in src[left * 3..].chunks_exact(3).zip(weights) {
                    for c in 0..3 {
                        sums[c] += i32::from(sample[c]) * weight;
                    }
                }
                for (value, sum) in pixel.iter_mut().zip(sums) {
                    *value = clip(sum);
                }
            }
        }
        out
    } else {
        pixels
    };

    let row_bytes = target[0] * 3;
    let output = if height != target[1] {
        let coefficients = coefficients(height, target[1]);
        let mut out = vec![0; row_bytes * target[1]];
        let mut sums = vec![0; row_bytes];
        for ((top, weights), dst) in coefficients.iter().zip(out.chunks_exact_mut(row_bytes)) {
            sums.fill(1 << (PRECISION - 1));
            for (src, &weight) in horizontal[top * row_bytes..]
                .chunks_exact(row_bytes)
                .zip(weights)
            {
                for (sum, &value) in sums.iter_mut().zip(src) {
                    *sum += i32::from(value) * weight;
                }
            }
            for (value, &sum) in dst.iter_mut().zip(&sums) {
                *value = clip(sum);
            }
        }
        out
    } else {
        horizontal
    };
    RgbImage::from_raw(target[0] as u32, target[1] as u32, output).expect("resized RGB dimensions")
}

fn clip(value: i32) -> u8 {
    (value >> PRECISION).clamp(0, 255) as u8
}

fn coefficients(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let inverse = filter_scale.recip();
    (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let first = (center - support + 0.5) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let weights: Vec<_> = (first..end)
                .map(|j| bicubic((j as f64 - center + 0.5) * inverse))
                .collect();
            let sum = weights.iter().sum::<f64>();
            let fixed = weights
                .into_iter()
                .map(|w| {
                    let normalized = if sum == 0.0 { w } else { w / sum };
                    (normalized * f64::from(1 << PRECISION)).round() as i32
                })
                .collect();
            (first, fixed)
        })
        .collect()
}

fn bicubic(distance: f64) -> f64 {
    let x = distance.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_decode_checks_format_dimensions_and_patch_budget() {
        use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
        let png = |w, h| {
            let mut bytes = Vec::new();
            PngEncoder::new(&mut bytes)
                .write_image(
                    &vec![0; w as usize * h as usize * 3],
                    w,
                    h,
                    ExtendedColorType::Rgb8,
                )
                .unwrap();
            bytes
        };
        let small = png(41, 2);
        assert_eq!(decode_http(&small, "image/png", 2).unwrap().1, 2);
        assert!(decode_http(&small, "image/jpeg", 2).is_err());
        assert!(decode_http(&small, "image/png", 1).is_err());
        assert!(decode_http(&small[..24], "image/png", 2).is_err());
        assert!(decode_http(&png(4097, 1), "image/png", HTTP_IMAGE_ROWS).is_err());
        assert!(decode_http(&png(2049, 2049), "image/png", HTTP_IMAGE_ROWS).is_err());
    }

    #[test]
    #[ignore = "requires the generated test PNG and installed JPEG; projector optional"]
    fn compare_http_and_cli_m7_fixtures() {
        use crate::{Arithmetic, EMBEDDING_WIDTH, Encoder};
        let projector = std::env::var_os("INKLING_M7_PROJECTOR")
            .map(|p| unsafe { inkling_gguf::Gguf::open(p) }.unwrap());
        let encoder = projector.as_ref().map(|p| Encoder::bind(p, 4).unwrap());
        for (var, mime) in [
            ("INKLING_M7_PNG", "image/png"),
            ("INKLING_M7_JPEG", "image/jpeg"),
        ] {
            let path = std::env::var_os(var).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let cli = decode(ImageReader::new(Cursor::new(&bytes))).unwrap();
            let (http, rows) = decode_http(&bytes, mime, HTTP_IMAGE_ROWS).unwrap();
            assert_eq!(cli.dimensions(), http.dimensions());
            let diff: Vec<_> = cli
                .as_raw()
                .iter()
                .zip(http.as_raw())
                .map(|(&a, &b)| a.abs_diff(b))
                .collect();
            let changed_pixels = diff
                .chunks_exact(3)
                .filter(|p| p.iter().any(|&x| x != 0))
                .count();
            let changed_bytes = diff.iter().filter(|&&x| x != 0).count();
            println!(
                "{var}: {changed_pixels}/{} pixels, {changed_bytes}/{} RGB bytes differ, max delta {}",
                diff.len() / 3,
                diff.len(),
                diff.iter().max().unwrap()
            );
            if let Some(encoder) = &encoder {
                let cli = encoder
                    .encode_bytes(&bytes, Arithmetic::Bf16)
                    .unwrap()
                    .into_vec();
                let http = encoder
                    .encode_rgb(http, Arithmetic::Bf16, || false)
                    .unwrap()
                    .into_vec();
                assert_eq!(cli.len(), rows * EMBEDDING_WIDTH);
                assert_eq!(cli.len(), http.len());
                let mut cosines = Vec::new();
                for (a, b) in cli
                    .chunks_exact(EMBEDDING_WIDTH)
                    .zip(http.chunks_exact(EMBEDDING_WIDTH))
                {
                    let (mut ab, mut aa, mut bb) = (0., 0., 0.);
                    for (&a, &b) in a.iter().zip(b) {
                        let (a, b) = (f64::from(a), f64::from(b));
                        ab += a * b;
                        aa += a * a;
                        bb += b * b;
                    }
                    cosines.push(ab / (aa * bb).sqrt());
                }
                let max_delta = cli
                    .iter()
                    .zip(&http)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f32::max);
                let equal = cli
                    .chunks_exact(EMBEDDING_WIDTH)
                    .zip(http.chunks_exact(EMBEDDING_WIDTH))
                    .filter(|(a, b)| a == b)
                    .count();
                println!(
                    "{var}: {rows} rows, {equal} identical, cosine min {:.9}, mean {:.9}, max delta {max_delta:.9}",
                    cosines.iter().copied().fold(f64::INFINITY, f64::min),
                    cosines.iter().sum::<f64>() / rows as f64
                );
            }
        }
    }

    #[test]
    fn resize_matches_mtmd_cap_and_alignment() {
        assert_eq!(resize_dimensions(121, 79), [121, 79]);
        assert_eq!(resize_dimensions(2561, 2560), [2560, 2560]);
        assert_eq!(resize_dimensions(5120, 2560), [3600, 1800]);
    }

    #[test]
    fn bicubic_matches_pillow_on_both_axes() {
        let image = RgbImage::from_raw(
            3,
            2,
            vec![
                255, 35, 30, 7, 33, 221, 55, 255, 7, 100, 10, 44, 80, 1, 10, 10, 44, 50,
            ],
        )
        .unwrap();
        assert_eq!(
            resize_bicubic(image, [2, 3]).into_raw(),
            [
                171, 26, 110, 28, 187, 94, 131, 15, 68, 31, 103, 63, 91, 4, 25, 34, 19, 31
            ]
        );
    }

    #[test]
    fn negative_padding_and_patch_channel_order() {
        let img = RgbImage::from_pixel(1, 1, image::Rgb([255, 0, 128]));
        let patches = Patches::from_rgb(img, [0.5; 3], [0.5; 3]).unwrap();
        let area = PATCH * PATCH;
        let padding = half::f16::from_f32((-1.0 - 127.5) / 127.5).to_f32();
        assert_eq!((patches.width, patches.height), (2, 2));
        assert_eq!(patches.values[0], 1.0);
        assert_eq!(patches.values[area], -1.0);
        assert_eq!(
            patches.values[2 * area],
            half::f16::from_f32(0.5 / 127.5).to_f32()
        );
        assert_eq!(patches.values[1], padding);
        assert!(patches.values[PATCH_VALUES..].iter().all(|&x| x == padding));
    }
}
