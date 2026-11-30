//! Inkling2V image encoder for Unsloth's BF16 GGUF projector.

mod image;
mod matrix;

pub use ::image::RgbImage;
use anyhow::{Result, bail, ensure};
use half::f16;
use image::Patches;
pub use image::{HTTP_IMAGE_ROWS, decode_http};
use inkling_gguf::{Array, Gguf, Value};
use matrix::{Linear, f32_dot, tensor};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use std::{f32::consts::FRAC_1_SQRT_2, path::Path};

const PATCH: usize = 20;
const MERGE: usize = 2;
const ALIGN: usize = PATCH * MERGE;
const PATCH_VALUES: usize = PATCH * PATCH * 3;
const WIDTH: usize = 1024;
const GRID: usize = 32;
const LAYERS: usize = 23;
const HEADS: usize = 16;
const HEAD: usize = WIDTH / HEADS;
const FFN: usize = 4096;
const MERGED: usize = WIDTH * MERGE * MERGE;
pub const EMBEDDING_WIDTH: usize = 2304;

pub struct Encoder<'a> {
    patch: Linear<'a>,
    position: &'a [f32],
    class: &'a [f32],
    class_position: &'a [f32],
    pre_norm: Norm<'a>,
    post_norm: Option<Norm<'a>>,
    layers: Vec<Layer<'a>>,
    projector_up: Linear<'a>,
    projector_down: Linear<'a>,
    mean: [f32; 3],
    std: [f32; 3],
    eps: f32,
    workers: ThreadPool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    /// GGML operand rounding and AVX-512 BF16 dot products when available.
    Bf16,
    /// Scalar F32 dot products with widened BF16 weights.
    F32,
}

pub struct Embeddings {
    values: Vec<f32>,
}

impl Embeddings {
    pub fn len(&self) -> usize {
        self.values.len() / EMBEDDING_WIDTH
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]> + '_ {
        self.values.chunks_exact(EMBEDDING_WIDTH)
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }

    pub fn into_vec(self) -> Vec<f32> {
        self.values
    }
}

impl<'a> Encoder<'a> {
    pub fn bind(gguf: &'a Gguf, threads: usize) -> Result<Self> {
        ensure!(threads > 0, "thread count must be positive");
        for (key, expected) in [
            ("general.architecture", "clip"),
            ("clip.vision.projector_type", "inkling2v"),
        ] {
            ensure!(
                gguf.get(key).and_then(Value::as_str) == Some(expected),
                "expected {key} = {expected}"
            );
        }
        for (key, expected) in [
            ("image_size", GRID * PATCH),
            ("patch_size", PATCH),
            ("embedding_length", WIDTH),
            ("block_count", LAYERS),
            ("attention.head_count", HEADS),
            ("feed_forward_length", FFN),
            ("spatial_merge_size", MERGE),
            ("projection_dim", EMBEDDING_WIDTH),
        ] {
            ensure!(
                gguf.get(&format!("clip.vision.{key}"))
                    .and_then(Value::as_usize)
                    == Some(expected),
                "expected clip.vision.{key} = {expected}"
            );
        }
        let Some(Value::F32(eps)) = gguf.get("clip.vision.attention.layer_norm_epsilon") else {
            bail!("missing clip.vision.attention.layer_norm_epsilon");
        };
        ensure!(
            eps.is_finite() && *eps > 0.0,
            "invalid vision layer norm epsilon"
        );
        let mean = rgb_metadata(gguf, "clip.vision.image_mean")?;
        let std = rgb_metadata(gguf, "clip.vision.image_std")?;
        ensure!(
            std.iter().all(|&x| x > 0.0),
            "invalid vision image standard deviation"
        );

        Ok(Self {
            patch: Linear::bind(
                gguf,
                "v.patch_embd.weight",
                &[PATCH, PATCH, 3, WIDTH],
                optional_f32(gguf, "v.patch_embd.bias", &[WIDTH])?,
            )?,
            position: tensor(gguf, "v.position_embd.weight", &[WIDTH, GRID * GRID])?.f32()?,
            class: tensor(gguf, "v.class_embd", &[WIDTH])?.f32()?,
            class_position: tensor(gguf, "v.class_position_embd.weight", &[WIDTH])?.f32()?,
            pre_norm: Norm::bind(gguf, "v.pre_ln")?,
            post_norm: gguf
                .tensor("v.post_ln.weight")
                .map(|_| Norm::bind(gguf, "v.post_ln"))
                .transpose()?,
            layers: (0..LAYERS)
                .map(|i| Layer::bind(gguf, i))
                .collect::<Result<_>>()?,
            projector_up: linear(gguf, "mm.1", MERGED, FFN)?,
            projector_down: linear(gguf, "mm.2", FFN, EMBEDDING_WIDTH)?,
            mean,
            std,
            eps: *eps,
            workers: ThreadPoolBuilder::new().num_threads(threads).build()?,
        })
    }

    pub fn encode(&self, image: impl AsRef<Path>, math: Arithmetic) -> Result<Embeddings> {
        self.encode_patches(
            Patches::open(image.as_ref(), self.mean, self.std)?,
            math,
            || false,
        )
    }

    /// Encodes an in-memory image file, such as a decoded data URI.
    pub fn encode_bytes(&self, image: &[u8], math: Arithmetic) -> Result<Embeddings> {
        self.encode_patches(
            Patches::from_bytes(image, self.mean, self.std)?,
            math,
            || false,
        )
    }

    pub fn encode_rgb(
        &self,
        rgb: RgbImage,
        math: Arithmetic,
        cancelled: impl Fn() -> bool + Sync,
    ) -> Result<Embeddings> {
        self.encode_patches(
            Patches::from_rgb(rgb, self.mean, self.std)?,
            math,
            cancelled,
        )
    }

    fn encode_patches(
        &self,
        patches: Patches,
        math: Arithmetic,
        cancelled: impl Fn() -> bool + Sync,
    ) -> Result<Embeddings> {
        let Patches {
            width,
            height,
            values,
        } = patches;
        let fast = math == Arithmetic::Bf16 && is_x86_feature_detected!("avx512bf16");
        self.workers.install(|| {
            ensure!(!cancelled(), "image encoding cancelled");
            let patches = self.patch.apply(&values, fast);
            drop(values);
            let mut x = Vec::with_capacity(patches.len() + WIDTH);
            x.extend(
                self.class
                    .iter()
                    .zip(self.class_position)
                    .map(|(x, y)| x + y),
            );
            x.extend(patches);
            x[WIDTH..]
                .par_chunks_exact_mut(WIDTH)
                .enumerate()
                .for_each(|(i, row)| {
                    add_position(row, self.position, i % width, i / width, width, height);
                });

            self.pre_norm.apply(&mut x, self.eps);
            let rope = Rope::new(width, height);
            for layer in &self.layers {
                ensure!(!cancelled(), "image encoding cancelled");
                layer.apply(&mut x, &rope, self.eps, fast);
            }
            if let Some(norm) = &self.post_norm {
                norm.apply(&mut x, self.eps);
            }
            let merged = merge_patches(&x[WIDTH..], width, height);
            drop(x);
            let mut hidden = self.projector_up.apply(&merged, fast);
            gelu(&mut hidden);
            Ok(Embeddings {
                values: self.projector_down.apply(&hidden, fast),
            })
        })
    }
}

fn rgb_metadata(gguf: &Gguf, key: &str) -> Result<[f32; 3]> {
    if let Some(Value::Array(Array::F32(values))) = gguf.get(key)
        && let Ok(rgb) = <[f32; 3]>::try_from(values.as_slice())
        && rgb.iter().all(|x| x.is_finite())
    {
        return Ok(rgb);
    }
    bail!("invalid {key}: expected three F32 values")
}

fn optional_f32<'a>(gguf: &'a Gguf, name: &str, shape: &[usize]) -> Result<Option<&'a [f32]>> {
    gguf.tensor(name)
        .map(|_| tensor(gguf, name, shape)?.f32())
        .transpose()
}

fn linear<'a>(gguf: &'a Gguf, name: &str, inputs: usize, outputs: usize) -> Result<Linear<'a>> {
    Linear::bind(
        gguf,
        &format!("{name}.weight"),
        &[inputs, outputs],
        optional_f32(gguf, &format!("{name}.bias"), &[outputs])?,
    )
}

struct Layer<'a> {
    attn_norm: Norm<'a>,
    ffn_norm: Norm<'a>,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    out: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
    attn_scale: &'a [f32],
    ffn_scale: &'a [f32],
}

impl<'a> Layer<'a> {
    fn bind(gguf: &'a Gguf, i: usize) -> Result<Self> {
        let prefix = format!("v.blk.{i}");
        let lin = |key, inputs, outputs| linear(gguf, &format!("{prefix}.{key}"), inputs, outputs);
        Ok(Self {
            attn_norm: Norm::bind(gguf, &format!("{prefix}.ln1"))?,
            ffn_norm: Norm::bind(gguf, &format!("{prefix}.ln2"))?,
            q: lin("attn_q", WIDTH, WIDTH)?,
            k: lin("attn_k", WIDTH, WIDTH)?,
            v: lin("attn_v", WIDTH, WIDTH)?,
            out: lin("attn_out", WIDTH, WIDTH)?,
            up: lin("ffn_up", WIDTH, FFN)?,
            down: lin("ffn_down", FFN, WIDTH)?,
            attn_scale: tensor(gguf, &format!("{prefix}.ls1.weight"), &[WIDTH])?.f32()?,
            ffn_scale: tensor(gguf, &format!("{prefix}.ls2.weight"), &[WIDTH])?.f32()?,
        })
    }

    fn apply(&self, residual: &mut [f32], rope: &Rope, eps: f32, fast: bool) {
        let mut x = residual.to_vec();
        self.attn_norm.apply(&mut x, eps);
        let mut q = self.q.apply(&x, fast);
        let mut k = self.k.apply(&x, fast);
        let mut v = self.v.apply(&x, fast);
        rope.apply(&mut q);
        rope.apply(&mut k);
        if fast {
            // The CPU flash-attention path stores K and V in F16 and
            // widens them for the F32 dot products.
            for row in [&mut k, &mut v] {
                row.par_iter_mut()
                    .for_each(|x| *x = f16::from_f32(*x).to_f32());
            }
        }
        let context = attention(&q, &k, &v, fast);
        let out = self.out.apply(&context, fast);
        add_scaled(residual, &out, self.attn_scale);

        x.copy_from_slice(residual);
        self.ffn_norm.apply(&mut x, eps);
        let mut hidden = self.up.apply(&x, fast);
        gelu(&mut hidden);
        let out = self.down.apply(&hidden, fast);
        add_scaled(residual, &out, self.ffn_scale);
    }
}

struct Norm<'a> {
    gain: &'a [f32],
    bias: Option<&'a [f32]>,
}

impl<'a> Norm<'a> {
    fn bind(gguf: &'a Gguf, name: &str) -> Result<Self> {
        Ok(Self {
            gain: tensor(gguf, &format!("{name}.weight"), &[WIDTH])?.f32()?,
            bias: optional_f32(gguf, &format!("{name}.bias"), &[WIDTH])?,
        })
    }

    fn apply(&self, x: &mut [f32], eps: f32) {
        x.par_chunks_exact_mut(WIDTH).for_each(|row| {
            let mean = (row.iter().map(|&v| f64::from(v)).sum::<f64>() as f32) / WIDTH as f32;
            let mut variance = 0.0_f64;
            for v in row.iter_mut() {
                *v -= mean;
                variance += f64::from(*v * *v);
            }
            let factor = ((variance / WIDTH as f64) as f32 + eps).sqrt().recip();
            for (i, v) in row.iter_mut().enumerate() {
                *v = (*v * factor) * self.gain[i];
            }
            if let Some(bias) = self.bias {
                for (v, b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            }
        });
    }
}

fn gelu(x: &mut [f32]) {
    x.par_iter_mut().for_each(|x| {
        *x = 0.5 * *x * (1.0 + libm::erff(*x * FRAC_1_SQRT_2));
    });
}

fn add_scaled(residual: &mut [f32], input: &[f32], scale: &[f32]) {
    residual
        .par_chunks_exact_mut(WIDTH)
        .zip(input.par_chunks_exact(WIDTH))
        .for_each(|(out, x)| {
            for ((out, x), scale) in out.iter_mut().zip(x).zip(scale) {
                *out += x * scale;
            }
        });
}

fn add_position(row: &mut [f32], grid: &[f32], x: usize, y: usize, width: usize, height: usize) {
    let axis = |i: usize, n: usize| {
        let coord = (i as f32 + 0.5) / (n as f32 / GRID as f32) - 0.5;
        let base = coord.floor();
        let left = (base as isize).clamp(0, GRID as isize - 1) as usize;
        let right = (base as isize + 1).clamp(0, GRID as isize - 1) as usize;
        (left, right, (coord - left as f32).clamp(0.0, 1.0))
    };
    let (x0, x1, dx) = axis(x, width);
    let (y0, y1, dy) = axis(y, height);
    for (i, value) in row.iter_mut().enumerate() {
        let a = grid[(y0 * GRID + x0) * WIDTH + i];
        let b = grid[(y0 * GRID + x1) * WIDTH + i];
        let c = grid[(y1 * GRID + x0) * WIDTH + i];
        let d = grid[(y1 * GRID + x1) * WIDTH + i];
        *value +=
            a * (1.0 - dx) * (1.0 - dy) + b * dx * (1.0 - dy) + c * (1.0 - dx) * dy + d * dx * dy;
    }
}

struct Rope {
    width: usize,
    horizontal: Vec<[(f32, f32); HEAD / 4]>,
    vertical: Vec<[(f32, f32); HEAD / 4]>,
}

impl Rope {
    fn new(width: usize, height: usize) -> Self {
        let frequencies = |extent| {
            let decay = 10000.0_f32.powf(-4.0 / HEAD as f32);
            (1..=extent)
                .map(|pos| {
                    let mut angle = pos as f32;
                    std::array::from_fn(|_| {
                        let sin_cos = angle.sin_cos();
                        angle *= decay;
                        sin_cos
                    })
                })
                .collect()
        };
        Self {
            width,
            horizontal: frequencies(width),
            vertical: frequencies(height),
        }
    }

    fn apply(&self, x: &mut [f32]) {
        // CLS has zero on both axes. Image patches have one-based coordinates.
        x[WIDTH..]
            .par_chunks_exact_mut(WIDTH)
            .enumerate()
            .for_each(|(i, row)| {
                let x = &self.horizontal[i % self.width];
                let y = &self.vertical[i / self.width];
                for head in row.chunks_exact_mut(HEAD) {
                    for (pair, &(s, c)) in head.chunks_exact_mut(2).zip(x.iter().chain(y)) {
                        let [a, b] = [pair[0], pair[1]];
                        pair[0] = a * c - b * s;
                        pair[1] = a * s + b * c;
                    }
                }
            });
    }
}

fn attention(q: &[f32], k: &[f32], v: &[f32], fast: bool) -> Vec<f32> {
    let count = q.len() / WIDTH;
    let mut result = vec![0.0; q.len()];
    let scale = (HEAD as f32).sqrt().recip();
    // Parallel over query heads. Each worker keeps one O(tokens) scores row.
    result.par_chunks_exact_mut(HEAD).enumerate().for_each_init(
        || vec![0.0; count],
        |scores, (i, out)| {
            let head = i % HEADS * HEAD;
            let query = &q[i * HEAD..][..HEAD];
            let mut max = f32::NEG_INFINITY;
            for (score, key) in scores.iter_mut().zip(k.chunks_exact(WIDTH)) {
                let key = &key[head..][..HEAD];
                let dot = if fast {
                    // SAFETY: fast mode requires AVX-512 and the two heads match.
                    unsafe { f32_dot(query, key) }
                } else {
                    query.iter().zip(key).map(|(a, b)| a * b).sum()
                };
                *score = dot * scale;
                max = max.max(*score);
            }

            let mut total = 0.0_f32;
            for (score, value) in scores.iter().zip(v.chunks_exact(WIDTH)) {
                let weight = (*score - max).exp();
                total += weight;
                for (o, &v) in out.iter_mut().zip(&value[head..][..HEAD]) {
                    *o = v.mul_add(weight, *o);
                }
            }
            let inverse = total.recip();
            for o in out {
                *o *= inverse;
            }
        },
    );
    result
}

fn merge_patches(x: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut merged = Vec::with_capacity(x.len());
    for y in (0..height).step_by(MERGE) {
        for col in (0..width).step_by(MERGE) {
            // mtmd's pixel shuffle packs TL, TR, BL, BR, then advances x.
            for dy in 0..MERGE {
                let start = ((y + dy) * width + col) * WIDTH;
                merged.extend_from_slice(&x[start..start + MERGE * WIDTH]);
            }
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_preserves_patch_and_output_order() {
        let patches: Vec<_> = (0..8)
            .flat_map(|i| std::iter::repeat_n(i as f32, WIDTH))
            .collect();
        let merged = merge_patches(&patches, 4, 2);
        let order: Vec<_> = merged.chunks_exact(WIDTH).map(|p| p[0] as u8).collect();
        assert_eq!(order, [0, 1, 4, 5, 2, 3, 6, 7]);
    }

    #[test]
    fn interpolates_position_at_pixel_centers() {
        let grid: Vec<_> = (0..GRID * GRID)
            .flat_map(|i| std::iter::repeat_n(i as f32, WIDTH))
            .collect();
        let mut row = [0.0; WIDTH];
        add_position(&mut row, &grid, 1, 0, 4, 2);
        assert_eq!(row[0], 7.5 * GRID as f32 + 11.5);
    }
}
