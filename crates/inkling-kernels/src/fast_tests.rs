use super::{Kind, dot_quantized, q8_activation};
use crate::fast::{self, Gemv, Group, PANEL, Q8};
use inkling_gguf::Gguf;
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use crate::fast::variants::*;

type Variants = (
    &'static [(&'static str, Gemv)],
    &'static [(&'static str, Group)],
);
fn variants(kind: Kind) -> Variants {
    match kind {
        Kind::Q8_0 => (Q8_GEMV, Q8_GROUP),
        Kind::NVFP4 => (NV_GEMV, NV_GROUP),
        _ => unreachable!(),
    }
}

fn rng(seed: &mut u64) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 32) as u32
}

fn inputs(width: usize) -> ([Q8; PANEL], [Vec<f32>; PANEL]) {
    let mut seed = 0xdb11654;
    let actual = std::array::from_fn(|t| {
        (0..width)
            .map(|i| {
                if t == 0 && i < 32 {
                    [127., 0.5, 1.5, -0.5, -1.5, -127., 0., 0.][i % 8]
                } else if t == 1 && i / 32 == 0 {
                    0.
                } else {
                    (rng(&mut seed) as i32) as f32 / i32::MAX as f32
                }
            })
            .collect::<Vec<_>>()
    });
    let q8 = std::array::from_fn(|i| {
        let mut q = Q8::ZERO;
        q.quantize(&actual[i]);
        let expected = q8_activation(&actual[i]);
        for (b, x) in expected.iter().enumerate() {
            assert_eq!(q.scales[b].to_bits(), x.scale.to_bits());
            for j in 0..32 {
                assert_eq!(f32::from(q.quants[b * 32 + j]), x.quants[j]);
            }
        }
        q
    });
    (q8, actual)
}

fn random_rows(kind: Kind, width: usize, rows: usize) -> Vec<u8> {
    let row = kind.row_bytes(width).unwrap();
    let mut seed = 0x246813579;
    let mut weights = vec![0; row * rows];
    for (i, b) in weights.iter_mut().enumerate() {
        *b = rng(&mut seed) as u8;
        if kind == Kind::Q8_0 && i % 34 == 1 {
            // Finite F16 scales. Signed bytes include -128.
            *b &= 0x6f;
        }
    }
    weights
}

fn check_rows(kind: Kind, width: usize, data: &[u8]) {
    let row = kind.row_bytes(width).unwrap();
    let (q8, actual) = inputs(width);
    let pointers = q8.each_ref().map(|a| a as *const Q8);
    let (gemv, group) = variants(kind);
    for count in [1, 2, 3, 4, 7, 12, 15] {
        let expected: [Vec<u32>; PANEL] = actual.each_ref().map(|x| {
            let activation = q8_activation(x);
            data.chunks_exact(row)
                .take(count)
                .map(|row| dot_quantized(kind, row, &activation).to_bits())
                .collect()
        });
        let mut output = vec![0.0_f32; count + 1];
        for &(label, kernel) in gemv {
            for (t, &input) in pointers.iter().enumerate() {
                // SAFETY: row count and width fit the input and output allocations.
                unsafe { kernel(data.as_ptr(), input, output.as_mut_ptr(), count, width) };
                let got: Vec<u32> = output[..count].iter().map(|x| x.to_bits()).collect();
                assert_eq!(
                    got, expected[t],
                    "{kind:?} {label} {count}x{width} token {t}"
                );
                assert_eq!(output[count], 0.);
            }
        }

        let tails = if kind == Kind::Q8_0 { Q8_TAIL } else { NV_TAIL };
        for tokens in 2..=PANEL {
            let tail = tails.get(tokens - 2).map(|&kernel| ("native tail", kernel));
            for (label, kernel) in group.iter().copied().chain(tail) {
                let mut output: [Vec<f32>; PANEL] = std::array::from_fn(|_| vec![0.; count + 1]);
                let mut destinations = output.each_mut().map(|v| v.as_mut_ptr());
                let mut input = pointers;
                for tail in tokens..PANEL {
                    input[tail] = input[tokens - 1];
                    destinations[tail] = destinations[tokens - 1];
                }
                // SAFETY: valid pointer arrays repeat the final token for inactive lanes.
                unsafe {
                    kernel(
                        data.as_ptr(),
                        input.as_ptr(),
                        destinations.as_ptr(),
                        count,
                        width,
                    )
                };
                for (t, got) in output[..tokens].iter().enumerate() {
                    assert_eq!(
                        got[..count].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        expected[t],
                        "{kind:?} {label} {count}x{width} token {t}/{tokens}"
                    );
                    assert_eq!(got[count], 0.);
                }
            }
        }
    }
}

#[test]
fn quantized_kernels_match_random_rows_and_tails() {
    for (kind, widths) in [
        (Kind::Q8_0, [32, 96, 1152, 2304]),
        (Kind::NVFP4, [64, 192, 1152, 2304]),
    ] {
        for width in widths {
            check_rows(kind, width, &random_rows(kind, width, 15));
        }
    }
}

#[test]
#[ignore = "requires the Inkling GGUF specified by INKLING_MODEL"]
fn quantized_kernels_match_mapped_model_rows() {
    let path = std::env::var_os("INKLING_MODEL").expect("set INKLING_MODEL");
    // SAFETY: the test treats the supplied GGUF as immutable.
    let model = unsafe { Gguf::open(std::path::Path::new(&path)).unwrap() };
    for name in [
        "output.weight",
        "blk.0.ffn_gate_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.20.ffn_gate_up_exps.weight",
        "blk.23.ffn_down_exps.weight",
    ] {
        let tensor = model.tensor(name).unwrap();
        let start = tensor.row_bytes() * 23;
        check_rows(
            tensor.info().kind,
            tensor.info().shape[0],
            &tensor.bytes()[start..],
        );
    }
}

#[test]
fn batch_entry_points_cover_full_tiles_and_remainders() {
    let width = 192;
    let rows = 11;
    let (q8, values) = inputs(width);
    for (kind, kernel) in [
        (Kind::Q8_0, fast::ink_q8_batch_rows as fast::BatchRows),
        (Kind::NVFP4, fast::ink_nv_batch_rows as fast::BatchRows),
    ] {
        let weights = random_rows(kind, width, rows);
        let stride = kind.row_bytes(width).unwrap();
        let input: [*const Q8; fast::MAX_BATCH] = std::array::from_fn(|i| &raw const q8[i % PANEL]);
        let expected = values.each_ref().map(|v| {
            let a = q8_activation(v);
            weights
                .chunks_exact(stride)
                .map(|w| dot_quantized(kind, w, &a).to_bits())
                .collect::<Vec<_>>()
        });
        for count in [1, 2, 3, 4, 5, 6, 7, 63, 64] {
            let mut values = vec![[f32::NAN; 11]; count];
            let output: Vec<_> = values.iter_mut().map(|v| v.as_mut_ptr()).collect();
            // SAFETY: each token has a valid activation pointer and a disjoint output of rows elements.
            unsafe {
                kernel(
                    weights.as_ptr(),
                    input.as_ptr(),
                    output.as_ptr(),
                    rows,
                    width,
                    count,
                )
            };
            for (i, row) in values.iter().enumerate() {
                assert_eq!(row.map(f32::to_bits).as_slice(), expected[i % PANEL]);
            }
        }
    }
}

#[test]
fn intrinsic_dots_match_reference_order() {
    let mut seed = 0x12345678;
    for n in [15, 63, 64, 67, 127, 128, 132, 1152, 2304] {
        let mut random = || {
            (0..n)
                .map(|_| rng(&mut seed) as i32 as f32 / 2147483648.)
                .collect::<Vec<_>>()
        };
        let a = random();
        let b = random();
        for (mathematics, batched) in [(super::Math::Ggml, false), (super::Math::GgmlBatch, true)] {
            let scalar = super::dot_f32(&a, &b, mathematics);
            assert_eq!(fast::f32_dot(&a, &b, batched).to_bits(), scalar.to_bits());
        }
        let mut bf16_a = vec![0; n];
        let mut bf16_b = vec![0; n];
        fast::to_bf16(&a, &mut bf16_a);
        fast::to_bf16(&b, &mut bf16_b);
        let a_bytes: Vec<u8> = bf16_a.iter().flat_map(|x| x.to_le_bytes()).collect();
        let widened: Vec<_> = bf16_b
            .iter()
            .map(|&x| half::bf16::from_bits(x).to_f32())
            .collect();
        for batched in [false, true] {
            let scalar = super::dot_bf16(&a_bytes, &widened, batched);
            assert_eq!(
                fast::bf16_dot(&a_bytes, &bf16_b, batched).to_bits(),
                scalar.to_bits()
            );
        }
    }
}

fn median(run: impl FnMut()) -> Duration {
    let mut run = run;
    run();
    let mut times = [Duration::ZERO; 5];
    for t in &mut times {
        let start = Instant::now();
        for _ in 0..48 {
            run();
        }
        *t = start.elapsed() / 48;
    }
    times.sort_unstable();
    times[2]
}

#[test]
#[ignore = "run an already compiled release test binary pinned to one CPU"]
fn microbench_quantized() {
    let rows = 1536;
    let width = 2304;
    let (q8, _) = inputs(width);
    let inputs = q8.each_ref().map(|a| a as *const Q8);
    for kind in [Kind::Q8_0, Kind::NVFP4] {
        let weights = random_rows(kind, width, rows);
        let mut out: [Vec<f32>; PANEL] = std::array::from_fn(|_| vec![0.; rows]);
        let outputs = out.each_mut().map(|v| v.as_mut_ptr());
        let (gemv, group) = variants(kind);
        for &(label, kernel) in gemv {
            let t = median(|| {
                // SAFETY: arrays hold exactly the needed input and output data.
                unsafe {
                    kernel(
                        black_box(weights.as_ptr()),
                        inputs[0],
                        outputs[0],
                        rows,
                        width,
                    )
                }
            });
            println!(
                "{kind:?} GEMV {label:>10} {:8.1} ns/row",
                t.as_nanos() as f64 / rows as f64
            );
        }
        for &(label, kernel) in group {
            let t = median(|| {
                // SAFETY: pointer arrays hold four disjoint outputs and four inputs.
                unsafe {
                    kernel(
                        black_box(weights.as_ptr()),
                        inputs.as_ptr(),
                        outputs.as_ptr(),
                        rows,
                        width,
                    )
                }
            });
            println!(
                "{kind:?} GEMM {label:>10} {:8.1} ns/row/token",
                t.as_nanos() as f64 / (rows * PANEL) as f64
            );
        }
    }
}

#[test]
fn elementwise_intrinsics_match_scalar_with_tails() {
    let mut seed = 0x123433;
    let mut random = || (rng(&mut seed) as i32) as f32 / 200_000_000.;
    let values: [f32; 37] = std::array::from_fn(|_| random());
    let up: [f32; 37] = std::array::from_fn(|_| random());
    let sigmoid = |x: f32| 1. / (1. + (-x).exp());
    let cap = |x: f32, c: f32| (x * (1. / c)).tanh() * c;
    let mut actual = values;
    fast::sigmoid(&mut actual);
    assert_eq!(
        actual.map(f32::to_bits),
        values.map(|x| sigmoid(x).to_bits())
    );
    let mut actual = values;
    fast::softcap(&mut actual, 30.);
    assert_eq!(
        actual.map(f32::to_bits),
        values.map(|x| cap(x, 30.).to_bits())
    );

    let weight = 0.17;
    let beta = 7.3;
    let linear = 4.2;
    let mut gate_up = values.to_vec();
    gate_up.extend(up);
    let mut actual = [0.; 37];
    fast::situ(&gate_up, &mut actual, weight, beta, linear);
    let expected = std::array::from_fn(|i| {
        let gate = weight * values[i];
        ((cap(gate, beta) * sigmoid(gate)) * cap(weight * up[i], linear)).to_bits()
    });
    assert_eq!(actual.map(f32::to_bits), expected);
}

#[test]
fn attention_shares_f16_rows_without_changing_online_reduction() {
    const D: usize = 128;
    const R: usize = 16;
    const N: usize = 7;
    let mut seed = 0xa496133;
    let mut random = || (rng(&mut seed) as i32) as f32 / 2147483648.;
    let queries: [f32; 3 * D] = std::array::from_fn(|_| random());
    let relative: [f32; 3 * R] = std::array::from_fn(|_| random());
    let keys: [[u16; D]; N] =
        std::array::from_fn(|_| std::array::from_fn(|_| half::f16::from_f32(random()).to_bits()));
    let values: [[u16; D]; N] =
        std::array::from_fn(|_| std::array::from_fn(|_| half::f16::from_f32(random()).to_bits()));
    let slopes: [[f32; R]; N] = std::array::from_fn(|_| std::array::from_fn(|_| random()));
    let sinks: [f32; 3] = std::array::from_fn(|_| random());
    let bias = |i: usize| (i >= 2).then_some(slopes[i].as_slice());
    let bytes = |rows: &[[u16; D]; N]| {
        rows.map(|row| {
            let mut out = [0_u8; 2 * D];
            for (pair, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(row) {
                pair.copy_from_slice(&x.to_le_bytes());
            }
            out
        })
    };
    let (key_bytes, value_bytes) = (bytes(&keys), bytes(&values));
    let mut actual = [0.; 3 * D];
    fast::attention3(
        &queries,
        &relative,
        &sinks,
        (0..N).map(|i| (key_bytes[i].as_slice(), value_bytes[i].as_slice(), bias(i))),
        &mut actual,
    );
    for (h, actual) in actual.chunks_exact(D).enumerate() {
        let q = &queries[h * D..][..D];
        let r = &relative[h * R..][..R];
        let mut answer = [0.; D];
        let mut maximum = f32::NEG_INFINITY;
        let mut sum = 0.0_f32;
        for i in 0..N {
            let k = keys[i].map(|x| half::f16::from_bits(x).to_f32());
            let v = values[i].map(|x| half::f16::from_bits(x).to_f32());
            let bias = bias(i).map_or(0., |b| crate::dot_f32(r, b, crate::Math::F32));
            let score = crate::dot_f16_key(q, &k) * (1. / (D as f32).sqrt()) + (bias - sinks[h]);
            let next = maximum.max(score);
            let rescale = (maximum - next).exp();
            let weight = (score - next).exp();
            for (o, value) in answer.iter_mut().zip(v) {
                *o = value.mul_add(weight, *o * rescale);
            }
            maximum = next;
            sum = sum.mul_add(rescale, weight);
        }
        let sink_max = maximum.max(0.);
        let rescale = (maximum - sink_max).exp();
        let inverse = 1. / (sum * rescale + (-sink_max).exp());
        let expected = answer.map(|x| ((x * rescale) * inverse).to_bits());
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected
        );
    }
}


#[test]
#[should_panic]
fn short_bf16_row_is_rejected_before_simd() {
    fast::bf16_dot(&[0; 2], &[0; 32], true);
}

/// Compare a vector kernel with the scalar libm call on the inputs `bits`, bit for bit.
fn vmath_matches(kernel: fn(&mut [f32]), scalar: fn(f32) -> f32, bits: impl Iterator<Item = u32>) {
    let mut chunk = Vec::with_capacity(4099);
    let check = |chunk: &mut Vec<f32>| {
        let expected: Vec<u32> = chunk.iter().map(|&x| scalar(x).to_bits()).collect();
        kernel(chunk);
        for ((&got, want), i) in chunk.iter().zip(expected).zip(0..) {
            assert_eq!(got.to_bits(), want, "lane {i}: got {got:e}, want {:e}", f32::from_bits(want));
        }
        chunk.clear();
    };
    for b in bits {
        chunk.push(f32::from_bits(b));
        // An odd chunk length exercises the masked tail on every call.
        if chunk.len() == 4099 {
            check(&mut chunk);
        }
    }
    check(&mut chunk);
}

#[test]
fn vmath_edges_and_samples() {
    let edges = [
        0u32, 0x8000_0000, 1, 0x8000_0001, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffc0_0001,
        0x7f7f_ffff, 0xff7f_ffff, 0x42b1_7217, 0x42b1_7218, 0xc2cf_f1b4, 0xc2cf_f1b5, 0xc2ce_8ecf,
        0xc2ce_8ed0, 0x42b0_0000, 0xc2b0_0000, 0x4110_2cb3, 0x4110_2cb4, 0x3980_0000, 0x397f_ffff,
        0x3300_0000, 0x32ff_ffff, 0xb300_0000, 0x3f80_0000, 0xbf80_0000,
    ];
    // A fixed odd stride covers every exponent and sign without the full 2^32 sweep.
    let samples = (0..1u64 << 24).map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32);
    for (kernel, scalar) in [(fast::exp as fn(&mut [f32]), f32::exp as fn(f32) -> f32), (fast::tanh, f32::tanh)] {
        vmath_matches(kernel, scalar, edges.iter().copied().chain(samples.clone()));
    }
}

/// All 2^32 inputs, one slice per thread: `cargo test --release vmath_exhaustive -- --ignored`.
#[test]
#[ignore]
fn vmath_exhaustive() {
    for (kernel, scalar) in [(fast::exp as fn(&mut [f32]), f32::exp as fn(f32) -> f32), (fast::tanh, f32::tanh)] {
        std::thread::scope(|scope| {
            for t in 0..16u64 {
                scope.spawn(move || {
                    let range = (t << 28) as u32..=(((t + 1) << 28) - 1) as u32;
                    vmath_matches(kernel, scalar, range);
                });
            }
        });
    }
}


/// Throughput of the vector exp/tanh against the scalar libm loop (`-- --ignored --nocapture`).
#[test]
#[ignore]
fn vmath_speed() {
    let base: Vec<f32> = (0..4096).map(|i| (i as f32 - 2048.) / 256.).collect();
    for (name, kernel, scalar) in [
        ("exp", fast::exp as fn(&mut [f32]), f32::exp as fn(f32) -> f32),
        ("tanh", fast::tanh, f32::tanh),
    ] {
        let mut x = base.clone();
        let mut time = |f: &mut dyn FnMut(&mut [f32])| {
            let start = Instant::now();
            for _ in 0..2000 {
                x.copy_from_slice(&base);
                f(black_box(&mut x));
            }
            start.elapsed().as_secs_f64() * 1e9 / (2000. * 4096.)
        };
        let scalar_ns = time(&mut |x| x.iter_mut().for_each(|v| *v = scalar(*v)));
        let vector_ns = time(&mut |x| kernel(x));
        println!("{name}: scalar {scalar_ns:.2} ns/elem, vector {vector_ns:.2} ns/elem, {:.1}x", scalar_ns / vector_ns);
    }
}

fn f32_matrix(width: usize, rows: usize) -> (inkling_gguf::TensorInfo, Vec<u8>, Vec<f32>) {
    let info = inkling_gguf::TensorInfo::detached("synthetic".into(), vec![width, rows], Kind::F32)
        .unwrap();
    let mut seed = 0x2c791f00;
    let mut random = || (rng(&mut seed) as i32) as f32 / 2147483648.;
    let x = (0..width).map(|_| random()).collect();
    let mut bytes = vec![0; 1 + 4 * width * rows];
    for (i, chunk) in bytes[1..].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let w = match i % 23 {
            0 => -0.,
            1 => f32::from_bits(1),
            2 => f32::MIN_POSITIVE,
            _ => random(),
        };
        *chunk = w.to_le_bytes();
    }
    (info, bytes, x)
}

#[test]
fn f32_matrix_projection_matches_rust_for_all_row_and_width_tails() {
    use crate::{Math, Matrix};
    use fast::Input;
    use inkling_gguf::Tensor;

    for width in (1..=128).chain([192, 2304]) {
        let (info, storage, x) = f32_matrix(width, 12);
        let matrix = Matrix::new(Tensor::detached(&info).with_bytes(&storage[1..])).unwrap();
        for (batched, math) in [(false, Math::Ggml), (true, Math::GgmlBatch)] {
            for rows in 0..=11 {
                let expected = matrix.mul_rows(&x, 1, rows, math);
                let mut values = vec![f32::NAN; rows];
                matrix.batch_rows(1, &[Input::F32(&x)], &mut [&mut values], batched);
                assert!(
                    values
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "width {width}, rows {rows}, batched {batched}"
                );
            }
        }
    }
}

#[test]
#[ignore = "run pinned to one core in release mode"]
fn microbench_f32_matrix() {
    for (width, rows) in [(2304, 16), (2304, 144), (2304, 288), (3072, 48), (2304, 1)] {
        let (info, storage, x) = f32_matrix(width, rows);
        let matrix =
            crate::Matrix::new(inkling_gguf::Tensor::detached(&info).with_bytes(&storage[1..]))
                .unwrap();
        let mut out = vec![0.; rows];
        let t = median(|| {
            matrix.batch_rows(
                0,
                &[fast::Input::F32(black_box(&x))],
                &mut [&mut out],
                false,
            );
            black_box(&out);
        });
        println!(
            "F32 {width}x{rows} {:.2} ns/row",
            t.as_secs_f64() * 1e9 / rows as f64
        );
    }
}
