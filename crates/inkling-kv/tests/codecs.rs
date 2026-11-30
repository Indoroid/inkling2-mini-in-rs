use half::f16;
use inkling_kv::{
    CacheType, GLOBAL_SLOTS, HEAD_DIM, KeyQuery, ROW_DIM, Row, SWA_SLOTS, SlotCache, ValueHead,
    WINDOW, max_context, page_bytes, payload_bytes,
};

const FIXTURES: &str = include_str!("fixtures/ggml.txt");

fn sample(i: u32) -> Row {
    let edge = [
        0, 0x80000000, 0x3f808000, 0x3f818000, 0x3f801000, 0x3f803000, 0x7f800000, 0xff800000,
        0x7f800001, 0xfffea321, 0x7fc12345, 0x00008000, 0x00008001, 0x007f8000, 0x80018000,
        0x00800000, 0x33000000, 0x33000001, 0x33800000, 0x387fe000, 0x38800000, 0x3a000000,
        0x3a000001, 0xba400000, 0x3c700000, 0x3f880000, 0x3f980000, 0x43d80000, 0x43e00000,
        0xc3e10000, 0x477ff000,
    ];
    let mut random = 0x12345678_u32 + 71 * i;
    std::array::from_fn(|j| {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = ((random >> 8) as i32 - 8388608) as f32 * 2.0_f32.powi(-20);
        match i {
            1 => x * 2.0_f32.powi(-14),
            2 => {
                let ties = [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 0.0, -0.0];
                match j / 32 % 4 {
                    0 => ties[j % 8],
                    1 => -ties[j % 8],
                    2 => 0.625,
                    _ => -0.625,
                }
            }
            3 => f32::from_bits(edge[j % edge.len()]),
            4 => {
                if j % 2 == 0 {
                    -0.0
                } else {
                    0.0
                }
            }
            5 => x * 2.0_f32.powi(-60),
            _ => x,
        }
    })
}

fn hash(bytes: impl IntoIterator<Item = u8>) -> String {
    let digest = bytes.into_iter().fold(14695981039346656037_u64, |hash, b| {
        (hash ^ u64::from(b)).wrapping_mul(1099511628211)
    });
    format!("{digest:016x}")
}

fn packed(ty: CacheType, x: &Row) -> Vec<u8> {
    let mut bytes = vec![0; ty.row_bytes()];
    ty.store(x, &mut bytes);
    bytes
}

#[test]
fn shared_codecs_match_ggml_encoded_and_decoded_bits() {
    let mut formats = Vec::new();
    for line in FIXTURES.lines().filter(|line| !line.starts_with("dot ")) {
        let [name, sample_id, encoded, decoded] = line
            .split_whitespace()
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let ty: CacheType = name.strip_suffix("_cpu").unwrap_or(name).parse().unwrap();
        let input = sample(sample_id.parse().unwrap());
        let mut data = vec![0; ty.row_bytes()];
        if name.ends_with("_cpu") {
            ty.store_cpu(&input, &mut data);
        } else {
            ty.store(&input, &mut data);
        }
        assert_eq!(
            hash(data.iter().copied()),
            encoded,
            "encode {name} row {sample_id}"
        );
        let mut row = [0.0; ROW_DIM];
        ty.decode(&data, &mut row);
        assert_eq!(
            hash(row.into_iter().flat_map(f32::to_le_bytes)),
            decoded,
            "decode {name} row {sample_id}"
        );
        if !formats.contains(&ty) {
            formats.push(ty);
        }
    }
    assert_eq!(formats.len(), 10);
}

#[test]
fn paired_dots_match_ggml_cpu() {
    let x = sample(0);
    let q = sample(2);
    for line in FIXTURES.lines().filter(|line| line.starts_with("dot ")) {
        let [_, name, head, expected] = line
            .split_whitespace()
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let ty: CacheType = name.parse().unwrap();
        let head = head.parse::<usize>().unwrap();
        let expected = expected.parse::<f32>().unwrap();
        let query = [q.as_chunks::<HEAD_DIM>().0[head]; 3];
        let actual = KeyQuery::new(ty, head, &query).dot(&packed(ty, &x));
        for value in actual {
            assert!(
                (value - expected).abs() <= 1e-3 + expected.abs() * 1e-6,
                "{ty} {head}: {value} vs {expected}"
            );
        }
    }
}

#[test]
fn e5m2_covers_ties_subnormals_signed_zero_and_saturation() {
    let samples = [
        (0.0, 0x00, 0.0),
        (-0.0, 0x80, -0.0),
        (2.0_f32.powi(-17), 0x00, 0.0),
        (2.0_f32.powi(-16), 0x01, 2.0_f32.powi(-16)),
        (3.0 * 2.0_f32.powi(-17), 0x02, 2.0_f32.powi(-15)),
        (-7.0 * 2.0_f32.powi(-17), 0x84, -2.0_f32.powi(-14)),
        (1.125, 0x3c, 1.0),
        (1.375, 0x3e, 1.5),
        (1.875, 0x40, 2.0),
        (75000.0, 0x7b, 57344.0),
        (f32::NEG_INFINITY, 0xfb, -57344.0),
        (f32::NAN, 0x7e, f32::NAN),
    ];
    let mut row = [0.0; ROW_DIM];
    for (x, (input, _, _)) in row.iter_mut().zip(samples) {
        *x = input;
    }
    let data = packed(CacheType::F8E5M2, &row);
    CacheType::F8E5M2.decode(&data, &mut row);
    for (i, (_, bits, decoded)) in samples.into_iter().enumerate() {
        assert_eq!(data[i], bits, "sample {i}");
        assert_eq!(row[i].to_bits(), decoded.to_bits(), "sample {i}");
    }
}

#[test]
fn int4_group_scale_and_nibble_ties() {
    let mut row = [0.0; ROW_DIM];
    row[..4].copy_from_slice(&[7.0, 0.5, 1.5, -1.5]);
    row[16..20].copy_from_slice(&[-7.0, -0.5, 2.5, -3.5]);
    row[128] = 14.0;
    row[256] = 2.0_f32.powi(-30);
    let data = packed(CacheType::Int4, &row);
    assert_eq!(&data[..6], &[0x00, 0x3c, 0x97, 0x00, 0x22, 0xce]);
    assert_eq!(&data[66..69], &[0x00, 0x40, 0x07]);
    assert!(data[132..198].iter().all(|&x| x == 0));
    CacheType::Int4.decode(&data, &mut row);
    assert_eq!(&row[..4], &[7.0, 0.0, 2.0, -2.0]);
    assert_eq!(&row[16..20], &[-7.0, 0.0, 2.0, -4.0]);
    assert_eq!(row[128], 14.0);
    assert_eq!(row[256], 0.0);
}

#[test]
fn round_trip_and_grouped_runs_match_scalar() {
    let rows = [sample(0), sample(6), sample(7)];
    let query: [[f32; HEAD_DIM]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| rows[i][i * HEAD_DIM + j] * 0.125));
    let weights = [[0.125, 0.375, 0.25], [0.25, 0.125, 0.5], [0.625, 0.5, 0.25]];
    let head = 5;
    for ty in CacheType::ALL {
        let data = rows.each_ref().map(|row| packed(ty, row));
        let slices = data.each_ref().map(Vec::as_slice);
        let mut dots = [[0.0; 3]; 3];
        KeyQuery::new(ty, head, &query).dot_run(slices, &mut dots);
        let mut actual = [[0.0; HEAD_DIM]; 3];
        let mut expected = actual;
        ValueHead::new(ty, head).accumulate_run(slices, &weights, &mut actual);
        for i in 0..rows.len() {
            let mut row = [0.0; ROW_DIM];
            ty.decode(slices[i], &mut row);
            for (a, b) in row.into_iter().zip(rows[i]) {
                let limit = match ty {
                    CacheType::F32 => 0.0,
                    CacheType::F16 => 0.004,
                    CacheType::Bf16 => 0.03125,
                    CacheType::F8E4M3 => 0.25,
                    CacheType::Q8_0 => 0.04,
                    CacheType::Q5_0 => 0.50,
                    CacheType::Q5_1 => 0.27,
                    CacheType::Q4_0 | CacheType::Iq4Nl => 1.0,
                    CacheType::Q4_1 | CacheType::Int4 | CacheType::F8E5M2 => 0.75,
                };
                assert!((a - b).abs() <= limit, "{ty}: {a} vs {b}");
            }
            let values = &row.as_chunks::<HEAD_DIM>().0[head];
            for q in 0..3 {
                let scalar = scalar_dot(ty, slices[i], values, &query[q], head);
                assert!(
                    (dots[i][q] - scalar).abs() < 2e-4,
                    "{ty}: {} vs {scalar}",
                    dots[i][q]
                );
                for (acc, &v) in expected[q].iter_mut().zip(values) {
                    *acc = v.mul_add(weights[i][q], *acc);
                }
            }
        }
        assert_eq!(actual, expected, "{ty}");
        let mut rescaled = actual;
        let factors = [0.25, 1.0, 0.75];
        ValueHead::new(ty, head).accumulate(slices[0], factors, weights[0], &mut rescaled);
        let mut values = [0.0; HEAD_DIM];
        ty.decode_head(slices[0], head, &mut values);
        for q in 0..3 {
            for (i, &v) in values.iter().enumerate() {
                assert_eq!(
                    rescaled[q][i],
                    v.mul_add(weights[0][q], actual[q][i] * factors[q]),
                    "{ty}"
                );
            }
        }
    }
}

fn scalar_dot(ty: CacheType, bytes: &[u8], values: &[f32], q: &[f32], head: usize) -> f32 {
    let affine = matches!(ty, CacheType::Q4_1 | CacheType::Q5_1);
    let block_bytes = match ty {
        CacheType::Q8_0 => 34,
        CacheType::Q5_0 => 22,
        CacheType::Q5_1 => 24,
        CacheType::Q4_0 | CacheType::Iq4Nl => 18,
        CacheType::Q4_1 => 20,
        CacheType::Int4 => 0,
        _ => return values.iter().zip(q).map(|(k, q)| k * q).sum(),
    };
    let bytes = &bytes[head * ty.head_bytes()..];
    values
        .as_chunks::<32>()
        .0
        .iter()
        .zip(q.as_chunks::<32>().0)
        .enumerate()
        .map(|(i, (k, q))| {
            let block = &bytes[i * block_bytes..];
            let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
            let min = if affine {
                f16::from_le_bytes([block[2], block[3]]).to_f32()
            } else {
                0.0
            };
            let max = q.iter().map(|x| x.abs()).fold(0.0, f32::max);
            let d = max / 127.0;
            let id = if max == 0.0 { 0.0 } else { 127.0 / max };
            let codes: Vec<_> = q.iter().map(|x| (x * id).round_ties_even()).collect();
            let correction = f16::from_f32(d * codes.iter().sum::<f32>()).to_f32() * min;
            let dot: f32 = k
                .iter()
                .zip(codes)
                .map(|(k, q)| ((k - min) / scale).round() * q)
                .sum();
            dot * scale * f16::from_f32(d).to_f32() + correction
        })
        .sum()
}

#[test]
fn mixed_cache_wraps_and_global_cache_keeps_history() {
    let k = CacheType::F32;
    let v = CacheType::Q5_1;
    let mut ring = SlotCache::new(k, v, true);
    let mut global = SlotCache::new(k, v, false);
    assert!(ring.is_empty());
    assert_eq!(ring.allocated_bytes(), 0);
    for position in 0..(2 * WINDOW + 13) {
        let key = [position as f32; ROW_DIM];
        let value = [-(position as f32); ROW_DIM];
        ring.push(&key, &value);
        global.push(&key, &value);
        if position == WINDOW - 1 {
            assert_eq!(ring.first_position(), 0);
            assert_eq!(ring.len(), WINDOW);
        }
    }
    let next = 2 * WINDOW + 13;
    assert_eq!(ring.next_position(), next);
    assert_eq!(ring.first_position(), next - WINDOW);
    assert_eq!(ring.len(), WINDOW);
    assert!(ring.get(next - WINDOW - 1).is_none());
    assert!(ring.get(next).is_none());
    assert_eq!(global.len(), next);
    assert_eq!(global.first_position(), 0);
    for (slot, start) in [(&ring, next - WINDOW), (&global, 0)] {
        let mut row = [0.0; ROW_DIM];
        for (position, (key, value)) in (start..next).zip(slot.rows()) {
            k.decode(key, &mut row);
            assert_eq!(row[0], position as f32);
            assert_eq!(row[ROW_DIM - 1], position as f32);
            v.decode(value, &mut row);
            assert_eq!(row[0], f16::from_f32(-(position as f32)).to_f32());
        }
        let (key, _) = slot.rows().next_back().unwrap();
        k.decode(key, &mut row);
        assert_eq!(row[0], (next - 1) as f32);
        assert_eq!(
            slot.payload_bytes(),
            slot.len() * (k.row_bytes() + v.row_bytes())
        );
        assert!(slot.allocated_bytes() > slot.payload_bytes());
    }
    ring.clear();
    assert!(ring.is_empty());
    assert_eq!(ring.next_position(), 0);
    assert_eq!(ring.allocated_bytes(), 0);
    ring.push(&[11.0; ROW_DIM], &[23.0; ROW_DIM]);
    assert!(ring.get(0).is_some());
}

#[test]
fn admission_inverts_the_context_formula() {
    let expected = [
        4096, 2048, 2048, 1024, 1024, 1088, 704, 768, 576, 640, 576, 528,
    ];
    assert_eq!(CacheType::ALL.map(CacheType::row_bytes), expected);
    for k in CacheType::ALL {
        for v in CacheType::ALL {
            let width = k.row_bytes() + v.row_bytes();
            for context in [0, 1, 1023, 1024, 1025, 8192, 32768, 1048576] {
                let budget = width * (context.min(WINDOW) * SWA_SLOTS + context * GLOBAL_SLOTS);
                assert_eq!(payload_bytes(context, k, v), Some(budget));
                assert_eq!(max_context(budget, k, v), context);
                if budget > 0 {
                    assert_eq!(max_context(budget - 1, k, v), context - 1);
                }
                assert!(page_bytes(context, k, v).unwrap() >= budget);
            }
            assert_eq!(payload_bytes(usize::MAX, k, v), None);
            assert_eq!(page_bytes(usize::MAX, k, v), None);
        }
    }
}

#[test]
fn nasm_pages_match_rust_for_all_codecs_and_mixed_rows() {
    use inkling_kv::{
        HEAD_DIM, KV_HEADS, KeyQuery, PAGE_ROWS, QueryGroup, ROW_DIM, Update, ValueHead,
    };

    fn sample(i: usize) -> f32 {
        ((i.wrapping_mul(3907).wrapping_add(5483) % 4801) as f32 - 2400.) / 977.
    }

    for (i, key_type) in CacheType::ALL.into_iter().enumerate() {
        let value_type = CacheType::ALL[(i + 5) % CacheType::ALL.len()];
        let key_width = key_type.row_bytes();
        let stride = key_width + value_type.row_bytes();
        let count = PAGE_ROWS + 3;
        // Offset every base address away from the natural SIMD alignment.
        let mut packed = vec![0; 1 + count * stride];
        let page = &mut packed[1..];
        for (i, row) in page.chunks_exact_mut(stride).enumerate() {
            let k = std::array::from_fn::<_, ROW_DIM, _>(|j| sample(i * 321 + j));
            let v = std::array::from_fn::<_, ROW_DIM, _>(|j| sample(i * 17 + j * 3));
            let (key, value) = row.split_at_mut(key_width);
            let mut expected_key = vec![0; key.len()];
            let mut expected_value = vec![0; value.len()];
            key_type.store_cpu(&k, &mut expected_key);
            value_type.store_cpu(&v, &mut expected_value);
            key_type.store_cpu_fast(&k, key);
            value_type.store_cpu_fast(&v, value);
            assert_eq!(key, expected_key, "K {key_type} row {i}");
            assert_eq!(value, expected_value, "V {value_type} row {i}");
        }
        let query: QueryGroup =
            std::array::from_fn(|h| std::array::from_fn(|j| sample(h * HEAD_DIM + j + 112)));
        let updates: Vec<_> = (0..count)
            .map(|i| Update {
                rescale: [1., if i % 13 == 0 { 0.5 } else { 1. }, 0.9],
                weight: [sample(i) / 9., sample(i * 11) / 20., sample(i * 549) / 10.],
            })
            .collect();
        for head in 0..KV_HEADS {
            let k = KeyQuery::new(key_type, head, &query);
            let v = ValueHead::new(value_type, head);
            let mut actual = vec![[0.; 3]; count];
            k.dot_page(page, stride, &mut actual);
            let mut expected_out = [[0.; HEAD_DIM]; 3];
            for (i, ((row, actual), update)) in page
                .chunks_exact(stride)
                .zip(actual)
                .zip(&updates)
                .enumerate()
            {
                assert_eq!(
                    actual.map(f32::to_bits),
                    k.dot(&row[..key_width]).map(f32::to_bits),
                    "{key_type} head {head} row {i}"
                );
                v.accumulate(
                    &row[key_width..],
                    update.rescale,
                    update.weight,
                    &mut expected_out,
                );
            }
            let mut out = [[0.; HEAD_DIM]; 3];
            v.accumulate_page(page, stride, key_width, &updates, &mut out);
            assert_eq!(
                out.map(|h| h.map(f32::to_bits)),
                expected_out.map(|h| h.map(f32::to_bits)),
                "{value_type} head {head}"
            );
        }
    }
}

#[test]
fn nasm_encodes_float_special_values_and_quantizer_boundaries() {
    let rows = [
        std::array::from_fn(|i| f32::from_bits((i as u32).wrapping_mul(0x7000781))),
        std::array::from_fn(|i| {
            [
                0.,
                -0.,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                -f32::NAN,
            ][i % 6]
        }),
        std::array::from_fn(|i| (i % 129) as f32 / 512. - 0.125),
    ];
    for ty in [CacheType::F16, CacheType::F8E4M3] {
        for src in &rows {
            let mut rust = vec![0; ty.row_bytes()];
            let mut nasm = rust.clone();
            ty.store_cpu(src, &mut rust);
            ty.store_cpu_fast(src, &mut nasm);
            assert_eq!(nasm, rust, "{ty}");
        }
    }
    let integer_rows = [
        [0.; inkling_kv::ROW_DIM],
        std::array::from_fn(|i| (i as f32 % 127. - 63.5) / 11.),
        std::array::from_fn(|i| ((i % 7) as f32 - 3.) * 1e-10),
    ];
    for ty in [CacheType::Q8_0, CacheType::Q4_0, CacheType::Int4] {
        for src in &integer_rows {
            let mut rust = vec![0; ty.row_bytes()];
            let mut nasm = rust.clone();
            ty.store_cpu(src, &mut rust);
            ty.store_cpu_fast(src, &mut nasm);
            assert_eq!(nasm, rust, "{ty}");
        }
    }
}
