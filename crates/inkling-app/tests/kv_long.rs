use anyhow::{Context, Result, ensure};
use inkling_app::{
    cli::{ExpertArgs, stream_experts},
    sampler::{Params, Sampler},
    tokenizer::Tokenizer,
};
use inkling_engine::fast::{self, CacheType, StreamConfig};
use inkling_gguf::Gguf;
use std::path::{Path, PathBuf};

/// A run can cover both context boundaries in one prefill per tier. The test records
/// the 16K result before proceeding to 32K, so a partial run has a precise stopping point.
#[test]
#[ignore = "real 16K/32K prefill for each codec and mode; requires idle host and packed LES model"]
fn resident_and_streamed_logits_at_real_16k() -> Result<()> {
    use inkling_engine::Input;
    use inkling_state::{PrefixPart, PrefixStore};
    use std::time::{Duration, Instant};

    let model = std::env::var_os("INKLING_MODEL").context("set INKLING_MODEL to the .les.gguf")?;
    let directory = PathBuf::from(
        std::env::var_os("INKLING_KV_DATA").context("set INKLING_KV_DATA to the SSD directory")?,
    );
    let length = std::env::var("INKLING_KV_GATE_LENGTH")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(32_768);
    ensure!(
        [16_384, 32_768].contains(&length),
        "gate length must be 16384 or 32768"
    );
    let prepared = std::env::var_os("INKLING_KV_GATE_SNAPSHOT");
    ensure!(
        prepared.is_none()
            || (length == 32_768 && std::env::var_os("INKLING_KV_GATE_CODEC").is_some()),
        "a prepared 16K snapshot for the 32K parity gate requires a single explicit codec"
    );
    let check_restore = std::env::var_os("INKLING_KV_GATE_RESTORE").is_some();
    let chunk = std::env::var("INKLING_KV_GATE_CHUNK")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(fast::TILE);
    // SAFETY: the gate treats the supplied model file as immutable.
    let gguf = unsafe { Gguf::open(Path::new(&model))? };
    ensure!(
        gguf.get("les.moe.version").is_some(),
        "this gate requires the packed model"
    );
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let text = include_str!("../../../tests/data/m5-tide-station.txt");
    let prompt = tokenizer.encode(&text.repeat(40))?;
    ensure!(prompt.len() >= length, "fixture does not fill the context");
    let capacity = length + 4;
    let mut codecs = vec![
        CacheType::F16,
        CacheType::Q8_0,
        CacheType::Q4_0,
        CacheType::Int4,
    ];
    if let Ok(codec) = std::env::var("INKLING_KV_GATE_CODEC") {
        codecs = vec![codec.parse()?];
    }
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let budget = ExpertArgs {
        expert_cache_gib: Some("4".into()),
        prefetch: false,
    };
    let cache_dir = directory.join(format!("parity-prefix-{}", std::process::id()));
    if check_restore {
        std::fs::create_dir(&cache_dir)?;
    }
    struct Cleanup(Option<PathBuf>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            if let Some(dir) = &self.0 {
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }
    let _cleanup = Cleanup(check_restore.then(|| cache_dir.clone()));
    for codec in codecs {
        let mut oracle: Vec<(Vec<Vec<u32>>, Vec<u32>)> = Vec::new();
        let mut store = check_restore
            .then(|| {
                PrefixStore::open(
                    &cache_dir,
                    1,
                    [codec.name(); 2],
                    "exact-gate",
                    2 * codec.row_bytes(),
                    4 << 30,
                    Duration::ZERO,
                )
            })
            .transpose()?;
        for streamed in [false, true] {
            let tier = if streamed { "T1" } else { "T0" };
            let mut engine = fast::Model::bind_with_cache(&gguf, 8, codec, codec)?;
            engine.set_prefill_chunk(chunk)?;
            if streamed {
                engine.stream_kv(StreamConfig {
                    directory: directory.clone(),
                    resident_rows: 0,
                });
            }
            let bytes = engine.kv_bytes(capacity);
            stream_experts(&mut engine, &gguf, &budget, bytes)?;
            let mut sequence = engine.sequence(capacity)?;
            let mut previous = 0;
            let reused = if let Some(snapshot) = &prepared {
                let file = std::fs::File::open(snapshot)?;
                sequence.load(&mut std::io::BufReader::with_capacity(1 << 20, file))?;
                ensure!(
                    sequence.position() == 16_383,
                    "prepared 16K snapshot has the wrong position"
                );
                previous = sequence.position();
                eprintln!(
                    "{codec} {tier}: loaded {previous} real rows from the 16K matrix fixture"
                );
                previous
            } else {
                0
            };
            let mut prefill = Duration::ZERO;
            for (i, end) in [16_384, 32_768]
                .into_iter()
                .take_while(|&end| end <= length)
                .enumerate()
            {
                let mut logits = Vec::new();
                for input in prompt[previous..end].chunks(chunk.max(1024)) {
                    let start = Instant::now();
                    let values = sequence.prefill_canonical(&[Input::Tokens(input)])?;
                    prefill += start.elapsed();
                    if previous + input.len() == end {
                        logits.extend_from_slice(values);
                    }
                    previous += input.len();
                    if previous.is_multiple_of(4096) || previous == end {
                        eprintln!(
                            "{codec} {tier} prefilled {previous}/{length} ({reused} prepared rows) in {:.3}s",
                            prefill.as_secs_f64()
                        );
                    }
                }
                if !streamed && let Some(store) = &mut store {
                    store.save(&prompt[..end], |part, w| match part {
                        PrefixPart::Extent { slot, first, rows } => {
                            sequence.save_extent(slot, first, rows, w)
                        }
                        PrefixPart::Hybrid { position } => sequence.save_hybrid(position, w),
                    })?;
                }
                if end < length {
                    sequence.checkpoint();
                }
                let mut states = vec![bits(&logits)];
                let mut greedy = Vec::new();
                let mut sampler = Sampler::new(Params::greedy());
                for _ in 0..4 {
                    let id = sampler.sample(&logits, &[])?;
                    greedy.push(id);
                    logits.copy_from_slice(sequence.step_batched(id)?);
                    states.push(bits(&logits));
                }
                if streamed {
                    let bytes_read = sequence.kv_io_stats().unwrap().read_bytes;
                    ensure!(bytes_read > 0, "forced T1 did not read disk");
                    ensure!(
                        (&states, &greedy) == (&oracle[i].0, &oracle[i].1),
                        "{codec} {end}: T0/T1 logit or greedy mismatch"
                    );
                    eprintln!(
                        "{codec} {end}: T0/T1 bit-identical (five logit vectors, four greedy IDs); cumulative T1 reads {bytes_read} bytes"
                    );
                    if let Some(store) = &mut store {
                        for round in 1..=2 {
                            let start = Instant::now();
                            let hit = store
                                .longest_prefix(&prompt[..end])?
                                .context("missing prefix checkpoint")?;
                            ensure!(hit.tokens == end, "wrong checkpoint position");
                            let mut restored = engine.sequence(end + 1)?;
                            store.restore(&hit, |part, r| match part {
                                PrefixPart::Extent { slot, first, rows } => {
                                    restored.load_extent(slot, first, rows, r)
                                }
                                PrefixPart::Hybrid { position } => {
                                    restored.load_hybrid(position, r)
                                }
                            })?;
                            let values = restored.step_batched(greedy[0])?;
                            let _ = Sampler::new(Params::greedy()).sample(values, &[])?;
                            let ttft = start.elapsed().as_secs_f64();
                            ensure!(
                                bits(values) == oracle[i].0[1],
                                "{codec} {end}: restored logits diverged"
                            );
                            eprintln!(
                                "{codec} {end}: restored TTFT round {round} {ttft:.3}s, identical logits"
                            );
                        }
                    }
                } else {
                    oracle.push((states, greedy));
                }
                if end < length {
                    sequence.truncate(end)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires real 16K/32K prefills on an idle host with a packed LES model"]
fn prefix_restore_matches_recompute_and_reports_ttft() -> Result<()> {
    use inkling_engine::Input;
    use inkling_state::{PrefixPart, PrefixStore};
    use std::time::{Duration, Instant};

    let model = std::env::var_os("INKLING_MODEL").context("set INKLING_MODEL to the .les.gguf")?;
    let directory =
        std::env::var_os("INKLING_KV_DATA").context("set INKLING_KV_DATA to the SSD directory")?;
    let directory = PathBuf::from(directory);
    let data = directory.join(format!("prefix-gate-{}", std::process::id()));
    std::fs::create_dir(&data)?;
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(data.clone());
    // SAFETY: the gate treats the supplied model file as immutable.
    let gguf = unsafe { Gguf::open(Path::new(&model))? };
    ensure!(
        gguf.get("les.moe.version").is_some(),
        "this gate requires the packed model"
    );
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let text = include_str!("../../../tests/data/m5-tide-station.txt");
    let prompt = tokenizer.encode(&text.repeat(40))?;
    ensure!(prompt.len() >= 32_769, "fixture does not fill the context");
    let [k, v] = [CacheType::Q8_0, CacheType::Q4_0];
    for round in 1..=2 {
        let mut engine = fast::Model::bind_with_cache(&gguf, 8, k, v)?;
        engine.stream_kv(StreamConfig {
            directory: directory.clone(),
            resident_rows: 2048,
        });
        let bytes = engine.kv_bytes(32_769);
        let budget = ExpertArgs {
            expert_cache_gib: Some("4".into()),
            prefetch: false,
        };
        stream_experts(&mut engine, &gguf, &budget, bytes)?;
        let mut store = PrefixStore::open(
            &data,
            round,
            [k.name(), v.name()],
            "exact-v1",
            k.row_bytes() + v.row_bytes(),
            4 << 30,
            Duration::ZERO,
        )?;
        for length in [16_384, 32_768] {
            let mut seed = engine.sequence(length + 1)?;
            seed.prefill_canonical(&[Input::Tokens(&prompt[..length])])?;
            store.save(&prompt[..length], |part, w| match part {
                PrefixPart::Extent { slot, first, rows } => seed.save_extent(slot, first, rows, w),
                PrefixPart::Hybrid { position } => seed.save_hybrid(position, w),
            })?;
            drop(seed);

            let start = Instant::now();
            let hit = store
                .longest_prefix(&prompt[..length])?
                .context("prefix cache missed")?;
            ensure!(hit.tokens == length, "wrong checkpoint position");
            let mut restored = engine.sequence(length + 1)?;
            store.restore(&hit, |part, r| match part {
                PrefixPart::Extent { slot, first, rows } => {
                    restored.load_extent(slot, first, rows, r)
                }
                PrefixPart::Hybrid { position } => restored.load_hybrid(position, r),
            })?;
            let logits = restored
                .prefill_canonical(&[Input::Tokens(&prompt[length..=length])])?
                .to_vec();
            let id = Sampler::new(Params::greedy()).sample(&logits, &[])?;
            let ttft = start.elapsed();
            drop(restored);
            let mut recompute = engine.sequence(length + 1)?;
            let expected = recompute.prefill_canonical(&[Input::Tokens(&prompt[..=length])])?;
            ensure!(
                expected
                    .iter()
                    .zip(&logits)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "restored prefix logits diverged at {length}"
            );
            eprintln!(
                "round {round} {length} restored TTFT {:.3}s, first token {id}, identical logits",
                ttft.as_secs_f64()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "prefills a real prompt twice using the packed LES model"]
fn layer_major_matches_tiled_logits() -> Result<()> {
    let path = std::env::var_os("INKLING_MODEL").context("set INKLING_MODEL to the .les.gguf")?;
    let path = Path::new(&path);
    // SAFETY: the gate treats the supplied model file as immutable.
    let gguf = unsafe { Gguf::open(path)? };
    ensure!(
        gguf.get("les.moe.version").is_some(),
        "this gate requires the packed model"
    );
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let text = include_str!("../../../tests/data/m5-tide-station.txt");
    let mut prompt = tokenizer.encode(text)?;
    ensure!(
        prompt.len() > 1031,
        "fixture does not cross the sliding window"
    );
    prompt.truncate(1031);
    let mut engine = fast::Model::bind(&gguf, 8)?;
    let budget = ExpertArgs {
        expert_cache_gib: Some("4".into()),
        prefetch: false,
    };
    let kv = engine.kv_bytes(prompt.len() + 1);
    stream_experts(&mut engine, &gguf, &budget, kv)?;
    let capture = |engine: &fast::Model<'_>| -> Result<(Vec<u32>, Vec<u32>)> {
        let mut seq = engine.sequence(prompt.len() + 1)?;
        let prefill = seq
            .prefill(&prompt, fast::TILE, None)?
            .iter()
            .map(|x| x.to_bits())
            .collect();
        let decode = seq.step(37)?.iter().map(|x| x.to_bits()).collect();
        Ok((prefill, decode))
    };
    let start = std::time::Instant::now();
    let tiled = capture(&engine)?;
    let tiled_s = start.elapsed().as_secs_f64();
    engine.set_prefill_chunk(2048)?;
    let start = std::time::Instant::now();
    ensure!(
        tiled == capture(&engine)?,
        "the layer-major schedule changed logits"
    );
    eprintln!(
        "1031 rows with one decode step: tiled {tiled_s:.3}s, layer-major {:.3}s, bit-identical",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[test]
#[ignore = "real LES quality gate for sparse decode at 16K and 32K"]
fn sparse_teacher_forced_needle_and_passkey() -> Result<()> {
    let model = std::env::var_os("INKLING_MODEL").context("set INKLING_MODEL to the .les.gguf")?;
    let directory =
        std::env::var_os("INKLING_KV_DATA").context("set INKLING_KV_DATA to the SSD directory")?;
    let directory = PathBuf::from(directory);
    // SAFETY: the gate treats the supplied model file as immutable.
    let gguf = unsafe { Gguf::open(Path::new(&model))? };
    ensure!(
        gguf.get("les.moe.version").is_some(),
        "this gate requires the packed model"
    );
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let text = include_str!("../../../tests/data/m5-tide-station.txt");
    let haystack = tokenizer.encode(&text.repeat(40))?;
    let teacher = tokenizer.encode(text)?;
    ensure!(
        haystack.len() >= 32_768 && teacher.len() >= 256,
        "fixture is too short"
    );
    let mut codecs = vec![
        CacheType::F16,
        CacheType::Q8_0,
        CacheType::F8E4M3,
        CacheType::Q4_0,
        CacheType::Int4,
    ];
    if let Ok(codec) = std::env::var("INKLING_KV_GATE_CODEC") {
        codecs = vec![codec.parse()?];
    }
    let length_filter = std::env::var("INKLING_KV_GATE_LENGTH")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?;
    ensure!(
        length_filter.is_none_or(|len| [16_384, 32_768].contains(&len)),
        "gate length must be 16384 or 32768"
    );
    let prepared = std::env::var_os("INKLING_KV_GATE_SNAPSHOT");
    ensure!(
        prepared.is_none() || (length_filter.is_some() && codecs.len() == 1),
        "a prepared snapshot requires a single explicit codec and length"
    );
    let greedy = |logits: &[f32]| Sampler::new(Params::greedy()).sample(logits, &[]);
    let mut passes = true;
    for codec in codecs {
        let mut engine = fast::Model::bind_with_cache(&gguf, 8, codec, codec)?;
        engine.stream_kv(StreamConfig {
            directory: directory.clone(),
            resident_rows: 2048,
        });
        engine.enable_sparse(fast::SparseConfig {
            bytes_per_visit: 4 << 20,
            reuse_bytes: 128 << 20,
            audit_recall: true,
        })?;
        let budget = ExpertArgs {
            expert_cache_gib: Some("4".into()),
            prefetch: false,
        };
        let kv = engine.kv_bytes(32_768 + 256);
        stream_experts(&mut engine, &gguf, &budget, kv)?;
        let chunk = std::env::var("INKLING_KV_GATE_CHUNK")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(fast::TILE);
        engine.set_prefill_chunk(chunk)?;
        for length in [16_384, 32_768]
            .into_iter()
            .filter(|len| length_filter.is_none_or(|wanted| *len == wanted))
        {
            let mut sequence = engine.sequence(length + 256)?;
            if let Some(snapshot) = &prepared {
                let file = std::fs::File::open(snapshot)?;
                sequence.load(&mut std::io::BufReader::with_capacity(1 << 20, file))?;
                ensure!(
                    sequence.position() + 1 == length,
                    "prepared snapshot has the wrong position"
                );
                sequence
                    .prefill_canonical(&[fast::Input::Tokens(&haystack[length - 1..length])])?;
                eprintln!(
                    "{codec} {length}: teacher forcing uses the independently prepared real matrix fixture"
                );
            } else {
                sequence.prefill(&haystack[..length], fast::TILE, None)?;
            }
            sequence.checkpoint();
            let mut exact = Vec::new();
            for &id in &teacher[..256] {
                exact.push(greedy(sequence.step_exact(id)?)?);
            }
            sequence.truncate(length)?;
            let mut matches = 0;
            for (&id, expected) in teacher.iter().zip(exact) {
                matches += usize::from(greedy(sequence.step(id)?)? == expected);
            }
            let stats = sequence.sparse_stats().unwrap();
            ensure!(stats.recall_total > 0, "sparse recall audit did not run");
            let recall = stats.recall_hits as f64 / stats.recall_total as f64;
            let agreement = matches as f64 / 256.;
            eprintln!(
                "{codec} {length}: teacher-forced {matches}/256, top-group recall {recall:.4}, {stats:?}"
            );
            passes &= agreement >= 0.95;
            drop(sequence);

            if std::env::var_os("INKLING_KV_GATE_TEACHER_ONLY").is_some() {
                continue;
            }
            for depth in [10, 50, 90] {
                for (answer, fact, question) in [
                    (
                        "74291",
                        "The passkey for the west lock is 74291.",
                        "What is the passkey for the west lock?",
                    ),
                    (
                        "yellow copper lantern",
                        "The keeper hides a yellow copper lantern under the blue desk.",
                        "What does the keeper hide under the blue desk?",
                    ),
                ] {
                    let mut prompt = Vec::with_capacity(length);
                    let fact = tokenizer.encode(&format!("\n\n{fact}\n\n"))?;
                    let query = tokenizer.encode(&format!("\n\nQuestion: {question}\nAnswer:"))?;
                    let position = length * depth / 100;
                    prompt.extend_from_slice(&haystack[..position]);
                    prompt.extend(fact);
                    let remaining = length - prompt.len() - query.len();
                    prompt.extend_from_slice(&haystack[position..position + remaining]);
                    prompt.extend(query);

                    let mut sequence = engine.sequence(length + 16)?;
                    let first = greedy(sequence.prefill(&prompt, fast::TILE, None)?)?;
                    sequence.checkpoint();
                    let mut exact = vec![first];
                    for _ in 0..11 {
                        exact.push(greedy(sequence.step_exact(*exact.last().unwrap())?)?);
                    }
                    sequence.truncate(length)?;
                    let mut sparse = vec![first];
                    for _ in 0..11 {
                        sparse.push(greedy(sequence.step(*sparse.last().unwrap())?)?);
                    }
                    let text = |ids: &[u32]| -> String {
                        let bytes = ids
                            .iter()
                            .filter_map(|&id| tokenizer.piece(id))
                            .flatten()
                            .copied()
                            .collect::<Vec<_>>();
                        String::from_utf8_lossy(&bytes).to_lowercase()
                    };
                    let expected = text(&exact).contains(answer);
                    let got = text(&sparse).contains(answer);
                    eprintln!(
                        "{codec} {length} depth {depth}%: exact retrieved {expected}, sparse retrieved {got}, same IDs {}",
                        exact == sparse
                    );
                    passes &= expected && got;
                }
            }
        }
    }
    ensure!(
        passes,
        "sparse missed at least one agreement or retrieval gate"
    );
    Ok(())
}
