//! Expert routing traces for Inkling-2-Mini: binary format, visit geometry, predictors and a cache replay.
//!
//! File layout (little endian):
//! - header: `MAGIC` (8 B), u32 hidden, u32 visits per token, u32 top-k, u32 prompt tokens, u32 name length, name
//! - per token: u32 token id, then `visits` records of
//!   u8 visit, u8 physical layer, u8 loop pass, u8 state slot, u8 ids[top-k] (router rank order),
//!   f32 weights[top-k], f16 router input[hidden]
pub mod cache;
pub mod predict;

use anyhow::{Context, Result, ensure};
use half::f16;
use std::io::{Read, Write};

pub const MAGIC: &[u8; 8] = b"INKTRC01";
pub const HIDDEN: usize = 2304;
pub const VISITS: usize = 48;
pub const TOPK: usize = 8;
pub const EXPERTS: usize = 128;
pub const LAYERS: usize = 24;
const CORE_START: usize = 6;
const CORE: usize = 12;

/// Expert bytes as stored in the LES-shredded file (4 KiB-aligned stride per expert).
pub fn expert_bytes(layer: usize) -> u64 {
    if layer < 20 { 4_481_024 } else { 8_462_336 }
}

/// Visit index of a reference-forward state slot.
pub fn visit_of_slot(slot: usize) -> usize {
    match slot {
        0..18 => slot,
        18..24 => slot + 24,
        _ => slot - 6,
    }
}

pub fn layer_of_visit(v: usize) -> usize {
    match v {
        0..CORE_START => v,
        6..42 => CORE_START + (v - CORE_START) % CORE,
        _ => v - 24,
    }
}

/// Loop pass of a core visit; prelude and coda visits report 0.
pub fn pass_of_visit(v: usize) -> usize {
    if (CORE_START..42).contains(&v) {
        (v - CORE_START) / CORE
    } else {
        0
    }
}

pub fn slot_of_visit(v: usize) -> usize {
    match v {
        0..18 => v,
        18..42 => v + 6,
        _ => v - 24,
    }
}

#[derive(Clone)]
pub struct Visit {
    pub ids: [u8; TOPK],
    pub weights: [f32; TOPK],
    /// Router input (normed FFN input). Empty once a consumer has dropped it.
    pub input: Vec<f16>,
}

#[derive(Clone)]
pub struct Token {
    pub id: u32,
    pub visits: Vec<Visit>,
}

pub struct Trace {
    pub name: String,
    pub prompt_tokens: usize,
    pub tokens: Vec<Token>,
}

pub fn write_header(out: &mut impl Write, name: &str, prompt_tokens: usize) -> Result<()> {
    out.write_all(MAGIC)?;
    for x in [HIDDEN, VISITS, TOPK, prompt_tokens, name.len()] {
        out.write_all(&(x as u32).to_le_bytes())?;
    }
    out.write_all(name.as_bytes())?;
    Ok(())
}

/// Write one token from `(slot, route)` pairs, `route` = input[HIDDEN] ++ ids[TOPK] ++ weights[TOPK].
pub fn write_token(out: &mut impl Write, id: u32, routes: &[(usize, Vec<f32>)]) -> Result<()> {
    ensure!(
        routes.len() == VISITS,
        "token has {} routing records, expected {VISITS}",
        routes.len()
    );
    out.write_all(&id.to_le_bytes())?;
    for (v, (slot, route)) in routes.iter().enumerate() {
        ensure!(
            visit_of_slot(*slot) == v,
            "slot {slot} emitted at visit {v}"
        );
        ensure!(
            route.len() == HIDDEN + 2 * TOPK,
            "bad routing record length {}",
            route.len()
        );
        out.write_all(&[
            v as u8,
            layer_of_visit(v) as u8,
            pass_of_visit(v) as u8,
            *slot as u8,
        ])?;
        for &id in &route[HIDDEN..HIDDEN + TOPK] {
            ensure!(
                id >= 0. && id < EXPERTS as f32 && id.fract() == 0.,
                "bad expert id {id}"
            );
            out.write_all(&[id as u8])?;
        }
        for w in &route[HIDDEN + TOPK..] {
            out.write_all(&w.to_le_bytes())?;
        }
        for &x in &route[..HIDDEN] {
            let h = f16::from_f32(x);
            ensure!(h.is_finite(), "router input {x} overflows f16");
            out.write_all(&h.to_le_bytes())?;
        }
    }
    Ok(())
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn read(path: &std::path::Path) -> Result<Trace> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() >= 28 && &bytes[..8] == MAGIC,
        "{} is not a routing trace",
        path.display()
    );
    let dims = [u32_at(&bytes, 8), u32_at(&bytes, 12), u32_at(&bytes, 16)];
    ensure!(
        dims == [HIDDEN as u32, VISITS as u32, TOPK as u32],
        "unsupported trace geometry {dims:?}"
    );
    let prompt_tokens = u32_at(&bytes, 20) as usize;
    let name_len = u32_at(&bytes, 24) as usize;
    let name = String::from_utf8(bytes[28..28 + name_len].to_vec())?;
    let record = 4 + TOPK + 4 * TOPK + 2 * HIDDEN;
    let token = 4 + VISITS * record;
    let body = &bytes[28 + name_len..];
    ensure!(
        body.len().is_multiple_of(token),
        "{} is truncated",
        path.display()
    );
    let tokens = body
        .chunks_exact(token)
        .map(|t| {
            let visits = t[4..]
                .chunks_exact(record)
                .enumerate()
                .map(|(v, r)| {
                    ensure!(
                        r[0] as usize == v && r[1] as usize == layer_of_visit(v),
                        "bad visit header"
                    );
                    let ids = r[4..4 + TOPK].try_into().unwrap();
                    let weights = std::array::from_fn(|i| {
                        f32::from_le_bytes(r[4 + TOPK + 4 * i..][..4].try_into().unwrap())
                    });
                    let input = r[4 + 5 * TOPK..]
                        .chunks_exact(2)
                        .map(|h| f16::from_le_bytes([h[0], h[1]]))
                        .collect();
                    Ok(Visit {
                        ids,
                        weights,
                        input,
                    })
                })
                .collect::<Result<_>>()?;
            Ok(Token {
                id: u32_at(t, 0),
                visits,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Trace {
        name,
        prompt_tokens,
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry() {
        let mut slots: Vec<_> = (0..VISITS).map(slot_of_visit).collect();
        for (v, &s) in slots.iter().enumerate() {
            assert_eq!(visit_of_slot(s), v);
        }
        assert_eq!(
            (
                layer_of_visit(17),
                layer_of_visit(18),
                layer_of_visit(41),
                layer_of_visit(42)
            ),
            (17, 6, 17, 18)
        );
        assert_eq!(
            (
                pass_of_visit(18),
                pass_of_visit(41),
                slot_of_visit(18),
                slot_of_visit(41)
            ),
            (1, 2, 24, 47)
        );
        slots.sort();
        assert_eq!(slots, (0..VISITS).collect::<Vec<_>>());
    }

    #[test]
    fn round_trip() {
        let routes: Vec<_> = (0..VISITS)
            .map(|v| {
                let mut r: Vec<f32> = (0..HIDDEN).map(|i| i as f32 / 64.).collect();
                r.extend((0..TOPK).map(|i| (v + i) as f32));
                r.extend((0..TOPK).map(|i| i as f32 * 0.5));
                (slot_of_visit(v), r)
            })
            .collect();
        let mut buf = Vec::new();
        write_header(&mut buf, "t", 1).unwrap();
        write_token(&mut buf, 7, &routes).unwrap();
        let path =
            std::env::temp_dir().join(format!("inkling-trace-test-{}.trc", std::process::id()));
        std::fs::write(&path, &buf).unwrap();
        let t = read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(
            (
                t.name.as_str(),
                t.prompt_tokens,
                t.tokens.len(),
                t.tokens[0].id
            ),
            ("t", 1, 1, 7)
        );
        let v = &t.tokens[0].visits[47];
        assert_eq!(
            (v.ids[0], v.weights[3], v.input[64].to_f32()),
            (47, 1.5, 1.0)
        );
    }
}
