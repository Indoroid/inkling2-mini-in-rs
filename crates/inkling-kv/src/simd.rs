//! Zen 4 kernels. Byte loads and stores are unaligned because packed heads
//! and blocks have no alignment padding.

use crate::{
    CacheType, Head, Row,
    codec::{IQ4_VALUES, scale},
};
use std::arch::x86_64::*;

const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
const TRUNCATE: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;

pub(crate) fn store_float(ty: CacheType, src: &Row, dst: &mut [u8], cpu: bool) {
    // SAFETY: the workspace targets znver4. Each destination chunk is the
    // exact encoded width of the corresponding 16 input lanes.
    unsafe {
        let width = ty.head_bytes() / 8;
        for (input, output) in src
            .as_chunks::<16>()
            .0
            .iter()
            .zip(dst.chunks_exact_mut(width))
        {
            let x = _mm512_loadu_ps(input.as_ptr());
            let out = output.as_mut_ptr();
            match ty {
                CacheType::F32 => _mm512_storeu_si512(out.cast(), _mm512_castps_si512(x)),
                CacheType::F16 => {
                    let mut half = _mm512_cvtps_ph::<NEAREST>(x);
                    if !cpu {
                        // The generic ggml converter retains the NaN sign and
                        // always emits the canonical payload.
                        let bits = _mm512_castps_si512(x);
                        let mag = _mm512_and_si512(bits, _mm512_set1_epi32(i32::MAX));
                        let nan = _mm512_cmpgt_epi32_mask(mag, _mm512_set1_epi32(0x7f800000));
                        let signs = _mm256_and_si256(half, _mm256_set1_epi16(i16::MIN));
                        let canonical = _mm256_or_si256(signs, _mm256_set1_epi16(0x7e00));
                        half = _mm256_mask_mov_epi16(half, nan, canonical);
                    }
                    _mm256_storeu_si256(out.cast(), half);
                }
                CacheType::Bf16 => {
                    let bits = _mm512_castps_si512(x);
                    let top = _mm512_srli_epi32::<16>(bits);
                    let odd = _mm512_and_si512(top, _mm512_set1_epi32(1));
                    let round = _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff));
                    let rounded = _mm512_srli_epi32::<16>(_mm512_add_epi32(bits, round));
                    let magnitude = _mm512_and_si512(bits, _mm512_set1_epi32(i32::MAX));
                    let nan = _mm512_cmpgt_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000));
                    let rounded = _mm512_mask_or_epi32(rounded, nan, top, _mm512_set1_epi32(64));
                    _mm256_storeu_si256(out.cast(), _mm512_cvtepi32_epi16(rounded));
                }
                CacheType::F8E4M3 => {
                    _mm_storeu_si128(out.cast(), encode_fp8::<3, 7>(x, 448.0, 0x7e, 0x7f))
                }
                CacheType::F8E5M2 => {
                    _mm_storeu_si128(out.cast(), encode_fp8::<2, 15>(x, 57344.0, 0x7b, 0x7e))
                }
                _ => unreachable!(),
            }
        }
    }
}

#[inline]
unsafe fn encode_fp8<const M: u32, const BIAS: i32>(
    x: __m512,
    max: f32,
    max_code: i32,
    nan_code: i32,
) -> __m128i {
    unsafe {
        let bits = _mm512_castps_si512(x);
        let sign = _mm512_and_si512(_mm512_srli_epi32::<24>(bits), _mm512_set1_epi32(128));
        let magnitude = _mm512_and_si512(bits, _mm512_set1_epi32(i32::MAX));
        let abs = _mm512_castsi512_ps(magnitude);

        // Add half an FP8 ULP to the F32 normal bits, minus one for even ties.
        let shift = 23 - M;
        let odd = _mm512_and_si512(
            _mm512_srlv_epi32(magnitude, _mm512_set1_epi32(shift as i32)),
            _mm512_set1_epi32(1),
        );
        let rounding = _mm512_add_epi32(_mm512_set1_epi32((1 << (shift - 1)) - 1), odd);
        let rounded = _mm512_srlv_epi32(
            _mm512_add_epi32(magnitude, rounding),
            _mm512_set1_epi32(shift as i32),
        );
        let normal = _mm512_sub_epi32(rounded, _mm512_set1_epi32((127 - BIAS) << M));

        let min_normal = f32::from_bits(((128 - BIAS) as u32) << 23);
        let subnormal =
            _mm512_cmplt_epi32_mask(magnitude, _mm512_set1_epi32(min_normal.to_bits() as i32));
        let scaled =
            _mm512_maskz_mul_ps(subnormal, abs, _mm512_set1_ps((1 << M) as f32 / min_normal));
        let sub = _mm512_cvt_roundps_epi32::<NEAREST>(scaled);
        let code = _mm512_mask_mov_epi32(normal, subnormal, sub);
        let overflow = _mm512_cmpge_epi32_mask(magnitude, _mm512_set1_epi32(max.to_bits() as i32));
        let code = _mm512_mask_mov_epi32(code, overflow, _mm512_set1_epi32(max_code));
        let code = _mm512_or_si512(code, sign);
        let nan = _mm512_cmpgt_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000));
        _mm512_cvtepi32_epi8(_mm512_mask_mov_epi32(
            code,
            nan,
            _mm512_set1_epi32(nan_code),
        ))
    }
}

#[inline]
pub(crate) unsafe fn load_float(ty: CacheType, src: *const u8) -> __m512 {
    unsafe {
        match ty {
            CacheType::F32 => _mm512_castsi512_ps(_mm512_loadu_si512(src.cast())),
            CacheType::F16 => _mm512_cvtph_ps(_mm256_loadu_si256(src.cast())),
            CacheType::Bf16 => _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(src.cast()),
            ))),
            CacheType::F8E4M3 => decode_fp8::<3, 7>(src),
            CacheType::F8E5M2 => decode_fp8::<2, 15>(src),
            _ => unreachable!(),
        }
    }
}

#[inline]
unsafe fn decode_fp8<const M: u32, const BIAS: i32>(src: *const u8) -> __m512 {
    unsafe {
        let code = _mm512_cvtepu8_epi32(_mm_loadu_si128(src.cast()));
        let mag = _mm512_and_si512(code, _mm512_set1_epi32(127));
        let sign = _mm512_slli_epi32::<24>(_mm512_and_si512(code, _mm512_set1_epi32(128)));
        let mantissa = _mm512_and_si512(mag, _mm512_set1_epi32((1 << M) - 1));
        let normal = _mm512_add_epi32(
            _mm512_sllv_epi32(mag, _mm512_set1_epi32(23 - M as i32)),
            _mm512_set1_epi32((127 - BIAS) << 23),
        );
        let is_sub = _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(1 << M));
        let step = f32::from_bits(((128 - BIAS - M as i32) as u32) << 23);
        let sub = _mm512_mul_ps(_mm512_cvtepi32_ps(mantissa), _mm512_set1_ps(step));
        let bits = _mm512_or_si512(
            sign,
            _mm512_mask_mov_epi32(normal, is_sub, _mm512_castps_si512(sub)),
        );
        let non_finite = if M == 3 {
            _mm512_cmpeq_epi32_mask(mag, _mm512_set1_epi32(0x7f))
        } else {
            _mm512_cmpge_epi32_mask(mag, _mm512_set1_epi32(0x7c))
        };
        let special = if M == 3 {
            _mm512_set1_epi32(0x7fc00000)
        } else {
            let inf = _mm512_or_si512(sign, _mm512_set1_epi32(0x7f800000));
            let nan = _mm512_cmpneq_epi32_mask(mantissa, _mm512_setzero_si512());
            _mm512_mask_or_epi32(inf, nan, inf, _mm512_set1_epi32(0x400000))
        };
        _mm512_castsi512_ps(_mm512_mask_mov_epi32(bits, non_finite, special))
    }
}

pub(crate) fn abs_max(x: &[f32]) -> f32 {
    // SAFETY: all integer codec blocks contain a multiple of 16 floats.
    assert_eq!(x.len() % 16, 0);
    unsafe {
        let mut max = _mm512_setzero_ps();
        let mask = _mm512_set1_epi32(i32::MAX);
        for values in x.as_chunks::<16>().0 {
            let bits = _mm512_castps_si512(_mm512_loadu_ps(values.as_ptr()));
            max = _mm512_max_ps(max, _mm512_castsi512_ps(_mm512_and_si512(bits, mask)));
        }
        _mm512_reduce_max_ps(max)
    }
}

pub(crate) enum Rounding {
    Even,
    Away,
    Truncate,
}

pub(crate) fn quantize_32(
    x: &[f32; 32],
    inv_scale: f32,
    min: f32,
    offset: f32,
    limit: i32,
    rounding: Rounding,
) -> [u8; 32] {
    // SAFETY: two 16-lane loads and two 16-byte stores exactly fill their arrays.
    unsafe {
        let mut result = [0_u8; 32];
        for i in [0, 16] {
            let mut v = _mm512_loadu_ps(x.as_ptr().add(i));
            if min != 0.0 {
                v = _mm512_sub_ps(v, _mm512_set1_ps(min));
            }
            v = _mm512_mul_ps(v, _mm512_set1_ps(inv_scale));
            if offset != 0.0 {
                v = _mm512_add_ps(v, _mm512_set1_ps(offset));
            }
            let code = match rounding {
                Rounding::Even => _mm512_cvt_roundps_epi32::<NEAREST>(v),
                Rounding::Truncate => _mm512_cvt_roundps_epi32::<TRUNCATE>(v),
                Rounding::Away => {
                    let bits = _mm512_castps_si512(v);
                    let abs =
                        _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(i32::MAX)));
                    let base = _mm512_cvt_roundps_epi32::<TRUNCATE>(abs);
                    let fraction = _mm512_sub_ps(abs, _mm512_cvtepi32_ps(base));
                    let half = _mm512_cmple_ps_mask(_mm512_set1_ps(0.5), fraction);
                    let rounded = _mm512_mask_add_epi32(base, half, base, _mm512_set1_epi32(1));
                    let negative = _mm512_movepi32_mask(bits);
                    _mm512_mask_sub_epi32(rounded, negative, _mm512_setzero_si512(), rounded)
                }
            };
            let lo = if offset == 0.0 { -limit } else { 0 };
            let code = _mm512_max_epi32(
                _mm512_set1_epi32(lo),
                _mm512_min_epi32(code, _mm512_set1_epi32(limit)),
            );
            _mm_storeu_si128(
                result.as_mut_ptr().add(i).cast(),
                _mm512_cvtepi32_epi8(code),
            );
        }
        result
    }
}

pub(crate) fn pack_nibbles(codes: &[u8; 32], dst: &mut [u8; 16]) {
    unsafe {
        let mask = _mm_set1_epi8(15);
        let lo = _mm_and_si128(_mm_loadu_si128(codes.as_ptr().cast()), mask);
        let hi = _mm_and_si128(_mm_loadu_si128(codes.as_ptr().add(16).cast()), mask);
        _mm_storeu_si128(
            dst.as_mut_ptr().cast(),
            _mm_or_si128(lo, _mm_slli_epi16::<4>(hi)),
        );
    }
}

pub(crate) fn fifth_bits(codes: &[u8; 32]) -> u32 {
    unsafe {
        let code = _mm256_loadu_si256(codes.as_ptr().cast());
        let high = _mm256_and_si256(code, _mm256_set1_epi8(16));
        _mm256_movemask_epi8(_mm256_slli_epi16::<3>(high)) as u32
    }
}

#[inline]
pub(crate) unsafe fn unpack_codes(ty: CacheType, data: *const u8) -> __m256i {
    unsafe {
        if ty == CacheType::Q8_0 {
            return _mm256_loadu_si256(data.add(2).cast());
        }
        let header = match ty {
            CacheType::Q5_0 => 6,
            CacheType::Q5_1 => 8,
            CacheType::Q4_1 => 4,
            CacheType::Int4 => 0,
            _ => 2,
        };
        let packed = _mm_loadu_si128(data.add(header).cast());
        let mask = _mm_set1_epi8(15);
        let lo = _mm_and_si128(packed, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
        let codes = _mm256_set_m128i(hi, lo);
        match ty {
            CacheType::Q4_0 => _mm256_sub_epi8(codes, _mm256_set1_epi8(8)),
            CacheType::Q5_0 | CacheType::Q5_1 => {
                let fifth = data.add(header - 4).cast::<u32>().read_unaligned();
                let expanded = _mm256_mask_add_epi8(codes, fifth, codes, _mm256_set1_epi8(16));
                if ty == CacheType::Q5_0 {
                    _mm256_sub_epi8(expanded, _mm256_set1_epi8(16))
                } else {
                    expanded
                }
            }
            CacheType::Iq4Nl => {
                let lookup = _mm_loadu_si128(IQ4_VALUES.as_ptr().cast());
                _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lookup), codes)
            }
            CacheType::Int4 => {
                // Flip the sign bit and subtract 8 to sign-extend each nibble.
                _mm256_sub_epi8(
                    _mm256_xor_si256(codes, _mm256_set1_epi8(8)),
                    _mm256_set1_epi8(8),
                )
            }
            _ => codes,
        }
    }
}

pub(crate) fn decode(ty: CacheType, encoded: &[u8], output: &mut Head) {
    for_each_vector(ty, encoded, |i, values| unsafe {
        _mm512_storeu_ps(output.as_mut_ptr().add(i), values);
    });
}

#[inline]
pub(crate) fn for_each_vector(ty: CacheType, encoded: &[u8], mut apply: impl FnMut(usize, __m512)) {
    assert_eq!(encoded.len(), ty.head_bytes());
    // SAFETY: the checked slice holds one full head of the specified type.
    unsafe {
        let ptr = encoded.as_ptr();
        if !ty.integer() {
            let width = ty.head_bytes() / 8;
            for i in 0..8 {
                apply(i * 16, load_float(ty, ptr.add(i * width)));
            }
            return;
        }
        for i in 0..4 {
            let (block, d) = if ty == CacheType::Int4 {
                (ptr.add(2 + i * 16), scale(encoded))
            } else {
                let offset = i * ty.block_bytes();
                (ptr.add(offset), scale(&encoded[offset..]))
            };
            let codes = unpack_codes(ty, block);
            let d = _mm512_set1_ps(d);
            let lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(codes)));
            let hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(codes)));
            let mut lo = _mm512_mul_ps(lo, d);
            let mut hi = _mm512_mul_ps(hi, d);
            if ty.affine() {
                let min = _mm512_set1_ps(scale(&encoded[i * ty.block_bytes() + 2..]));
                lo = _mm512_add_ps(lo, min);
                hi = _mm512_add_ps(hi, min);
            }
            apply(i * 32, lo);
            apply(i * 32 + 16, hi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic]
    fn short_head_is_rejected_before_simd() {
        for_each_vector(CacheType::F16, &[0; 2], |_, _| unreachable!());
    }
}
