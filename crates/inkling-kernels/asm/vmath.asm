; SysV x86-64. In-place f32 exp and tanh, bit-identical to glibc 2.44's scalar
; expf (__expf_fma: exp2f table, double evaluation, contracted FMAs) and tanhf
; (CORE-MATH rational in double, no FMA). Eight lanes per step, evaluated in
; double with the same operation order and rounding as the scalar code, so the
; results match bit for bit; the exhaustive tests check all 2^32 inputs.
bits 64
default rel

section .rodata align=64
exp_tab:                ; __exp2f_data.tab: 2^(i/32) with the exponent bits of i removed
    dq 0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51
    dq 0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1
    dq 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d
    dq 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585
    dq 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13
    dq 0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d
    dq 0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069
    dq 0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540
exp_inv:   dq 0x40471547652b82fe    ; 0x1.71547652b82fep+5 = 32/ln 2
exp_shift: dq 0x4338000000000000    ; 0x1.8p52
exp_c0:    dq 0x3ebc6af84b912394    ; 0x1.c6af84b912394p-20
exp_c1:    dq 0x3f2ebfce50fac4f3    ; 0x1.ebfce50fac4f3p-13
exp_c2:    dq 0x3f962e42ff0c52d6    ; 0x1.62e42ff0c52d6p-6
one_d:     dq 0x3ff0000000000000
mask31:    dq 31
bit16:     dq 16
exp_hi:    dd 0x42b17217             ; 0x1.62e42ep6f: above overflows to +inf
exp_lo:    dd 0xc2cff1b4             ; -0x1.9fe368p6f: below underflows to +0
exp_lo2:   dd 0xc2ce8ecf             ; -0x1.9d1d9ep6f: below returns 0x1p-149
denorm1:   dd 0x00000001
; tanhf: tanh(x) = x P(z) / Q(z), z = x^2, coefficients in the order glibc uses them
th_k40: dq 0x3fc30877b8b72d33
th_k48: dq 0x3e12533756e546f7
th_k50: dq 0x3e9e0392b1db0018
th_k58: dq 0x3f14101377abb729
th_k60: dq 0x3f7694aa09ae9e5e
th_k68: dq 0x3fded99131b0ebea
th_k70: dq 0x3e5a6f707c5c71ab
th_k78: dq 0x3edb4e60b892578e
th_k80: dq 0x3f47cbdaca0e9fcc
th_k88: dq 0x3fa0d27ed6c95a69
th_k90: dq 0x3c9b06be534182de
th_k98: dq 0x3d6d62e5abe6ae8a
th_ka0: dq 0x3d0ca8230677aa01
th_ka8: dq 0x3dc35a8b6e2cd94c
abs32:     dd 0x7fffffff
sign32:    dd 0x80000000
one_f:     dd 0x3f800000
th_big:    dd 0x41102cb3             ; |x| above: +-1
th_small:  dd 0x39800000             ; |x| below (exponent <= 0x72): x + c x^3 via fmaf
th_tiny:   dd 0x33000000             ; |x| below (exponent <= 0x65): x - |x| x via fmaf
th_c:      dd 0xbeaaaaab             ; -0x1.555556p-2f
inf32:     dd 0x7f800000

section .text

; Mask k1 for the next min(8, rsi) lanes; rsi counts the remaining floats.
%macro lane_mask 0
    mov eax, 0xff
    cmp rsi, 8
    jae %%full
    bzhi eax, eax, esi
%%full:
    kmovb k1, eax
%endmacro

; void ink_expf(float *x, size_t n)
global ink_expf
ink_expf:
    test rsi, rsi
    jz .done
    vbroadcastsd zmm16, [exp_inv]
    vbroadcastsd zmm17, [exp_shift]
    vbroadcastsd zmm18, [exp_c0]
    vbroadcastsd zmm19, [exp_c1]
    vbroadcastsd zmm20, [exp_c2]
    vbroadcastsd zmm21, [one_d]
    vmovdqu64 zmm22, [exp_tab]
    vmovdqu64 zmm23, [exp_tab + 64]
    vmovdqu64 zmm24, [exp_tab + 128]
    vmovdqu64 zmm25, [exp_tab + 192]
    vpbroadcastq zmm26, [mask31]
    vpbroadcastq zmm27, [bit16]
    vbroadcastss ymm28, [exp_hi]
    vbroadcastss ymm29, [exp_lo]
    vbroadcastss ymm30, [exp_lo2]
    vbroadcastss ymm31, [denorm1]
.next:
    lane_mask
    vmovups ymm10{k1}{z}, [rdi]
    vcvtps2pd zmm0, ymm10                 ; xd
    vmovapd zmm1, zmm16
    vfmadd213pd zmm1, zmm0, zmm17         ; kd = xd * InvLn2N + SHIFT (one rounding)
    vsubpd zmm2, zmm1, zmm17              ; kd - SHIFT
    vmovapd zmm3, zmm16
    vfmsub213pd zmm3, zmm0, zmm2          ; r = xd * InvLn2N - kd (one rounding)
    vpandq zmm4, zmm1, zmm26              ; ki % 32
    vpsllq zmm5, zmm1, 47                 ; ki << (52 - 5)
    vmovdqa64 zmm6, zmm22
    vpermt2q zmm6, zmm4, zmm23            ; T[0..15]
    vmovdqa64 zmm7, zmm24
    vpermt2q zmm7, zmm4, zmm25            ; T[16..31]
    vptestmq k2, zmm4, zmm27
    vmovdqa64 zmm6{k2}, zmm7
    vpaddq zmm6, zmm6, zmm5               ; s
    vmovapd zmm7, zmm18
    vfmadd213pd zmm7, zmm3, zmm19         ; C0 r + C1
    vmulpd zmm8, zmm3, zmm3               ; r^2
    vmovapd zmm9, zmm20
    vfmadd213pd zmm9, zmm3, zmm21         ; C2 r + 1
    vfmadd213pd zmm7, zmm8, zmm9          ; (C0 r + C1) r^2 + (C2 r + 1)
    vmulpd zmm7, zmm7, zmm6
    vcvtpd2ps ymm7, zmm7
    ; |x| >= 88 special cases, in glibc's order of precedence.
    vcmpps k2, ymm10, ymm30, 0x11         ; x < -0x1.9d1d9ep6: 0x1p-149
    vmovaps ymm7{k2}, ymm31
    vcmpps k2, ymm10, ymm29, 0x11         ; x < -0x1.9fe368p6 or -inf: +0
    vxorps ymm11, ymm11, ymm11
    vmovaps ymm7{k2}, ymm11
    vcmpps k2, ymm10, ymm28, 0x1e         ; x > 0x1.62e42ep6 or +inf: +inf
    vbroadcastss ymm7{k2}, [inf32]
    vcmpps k2, ymm10, ymm10, 3            ; NaN: x + x
    vaddps ymm7{k2}, ymm10, ymm10
    vmovups [rdi]{k1}, ymm7
    add rdi, 32
    sub rsi, 8
    ja .next
.done:
    vzeroupper
    ret

; void ink_tanhf(float *x, size_t n)
global ink_tanhf
ink_tanhf:
    test rsi, rsi
    jz .done
    vbroadcastsd zmm16, [th_k40]
    vbroadcastsd zmm17, [th_k48]
    vbroadcastsd zmm18, [th_k50]
    vbroadcastsd zmm19, [th_k58]
    vbroadcastsd zmm20, [th_k60]
    vbroadcastsd zmm21, [th_k68]
    vbroadcastsd zmm22, [th_k70]
    vbroadcastsd zmm23, [th_k78]
    vbroadcastsd zmm24, [th_k80]
    vbroadcastsd zmm25, [th_k88]
    vbroadcastsd zmm26, [th_k90]
    vbroadcastsd zmm27, [th_k98]
    vbroadcastsd zmm28, [th_ka0]
    vbroadcastsd zmm29, [th_ka8]
    vbroadcastsd zmm30, [one_d]
.next:
    lane_mask
    vmovups ymm10{k1}{z}, [rdi]
    vcvtps2pd zmm1, ymm10                 ; x
    vmulpd zmm4, zmm1, zmm1               ; z
    vmulpd zmm5, zmm4, zmm19
    vaddpd zmm5, zmm5, zmm20              ; K58 z + K60
    vmulpd zmm8, zmm4, zmm4               ; z^2
    vmulpd zmm2, zmm4, zmm16
    vmulpd zmm3, zmm4, zmm21
    vmulpd zmm0, zmm4, zmm17
    vaddpd zmm0, zmm0, zmm18              ; K48 z + K50
    vmulpd zmm5, zmm5, zmm8
    vmulpd zmm6, zmm8, zmm8               ; z^4
    vaddpd zmm2, zmm2, zmm30              ; K40 z + 1
    vaddpd zmm3, zmm3, zmm30              ; K68 z + 1
    vmulpd zmm7, zmm4, zmm22
    vaddpd zmm5, zmm5, zmm2
    vmulpd zmm2, zmm4, zmm24
    vaddpd zmm7, zmm7, zmm23              ; K70 z + K78
    vaddpd zmm2, zmm2, zmm25              ; K80 z + K88
    vmulpd zmm2, zmm2, zmm8
    vaddpd zmm2, zmm2, zmm3
    vmulpd zmm3, zmm4, zmm26
    vaddpd zmm3, zmm3, zmm27              ; K90 z + K98
    vmulpd zmm4, zmm4, zmm28
    vaddpd zmm4, zmm4, zmm29              ; Ka0 z + Ka8
    vmulpd zmm3, zmm3, zmm8
    vmulpd zmm4, zmm4, zmm8
    vaddpd zmm0, zmm0, zmm3
    vaddpd zmm4, zmm4, zmm7
    vmulpd zmm0, zmm0, zmm6
    vmulpd zmm4, zmm4, zmm6
    vaddpd zmm0, zmm0, zmm5               ; numerator / x
    vaddpd zmm4, zmm4, zmm2               ; denominator
    vmulpd zmm0, zmm0, zmm1
    vdivpd zmm0, zmm0, zmm4
    vcvtpd2ps ymm7, zmm0
    ; Small |x|: fmaf((x * x) * c, x, x).
    vpbroadcastd ymm11, [abs32]
    vpandd ymm11, ymm10, ymm11            ; |x| bits
    vpbroadcastd ymm12, [th_small]
    vpcmpud k2, ymm11, ymm12, 1
    vmulps ymm13, ymm10, ymm10
    vmulps ymm13, ymm13, [th_c]{1to8}
    vfmadd213ps ymm13, ymm10, ymm10
    vmovaps ymm7{k2}, ymm13
    ; Tiny |x|: fmaf(|x|, -x, x); zero keeps its sign.
    vpbroadcastd ymm12, [th_tiny]
    vpcmpud k2, ymm11, ymm12, 1
    vmovaps ymm13, ymm10
    vfnmadd231ps ymm13, ymm11, ymm10
    vmovaps ymm7{k2}, ymm13
    vptestnmd k2, ymm11, ymm11
    vmovaps ymm7{k2}, ymm10
    ; Large |x| and infinities: +-1.
    vpbroadcastd ymm12, [th_big]
    vpcmpud k2, ymm11, ymm12, 6
    vpbroadcastd ymm13, [sign32]
    vpandd ymm13, ymm10, ymm13
    vpord ymm13, ymm13, [one_f]{1to8}
    vmovaps ymm7{k2}, ymm13
    ; NaN: x + x.
    vcmpps k2, ymm10, ymm10, 3
    vaddps ymm7{k2}, ymm10, ymm10
    vmovups [rdi]{k1}, ymm7
    add rdi, 32
    sub rsi, 8
    ja .next
.done:
    vzeroupper
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
