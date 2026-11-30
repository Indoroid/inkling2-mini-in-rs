; System V x86-64, AVX-512 on Zen 4. Packed heads may be unaligned.
bits 64
default rel
section .rodata align=4
mask7:       dd 7
mask15:      dd 15
mask127:     dd 127
sign8:       dd 128
max_i32:     dd 0x7fffffff
f8_exp:      dd 120 << 23
f8_step:     dd 0x3b000000              ; 2^-9
f8_nan:      dd 0x7fc00000
f8_norm:     dd 0x3c800000              ; 2^-6
f8_max:      dd 0x43e00000              ; 448
f32_inf:     dd 0x7f800000
f8_encode_bias: dd 120 << 3
f8_even:     dd (1 << 19) - 1
f8_inv_step: dd 0x44000000              ; 512
code126:     dd 126
one:         dd 1
minus7:      dd -7
minus127:    dd -127
dot_scale:   dd 0x3db504f3              ; 1 / sqrt(128)
offset_q4:   dd 0x41080000              ; 8.5

section .text

%macro entry 1
    global %1:function
    align 16
    %1:
%endmacro

%macro f8_prepare 0
    vpbroadcastd zmm26, [mask127]
    vpbroadcastd zmm27, [mask7]
    vpbroadcastd zmm28, [sign8]
    vpbroadcastd zmm29, [f8_exp]
    vbroadcastss zmm30, [f8_step]
    vpbroadcastd zmm31, [f8_nan]
%endmacro

; Decode 16 E4M3 values. zmm12 holds output, zmm13..15 are temporary.
%macro f8_load 1
    vpmovzxbd zmm12, [%1]
    vpandd zmm13, zmm12, zmm28
    vpslld zmm13, zmm13, 24
    vpandd zmm12, zmm12, zmm26
    vpcmpd k1, zmm12, zmm27, 2
    vpcmpd k2, zmm12, zmm26, 0
    vpandd zmm14, zmm12, zmm27
    vcvtdq2ps zmm14, zmm14
    vmulps zmm14, zmm14, zmm30
    vpslld zmm15, zmm12, 20
    vpaddd zmm15, zmm15, zmm29
    vmovaps zmm15{k1}, zmm14
    vpord zmm12, zmm15, zmm13
    vmovaps zmm12{k2}, zmm31
%endmacro

; Reduce a vector in the reference F16 butterfly order (same as llama.cpp).

%macro dot_float 3
entry %1
    %if %2 == 16
        f8_prepare
    %elif %3
        cmp rsi, 4
        jb kv_dot_f16
        %assign h 0
        %rep 3
            %assign j 4
            %rep 4
                %assign q 16 + h * 4 + j - 4
                vmovups zmm%+q, [rcx + h * 512 + j * 64]
                %assign j j+1
            %endrep
            %assign h h+1
        %endrep
    %endif
.row:
    %assign a 0
    %rep 12
        vxorps zmm%+a, zmm%+a, zmm%+a
        %assign a a+1
    %endrep
    %assign j 0
    %rep 8
        %if %2 == 32
            vcvtph2ps zmm12, [rdi + j * 32]
        %else
            f8_load rdi + j * 16
        %endif
        %assign a (j % 4)
        %assign b a + 4
        %assign c a + 8
        %if %3 && j >= 4
            %assign q 16 + j - 4
            %assign t q + 4
            %assign u q + 8
            vfmadd231ps zmm%+a, zmm12, zmm%+q
            vfmadd231ps zmm%+b, zmm12, zmm%+t
            vfmadd231ps zmm%+c, zmm12, zmm%+u
        %else
            vfmadd231ps zmm%+a, zmm12, [rcx + j * 64]
            vfmadd231ps zmm%+b, zmm12, [rcx + 512 + j * 64]
            vfmadd231ps zmm%+c, zmm12, [rcx + 1024 + j * 64]
        %endif
        %assign j j+1
    %endrep
    %assign h 0
    %rep 3
        %assign a h * 4
        %assign b a+1
        %assign c a+2
        %assign d a+3
        %if %2 == 32
            vaddps zmm%+a, zmm%+a, zmm%+b
            vaddps zmm%+c, zmm%+c, zmm%+d
            vaddps zmm%+a, zmm%+a, zmm%+c
        %else
            vaddps zmm%+a, zmm%+a, zmm%+c
            vaddps zmm%+b, zmm%+b, zmm%+d
            vaddps zmm%+a, zmm%+a, zmm%+b
        %endif
        vextractf32x8 ymm14, zmm%+a, 1
        vaddps ymm13, ymm%+a, ymm14
        vextractf128 xmm14, ymm13, 1
        vaddps xmm13, xmm13, xmm14
        vmovhlps xmm14, xmm13, xmm13
        vaddps xmm13, xmm13, xmm14
        vshufps xmm14, xmm13, xmm13, 0x55
        vaddss xmm13, xmm13, xmm14
        vmovss [r8 + h * 4], xmm13
        %assign h h+1
    %endrep
    add rdi, rdx
    add r8, 12
    dec rsi
    jnz .row
    vzeroupper
    ret
%endmacro

; (packed key, row count, row stride, 3 queries, scores)
dot_float kv_dot_f16, 32, 0
dot_float kv_dot_f16_preload, 32, 1
dot_float kv_dot_e4m3, 16, 0

; Scale 3 row-major dot products and add the relative bias minus the sink.
; Arguments: products, rows, 3x16 relative coefficients, 3 sinks, farthest bias,
; biased rows, maximum, updates. The chronological prefix has no bias.
; Bias rows run backwards. Return both deltas for the scalar exponentials.
%macro online_deltas 0
    ; maxNum of the score and the previous maximum. MAXPS alone would
    ; return a NaN in its second operand even when the score is a number.
    vcmpps k2, xmm12, xmm12, 3
    vmaxps xmm13, xmm0, xmm12
    vmovaps xmm13{k2}, xmm0
    vsubps xmm10, xmm12, xmm13
    vsubps xmm11, xmm0, xmm13
    vmovups [r11]{k1}, xmm10
    vmovups [r11 + 12]{k1}, xmm11
    vmovaps xmm12, xmm13
    add r11, 24
%endmacro

entry kv_f16_deltas
    mov eax, 7
    kmovw k1, eax
    mov r10, [rsp + 8]
    mov r11, [rsp + 16]
    vmovups xmm12{k1}{z}, [r10]
    vmovups xmm2{k1}{z}, [rcx]
    vbroadcastss xmm3, [dot_scale]
    vxorps xmm4, xmm4, xmm4
    vsubps xmm5, xmm4, xmm2
    sub rsi, r9
    jz .bias
.no_bias:
    vmovups xmm0{k1}{z}, [rdi]
    vmulps xmm0, xmm0, xmm3
    vaddps xmm0, xmm0, xmm5
    online_deltas
    add rdi, 12
    dec rsi
    jnz .no_bias
.bias:
    test r9, r9
    jz .done

    ; Transpose four relative positions at a time into the three query lanes.
    %assign j 0
    %rep 4
        vmovups xmm0, [rdx + j * 16]
        vmovups xmm1, [rdx + 64 + j * 16]
        vmovups xmm5, [rdx + 128 + j * 16]
        vunpcklps xmm6, xmm0, xmm1
        vunpckhps xmm7, xmm0, xmm1
        vunpcklps xmm8, xmm5, xmm4
        vunpckhps xmm9, xmm5, xmm4
        %assign a 16 + j * 4
        %assign b a + 1
        %assign c a + 2
        %assign d a + 3
        vshufps xmm%+a, xmm6, xmm8, 0x44
        vshufps xmm%+b, xmm6, xmm8, 0xee
        vshufps xmm%+c, xmm7, xmm9, 0x44
        vshufps xmm%+d, xmm7, xmm9, 0xee
        %assign j j+1
    %endrep
.biased_row:
    vmovups xmm0{k1}{z}, [rdi]
    vmulps xmm0, xmm0, xmm3
    vxorps xmm1, xmm1, xmm1
    %assign j 0
    %rep 16
        %assign a 16 + j
        vmulps xmm5, xmm%+a, [r8 + j * 4]{1to4}
        vaddps xmm1, xmm1, xmm5
        %assign j j+1
    %endrep
    vsubps xmm1, xmm1, xmm2
    vaddps xmm0, xmm0, xmm1
    online_deltas
    add rdi, 12
    sub r8, 64
    dec r9
    jnz .biased_row
.done:
    vmovups [r10]{k1}, xmm12
    vzeroupper
    ret

; Codes for a 32-channel block. y12 is [low, high], and x13 is scratch.
%macro read_codes 3
    %if %1 == 8
        vmovdqu ymm12, [%2 + 2]
    %else
        vmovdqu xmm12, [%2 + %3]
        vpsrlw xmm13, xmm12, 4
        vpandd xmm12, xmm12, xmm22
        vpandd xmm13, xmm13, xmm22
        vinserti128 ymm12, ymm12, xmm13, 1
        %if %1 == 0
            vpxord ymm12, ymm12, ymm23
        %endif
        vpsubb ymm12, ymm12, ymm23
    %endif
%endmacro

%macro code_prepare 1
    %if %1 != 8
        mov eax, 15
        vpbroadcastb ymm22, eax
        mov eax, 8
        vpbroadcastb ymm23, eax
    %endif
%endmacro

; x15 is the shared scale for INT4. Other codecs store one scale per block.
%macro load_scale 2
    movzx eax, word [%1]
    vmovd xmm15, eax
    vcvtph2ps xmm15, xmm15
    %if %2 == 1
        vbroadcastss zmm15, xmm15
    %endif
%endmacro

%macro dot_int 3
entry %1
    code_prepare %2
.row:
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    vxorps xmm2, xmm2, xmm2
    vxorps xmm3, xmm3, xmm3
    %if %2 == 0
        load_scale rdi, 0
        lea r9, [rdi + 2]
    %else
        mov r9, rdi
    %endif
    mov r10, rcx
    lea r11, [rcx + 4 * 40]
.block:
    %if %2 != 0
        load_scale r9, 0
        read_codes %2, r9, 2
    %else
        read_codes 0, r9, 0
    %endif
    vpmovsxbw zmm12, ymm12
    %assign h 0
    %rep 3
        vpmovsxbw zmm13, [r10 + h * 160]
        vpxord zmm14, zmm14, zmm14
        vpdpwssd zmm14, zmm12, zmm13
        vextracti32x8 ymm13, zmm14, 1
        vpaddd ymm14, ymm14, ymm13
        vextracti128 xmm13, ymm14, 1
        vpaddd xmm14, xmm14, xmm13
        vpshufd xmm13, xmm14, 0x4e
        vpaddd xmm14, xmm14, xmm13
        vpshufd xmm13, xmm14, 0x55
        vpaddd xmm14, xmm14, xmm13
        vcvtdq2ps xmm14, xmm14
        vmulss xmm13, xmm15, [r10 + h * 160 + 32]
        vmulss xmm14, xmm13, xmm14
        vaddss xmm14, xmm14, xmm3
        vaddss xmm%+h, xmm%+h, xmm14
        %assign h h+1
    %endrep
    add r9, %3
    add r10, 40
    cmp r10, r11
    jb .block
    vmovss [r8], xmm0
    vmovss [r8 + 4], xmm1
    vmovss [r8 + 8], xmm2
    add rdi, rdx
    add r8, 12
    dec rsi
    jnz .row
    vzeroupper
    ret
%endmacro

; (packed key, row count, row stride, 3 arrays of QueryBlock, scores)
dot_int kv_dot_q8, 8, 34
dot_int kv_dot_q4, 4, 18
dot_int kv_dot_int4, 0, 16

%macro v_update 2
    %assign h 0
    %rep 3
        %assign f 16 + h
        %assign w 19 + h
        vmulps zmm1, zmm%+f, [%1 + h * 512]
        vfmadd231ps zmm1, zmm%+w, %2
        vmovups [%1 + h * 512], zmm1
        %assign h h+1
    %endrep
%endmacro

%macro value_page 3
entry %1
    %if %2 == 16
        f8_prepare
    %elif %2 < 16
        code_prepare %2
    %endif
.row:
    %assign h 0
    %rep 3
        %assign f 16 + h
        %assign w 19 + h
        vbroadcastss zmm%+f, [rcx + h * 4]
        vbroadcastss zmm%+w, [rcx + 12 + h * 4]
        %assign h h+1
    %endrep
    %if %2 >= 16
        %assign j 0
        %rep 8
            %if %2 == 32
                vcvtph2ps zmm12, [rdi + j * 32]
            %else
                f8_load rdi + j * 16
            %endif
            v_update r8 + j * 64, zmm12
            %assign j j+1
        %endrep
    %else
        %if %2 == 0
            load_scale rdi, 1
        %endif
        %assign j 0
        %rep 4
            %if %2 != 0
                load_scale rdi + j * %3, 1
            %endif
            read_codes %2, rdi + j * %3, 2
            vextracti128 xmm13, ymm12, 1
            vpmovsxbd zmm14, xmm12
            vpmovsxbd zmm13, xmm13
            vcvtdq2ps zmm14, zmm14
            vcvtdq2ps zmm13, zmm13
            vmulps zmm14, zmm14, zmm15
            vmulps zmm13, zmm13, zmm15
            v_update r8 + j * 128, zmm14
            v_update r8 + j * 128 + 64, zmm13
            %assign j j+1
        %endrep
    %endif
    add rdi, rdx
    add rcx, 24
    dec rsi
    jnz .row
    vzeroupper
    ret
%endmacro

; (packed value, row count, row stride, [rescale;3] + [weight;3] per row, accumulators)
value_page kv_value_f16, 32, 0

; Keep a page's three output accumulators live across every chronological update.
; The YMM variant handles two separate 64-channel halves.
%macro value_f16_registers 3
    section .text.%+%1 progbits alloc exec nowrite align=16
entry %1
    %if %3 == 64
        cmp rsi, 1
        jbe kv_value_f16
    %else
        xor eax, eax
        mov r9, rdi
        mov r10, rsi
        mov r11, rcx
    %endif
.load:
    %assign h 0
    %rep 3
        %assign j 0
        %rep 8
            %assign a h * 8 + j
            vmovups %2 %+ a, [r8 + h * 512 + j * %3]
            %assign j j+1
        %endrep
        %assign h h+1
    %endrep
.row:
    %assign h 0
    %rep 3
        %assign f 24 + h
        %assign w 27 + h
        vbroadcastss %2 %+ f, [rcx + h * 4]
        vbroadcastss %2 %+ w, [rcx + 12 + h * 4]
        %assign h h+1
    %endrep
    %assign j 0
    %rep 8
        vcvtph2ps %2 %+ 30, [rdi + j * (%3 / 2)]
        %assign h 0
        %rep 3
            %assign a h * 8 + j
            %assign f 24 + h
            %assign w 27 + h
            vmulps %2 %+ a, %2 %+ f, %2 %+ a
            vfmadd231ps %2 %+ a, %2 %+ w, %2 %+ 30
            %assign h h+1
        %endrep
        %assign j j+1
    %endrep
    add rdi, rdx
    add rcx, 24
    dec rsi
    jnz .row
    %assign h 0
    %rep 3
        %assign j 0
        %rep 8
            %assign a h * 8 + j
            vmovups [r8 + h * 512 + j * %3], %2 %+ a
            %assign j j+1
        %endrep
        %assign h h+1
    %endrep
    %if %3 == 32
        test eax, eax
        jnz .done
        mov eax, 1
        lea rdi, [r9 + 128]
        mov rsi, r10
        mov rcx, r11
        add r8, 256
        jmp .load
    %endif
.done:
    vzeroupper
    ret
%endmacro

value_f16_registers kv_value_f16_zmm, zmm, 64
value_f16_registers kv_value_f16_ymm, ymm, 32

section .text
value_page kv_value_e4m3, 16, 0
value_page kv_value_q8, 8, 34
value_page kv_value_q4, 4, 18
value_page kv_value_int4, 0, 16

; (f32 row of 1024 channels, destination)
entry kv_encode_f16
    lea rax, [rdi + 4096]
.next:
    vmovups zmm0, [rdi]
    vcvtps2ph [rsi], zmm0, 8
    add rdi, 64
    add rsi, 32
    cmp rdi, rax
    jb .next
    vzeroupper
    ret

entry kv_encode_e4m3
    vpbroadcastd zmm16, [sign8]
    vpbroadcastd zmm17, [max_i32]
    vpbroadcastd zmm18, [one]
    vpbroadcastd zmm19, [f8_even]
    vpbroadcastd zmm20, [f8_encode_bias]
    vpbroadcastd zmm21, [f8_norm]
    vbroadcastss zmm22, [f8_inv_step]
    vpbroadcastd zmm23, [f8_max]
    vpbroadcastd zmm24, [code126]
    vpbroadcastd zmm25, [f32_inf]
    vpbroadcastd zmm26, [mask127]
    lea rax, [rdi + 4096]
.next:
    vmovups zmm0, [rdi]
    vpsrld zmm1, zmm0, 24
    vpandd zmm1, zmm1, zmm16
    vpandd zmm0, zmm0, zmm17
    vpsrld zmm2, zmm0, 20
    vpandd zmm2, zmm2, zmm18
    vpaddd zmm2, zmm2, zmm19
    vpaddd zmm2, zmm2, zmm0
    vpsrld zmm2, zmm2, 20
    vpsubd zmm2, zmm2, zmm20
    vpcmpd k1, zmm0, zmm21, 1
    vmulps zmm3{k1}{z}, zmm0, zmm22
    vcvtps2dq zmm3, zmm3, {rn-sae}
    vmovdqa32 zmm2{k1}, zmm3
    vpcmpd k2, zmm0, zmm23, 5
    vmovdqa32 zmm2{k2}, zmm24
    vpord zmm2, zmm2, zmm1
    vpcmpd k3, zmm0, zmm25, 6
    vmovdqa32 zmm2{k3}, zmm26
    vpmovdb [rsi], zmm2
    add rdi, 64
    add rsi, 16
    cmp rdi, rax
    jb .next
    vzeroupper
    ret

; (32 f32 channels, code destination, inverse scale in xmm0)
%macro encode_int 2
entry %1
    vbroadcastss zmm0, xmm0
    vmulps zmm1, zmm0, [rdi]
    vmulps zmm2, zmm0, [rdi + 64]
    %if %2 == 4
        vbroadcastss zmm3, [offset_q4]
        vaddps zmm1, zmm1, zmm3
        vaddps zmm2, zmm2, zmm3
        vcvttps2dq zmm1, zmm1, {sae}
        vcvttps2dq zmm2, zmm2, {sae}
        vpxord zmm3, zmm3, zmm3
        vpbroadcastd zmm4, [mask15]
    %else
        vcvtps2dq zmm1, zmm1, {rn-sae}
        vcvtps2dq zmm2, zmm2, {rn-sae}
        %if %2 == 8
            vpbroadcastd zmm3, [minus127]
            vpbroadcastd zmm4, [mask127]
        %else
            vpbroadcastd zmm3, [minus7]
            vpbroadcastd zmm4, [mask7]
        %endif
    %endif
    vpminsd zmm1, zmm1, zmm4
    vpminsd zmm2, zmm2, zmm4
    vpmaxsd zmm1, zmm1, zmm3
    vpmaxsd zmm2, zmm2, zmm3
    %if %2 == 8
        vpmovdb [rsi], zmm1
        vpmovdb [rsi + 16], zmm2
    %else
        mov eax, 15
        vpbroadcastd zmm3, eax
        vpandd zmm1, zmm1, zmm3
        vpandd zmm2, zmm2, zmm3
        vpslld zmm2, zmm2, 4
        vpord zmm1, zmm1, zmm2
        vpmovdb [rsi], zmm1
    %endif
    vzeroupper
    ret
%endmacro

encode_int kv_encode_q8, 8
encode_int kv_encode_q4, 4
encode_int kv_encode_int4, 0

section .text

; (128 F16 minima, 128 F16 maxima, 3 F32 queries, 3 scores)
entry kv_quest_score
    vxorps zmm0, zmm0, zmm0
    vxorps zmm1, zmm1, zmm1
    vxorps zmm2, zmm2, zmm2
    vxorps zmm3, zmm3, zmm3
    %assign i 0
    %rep 8
        vcvtph2ps zmm4, [rdi + i * 32]
        vcvtph2ps zmm5, [rsi + i * 32]
        %assign h 0
        %rep 3
            vmovups zmm6, [rdx + h * 512 + i * 64]
            vcmpps k1, zmm6, zmm3, 1
            vblendmps zmm7{k1}, zmm5, zmm4
            vfmadd231ps zmm%+h, zmm6, zmm7
            %assign h h+1
        %endrep
        %assign i i+1
    %endrep
    %assign h 0
    %rep 3
        vextractf32x8 ymm4, zmm%+h, 1
        vaddps ymm4, ymm4, ymm%+h
        vextractf128 xmm5, ymm4, 1
        vaddps xmm4, xmm4, xmm5
        vmovhlps xmm5, xmm4, xmm4
        vaddps xmm4, xmm4, xmm5
        vshufps xmm5, xmm4, xmm4, 0x55
        vaddss xmm4, xmm4, xmm5
        vmovss [rcx + h * 4], xmm4
        %assign h h+1
    %endrep
    vzeroupper
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
