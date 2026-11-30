; SysV x86-64. Q8 activations have 3072 signed bytes followed by 96 f32
; block scales. Each FMA lane represents four adjacent integer products.
bits 64
default rel
; Give each entry point its own ELF section so production links can drop
; comparison-only kernels while the test harness still links them.

%define SCALES 3072

; Multiply unsigned |w| by signed x with the sign of w applied to x.
; Activation quantization excludes -128, so negation is exact even when
; a stored Q8 weight is -128.
%macro reduce8 2
    vextractf32x4 xmm30, %2, 1
    vaddps %1, %1, xmm30
    vshufps xmm30, %1, %1, 0xee
    vaddps %1, %1, xmm30
    vshufps xmm30, %1, %1, 0x55
    vaddss %1, %1, xmm30
%endmacro

%macro q8_scale 2
    vmovd %1, dword [%2]
    vcvtph2ps %1, %1
%endmacro

%macro q8_row 2
    vmovdqu8 ymm1, [%2 + 2]
    vpsignb ymm7, ymm0, ymm1
    vpabsb ymm1, ymm1
    vpxord ymm2, ymm2, ymm2
    vpdpbusd ymm2, ymm1, ymm7
    vcvtdq2ps ymm2, ymm2
    q8_scale xmm3, %2
    vbroadcastss ymm3, xmm3
    vmulps ymm3, ymm3, ymm4
    vfmadd231ps %1, ymm2, ymm3
    add %2, 34
%endmacro

%macro q8_pair 3
    vmovdqu8 ymm1, [%2 + 2]
    vinserti64x4 zmm1, zmm1, [%3 + 2], 1
    vpmovb2m k1, zmm1
    vmovdqu8 zmm2, zmm0
    vmovdqu8 zmm2{k1}, zmm5
    vpabsb zmm1, zmm1
    vpxord zmm3, zmm3, zmm3
    vpdpbusd zmm3, zmm1, zmm2
    vcvtdq2ps zmm3, zmm3
    q8_scale xmm2, %2
    q8_scale xmm6, %3
    vbroadcastss ymm2, xmm2
    vbroadcastss ymm6, xmm6
    vinsertf32x8 zmm2, zmm2, ymm6, 1
    vmulps zmm2, zmm2, zmm4
    vfmadd231ps %1, zmm3, zmm2
    add %2, 34
    add %3, 34
%endmacro

; GEMV arguments: weights, activation, output, row count, input width.
; The main loop shares each activation load across four rows. The last
; one to three rows use the single-row iteration without reading past the range.
%macro q8_gemv 4
section .text.%+%1 progbits alloc exec nowrite align=32
global %1:function
align 32
%1:
    test rcx, rcx
    jz .done
    push rbx
    push r12
    shr r8, 3
    mov r9, r8
    shr r9, 2
    imul r9, 34
%if %4 == 1
    jmp .tail
%endif
align 32
.groups:
    cmp rcx, 4
    jb .tail
    lea r10, [rdi + r9]
    lea r11, [r10 + r9]
    lea rbx, [r11 + r9]
    lea r12, [rbx + r9]
    xor eax, eax
    vpxord zmm16, zmm16, zmm16
    vpxord zmm17, zmm17, zmm17
    vpxord zmm18, zmm18, zmm18
    vpxord zmm19, zmm19, zmm19
align 32
.loop4:
%if %3
    prefetcht0 [rdi + %3]
    prefetcht0 [r10 + %3]
    prefetcht0 [r11 + %3]
    prefetcht0 [rbx + %3]
%endif
    vmovdqu8 ymm0, [rsi + rax*8]
    vbroadcastss ymm4, [rsi + SCALES + rax]
%if %2 == 512
    vinserti64x4 zmm0, zmm0, ymm0, 1
    vinsertf32x8 zmm4, zmm4, ymm4, 1
    vpxord zmm5, zmm5, zmm5
    vpsubb zmm5, zmm5, zmm0
    q8_pair zmm16, rdi, r10
    q8_pair zmm18, r11, rbx
%else
    q8_row ymm16, rdi
    q8_row ymm17, r10
    q8_row ymm18, r11
    q8_row ymm19, rbx
%endif
    add rax, 4
    cmp rax, r8
    jb .loop4
%if %2 == 512
    vextracti64x4 ymm17, zmm16, 1
    vextracti64x4 ymm19, zmm18, 1
%endif
    reduce8 xmm16, ymm16
    reduce8 xmm17, ymm17
    reduce8 xmm18, ymm18
    reduce8 xmm19, ymm19
    vmovss [rdx], xmm16
    vmovss [rdx + 4], xmm17
    vmovss [rdx + 8], xmm18
    vmovss [rdx + 12], xmm19
    mov rdi, r12
    add rdx, 16
    sub rcx, 4
    jmp .groups
.tail:
    test rcx, rcx
    jz .finish
    xor eax, eax
    vpxord ymm16, ymm16, ymm16
align 32
.loop1:
%if %3
    prefetcht0 [rdi + %3]
%endif
    vmovdqu8 ymm0, [rsi + rax*8]
    vbroadcastss ymm4, [rsi + SCALES + rax]
    q8_row ymm16, rdi
    add rax, 4
    cmp rax, r8
    jb .loop1
    reduce8 xmm16, ymm16
    vmovss [rdx], xmm16
    add rdx, 4
    dec rcx
    jmp .tail
.finish:
    pop r12
    pop rbx
    vzeroupper
.done:
    ret
%endmacro

q8_gemv ink_q8_y, 256, 0, 4
q8_gemv ink_q8_yp, 256, 256, 4
q8_gemv ink_q8_yp512, 256, 512, 4
q8_gemv ink_q8_z, 512, 0, 4
q8_gemv ink_q8_zp, 512, 256, 4
q8_gemv ink_q8_single, 256, 0, 1

; NVFP4 has two 32-activation halves per packed weight block, with
; UE4M3 scales for consecutive groups of 16. The LUT returns doubled E2M1.
%macro nv_unpack_y 2
    vbroadcasti128 ymm5, [%2]
    vpermb ymm5, ymm28, ymm5
    vpsrlw ymm6, ymm5, 4
    vpblendmb ymm5{k2}, ymm5, ymm6
    vpandd ymm5, ymm5, ymm29
    vpshufb %1, ymm27, ymm5
%endmacro

%macro nv_unpack_shift 2
    ; Two copies of each 8-byte group. VPMULTISHIFT picks the low and high
    ; nibble streams. VPERMB ignores the remaining bits with the repeated LUT.
    vmovdqu xmm5, [%2]
    vpermq ymm5, ymm5, 0x50
    vpmultishiftqb ymm5, ymm28, ymm5
    vpermb %1, ymm5, ymm27
%endmacro

%macro nv_scale_gather 1
    vpmovzxbd xmm5, dword [%1]
    kxnorw k1, k1, k1
    vpgatherdd xmm25{k1}, [r9 + xmm5*4]
%endmacro

; Normal scale bits = ((119 + exponent) << 23) | (mantissa << 20).
; The eight subnormals use a register lookup. Code 127 represents zero.
%macro nv_scale_decode 1
    vpmovzxbd xmm5, dword [%1]
    vpandd xmm6, xmm5, [scale_code_mask]{1to4}
    vpcmpud k1, xmm6, [scale_first_normal]{1to4}, 1
    vpermd ymm25, ymm6, ymm15
    vpslld xmm6, xmm6, 20
    vpaddd xmm6, xmm6, [scale_base]{1to4}
    vmovdqa32 xmm6{k1}, xmm25
    vpcmpud k1, xmm5, [scale_code_mask]{1to4}, 0
    vmovdqa32 xmm25, xmm6
    vpxord xmm25{k1}, xmm25, xmm25
%endmacro

%macro nv_constants 0-1 0
    lea r9, [ue4m3]
    vmovdqa32 zmm27, [fp4]
%if %1
    vmovdqa32 ymm28, [nibble_shifts]
%else
    vmovdqa32 zmm28, [nibbles]
%endif
    vpbroadcastd zmm29, [nibble_mask]
    vmovdqa32 ymm22, [first_scales]
    vmovdqa32 ymm23, [second_scales]
    vmovdqa32 zmm24, [all_scales]
    vmovdqa32 ymm15, [ue4m3]
    mov eax, 0xff00ff00
    kmovd k2, eax
    mov rax, 0xff00ff00ff00ff00
    kmovq k3, rax
%endmacro

%macro nv_input_y 1
    vmovdqu8 ymm0, [%1 + rax*8]
    vmovdqu8 ymm1, [%1 + rax*8 + 32]
    vbroadcastss ymm12, [%1 + SCALES + rax]
    vbroadcastss ymm13, [%1 + SCALES + rax + 4]
%endmacro

%macro nv_accumulate_y 1
    vpsignb ymm7, ymm0, ymm8
    vpxord ymm2, ymm2, ymm2
    vpdpbusd ymm2, ymm10, ymm7
    vcvtdq2ps ymm2, ymm2
    vmulps ymm3, ymm26, ymm12
    vfmadd231ps %1, ymm2, ymm3
    vpsignb ymm7, ymm1, ymm9
    vpxord ymm2, ymm2, ymm2
    vpdpbusd ymm2, ymm11, ymm7
    vcvtdq2ps ymm2, ymm2
    vmulps ymm3, ymm21, ymm13
    vfmadd231ps %1, ymm2, ymm3
%endmacro

%macro nv_accumulate_z 2
    vmovdqu8 zmm0, [%2 + rax*8]
    vbroadcastss ymm4, [%2 + SCALES + rax]
    vbroadcastss ymm6, [%2 + SCALES + rax + 4]
    vinsertf32x8 zmm4, zmm4, ymm6, 1
    vpmovb2m k1, zmm20
    vpxord zmm2, zmm2, zmm2
    vpsubb zmm2, zmm2, zmm0
    vmovdqu8 zmm0{k1}, zmm2
    vpabsb zmm2, zmm20
    vpxord zmm3, zmm3, zmm3
    vpdpbusd zmm3, zmm2, zmm0
    vcvtdq2ps zmm3, zmm3
    vmulps zmm4, zmm4, zmm26
    vextractf32x8 ymm5, zmm3, 1
    vextractf32x8 ymm6, zmm4, 1
    vfmadd231ps %1, ymm3, ymm4
    vfmadd231ps %1, ymm5, ymm6
%endmacro

%macro nv_prepare 3-4 0
%if %3
    nv_scale_decode %2
%else
    nv_scale_gather %2
%endif
%if %1 == 512
    vmovdqu8 ymm5, [%2 + 4]
    vpermb zmm5, zmm28, zmm5
    vpsrlw zmm6, zmm5, 4
    vpblendmb zmm5{k3}, zmm5, zmm6
    vpandd zmm5, zmm5, zmm29
    vpshufb zmm20, zmm27, zmm5
    vpermd zmm26, zmm24, zmm25
%else
    %if %4
        nv_unpack_shift ymm8, %2 + 4
        nv_unpack_shift ymm9, %2 + 20
    %else
        nv_unpack_y ymm8, %2 + 4
        nv_unpack_y ymm9, %2 + 20
    %endif
    vpabsb ymm10, ymm8
    vpabsb ymm11, ymm9
    vpermd ymm26, ymm22, ymm25
    vpermd ymm21, ymm23, ymm25
%endif
%endmacro

%macro nv_gemv 5
section .text.%+%1 progbits alloc exec nowrite align=32
global %1:function
align 32
%1:
    test rcx, rcx
    jz .done
    shr r8, 3
    nv_constants
%if %4 > 1
    push rbx
    push r12
    mov r10, r8
    shr r10, 3
    imul r10, 36
.groups:
    cmp rcx, %4
    jb .tail
    lea r11, [rdi + r10]
%if %4 == 4
    lea rbx, [r11 + r10]
    lea r12, [rbx + r10]
%endif
    group_zero
align 32
.loop_group:
%if %3
    prefetcht0 [rdi + %3]
    prefetcht0 [r11 + %3]
%if %4 == 4
    prefetcht0 [rbx + %3]
    prefetcht0 [r12 + %3]
%endif
%endif
    nv_input_y rsi
    nv_prepare 256, rdi, %5
    nv_accumulate_y ymm16
    nv_prepare 256, r11, %5
    nv_accumulate_y ymm17
%if %4 == 4
    nv_prepare 256, rbx, %5
    nv_accumulate_y ymm18
    nv_prepare 256, r12, %5
    nv_accumulate_y ymm19
    add rbx, 36
    add r12, 36
%endif
    add rdi, 36
    add r11, 36
    add rax, 8
    cmp rax, r8
    jb .loop_group
    reduce8 xmm16, ymm16
    reduce8 xmm17, ymm17
    vmovss [rdx], xmm16
    vmovss [rdx + 4], xmm17
%if %4 == 4
    reduce8 xmm18, ymm18
    reduce8 xmm19, ymm19
    vmovss [rdx + 8], xmm18
    vmovss [rdx + 12], xmm19
    mov rdi, r12
%else
    mov rdi, r11
%endif
    sub rcx, %4
    add rdx, 4 * %4
    jmp .groups
.tail:
    pop r12
    pop rbx
    test rcx, rcx
    jz .finish
%endif
.row:
    xor eax, eax
    vpxord ymm16, ymm16, ymm16
align 32
.loop:
%if %3
    prefetcht0 [rdi + %3]
%endif
    nv_prepare %2, rdi, %5
%if %2 == 512
    nv_accumulate_z ymm16, rsi
%else
    nv_input_y rsi
    nv_accumulate_y ymm16
%endif
    add rdi, 36
    add rax, 8
    cmp rax, r8
    jb .loop
    reduce8 xmm16, ymm16
    vmovss [rdx], xmm16
    add rdx, 4
    dec rcx
    jnz .row
.finish:
    vzeroupper
.done:
    ret
%endmacro

; GEMM arguments: weights, four activation pointers, four output
; pointers, row count, input width. Each loaded weight block updates
; four independent token accumulators before advancing the weight pointer.
%macro group_prologue 1
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r10, [rsi]
    mov r11, [rsi + 8]
%if %1 >= 3
    mov r12, [rsi + 16]
%endif
%if %1 == 4
    mov r13, [rsi + 24]
%endif
    mov rbx, [rdx]
    mov rsi, [rdx + 8]
%if %1 >= 3
    mov r14, [rdx + 16]
%endif
%if %1 == 4
    mov r15, [rdx + 24]
%endif
    shr r8, 3
%endmacro

%macro group_zero 0
    xor eax, eax
    vpxord ymm16, ymm16, ymm16
    vpxord ymm17, ymm17, ymm17
    vpxord ymm18, ymm18, ymm18
    vpxord ymm19, ymm19, ymm19
%endmacro

%macro group_store 1
    reduce8 xmm16, ymm16
    reduce8 xmm17, ymm17
    vmovss [rbx], xmm16
    vmovss [rsi], xmm17
    add rbx, 4
    add rsi, 4
%if %1 >= 3
    reduce8 xmm18, ymm18
    vmovss [r14], xmm18
    add r14, 4
%endif
%if %1 == 4
    reduce8 xmm19, ymm19
    vmovss [r15], xmm19
    add r15, 4
%endif
%endmacro

%macro group_epilogue 0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    vzeroupper
%endmacro

%macro q8_group_y_token 2
    vmovdqu8 ymm0, [%2 + rax*8]
    vpsignb ymm4, ymm0, ymm1
    vbroadcastss ymm5, [%2 + SCALES + rax]
    vpxord ymm2, ymm2, ymm2
    vpdpbusd ymm2, ymm31, ymm4
    vcvtdq2ps ymm2, ymm2
    vmulps ymm5, ymm3, ymm5
    vfmadd231ps %1, ymm2, ymm5
%endmacro

%macro q8_group_z_tokens 3
    vmovdqu8 ymm0, [%2 + rax*8]
    vinserti64x4 zmm0, zmm0, [%3 + rax*8], 1
    vbroadcastss ymm4, [%2 + SCALES + rax]
    vbroadcastss ymm6, [%3 + SCALES + rax]
    vinsertf32x8 zmm4, zmm4, ymm6, 1
    vpxord zmm2, zmm2, zmm2
    vpsubb zmm2, zmm2, zmm0
    vmovdqu8 zmm0{k1}, zmm2
    vpxord zmm2, zmm2, zmm2
    vpdpbusd zmm2, zmm31, zmm0
    vcvtdq2ps zmm2, zmm2
    vmulps zmm4, zmm3, zmm4
    vfmadd231ps %1, zmm2, zmm4
%endmacro

%macro q8_group 4
section .text.%+%1 progbits alloc exec nowrite align=32
global %1:function
align 32
%1:
    test rcx, rcx
    jz .done
    group_prologue %4
.row:
    group_zero
align 32
.loop:
%if %3
    prefetcht0 [rdi + %3]
%endif
    vmovdqu8 ymm1, [rdi + 2]
    q8_scale xmm3, rdi
%if %2 == 512
    vbroadcastss zmm3, xmm3
    vinserti64x4 zmm1, zmm1, ymm1, 1
    vpmovb2m k1, zmm1
    vpabsb zmm31, zmm1
    q8_group_z_tokens zmm16, r10, r11
    q8_group_z_tokens zmm18, r12, r13
%else
    vbroadcastss ymm3, xmm3
    vpabsb ymm31, ymm1
    q8_group_y_token ymm16, r10
    q8_group_y_token ymm17, r11
%if %4 >= 3
    q8_group_y_token ymm18, r12
%endif
%if %4 == 4
    q8_group_y_token ymm19, r13
%endif
%endif
    add rdi, 34
    add rax, 4
    cmp rax, r8
    jb .loop
%if %2 == 512
    vextracti64x4 ymm17, zmm16, 1
    vextracti64x4 ymm19, zmm18, 1
%endif
    group_store %4
    dec rcx
    jnz .row
    group_epilogue
.done:
    ret
%endmacro

q8_group ink_q8_group_y, 256, 0, 4
q8_group ink_q8_group_yp, 256, 256, 4
q8_group ink_q8_group_z, 512, 0, 4
q8_group ink_q8_group_zp, 512, 256, 4
q8_group ink_q8_group_y2, 256, 0, 2
q8_group ink_q8_group_y3, 256, 0, 3

%macro nv_group 5-6 0
section .text.%+%1 progbits alloc exec nowrite align=32
global %1:function
align 32
%1:
    test rcx, rcx
    jz .done
    group_prologue %4
    nv_constants %6
.row:
    group_zero
align 32
.loop:
%if %3
    prefetcht0 [rdi + %3]
%endif
    nv_prepare %2, rdi, %5, %6
%if %2 == 512
    nv_accumulate_z ymm16, r10
    nv_accumulate_z ymm17, r11
    nv_accumulate_z ymm18, r12
    nv_accumulate_z ymm19, r13
%else
    nv_input_y r10
    nv_accumulate_y ymm16
    nv_input_y r11
    nv_accumulate_y ymm17
%if %4 >= 3
    nv_input_y r12
    nv_accumulate_y ymm18
%endif
%if %4 == 4
    nv_input_y r13
    nv_accumulate_y ymm19
%endif
%endif
    add rdi, 36
    add rax, 8
    cmp rax, r8
    jb .loop
    group_store %4
    dec rcx
    jnz .row
    group_epilogue
.done:
    ret
%endmacro

nv_group ink_nv_group_y, 256, 0, 4, 0
nv_group ink_nv_group_yp, 256, 256, 4, 0
nv_group ink_nv_group_z, 512, 0, 4, 0
nv_group ink_nv_group_zp, 512, 256, 4, 0
nv_group ink_nv_group_yd, 256, 0, 4, 1
nv_group ink_nv_group_ydp, 256, 256, 4, 1
nv_group ink_nv_group_shift, 256, 0, 4, 1, 1
nv_group ink_nv_group_y2, 256, 0, 2, 1
nv_group ink_nv_group_y3, 256, 0, 3, 1

nv_gemv ink_nv_y, 256, 0, 1, 0
nv_gemv ink_nv_yp, 256, 256, 1, 0
nv_gemv ink_nv_z, 512, 0, 1, 0
nv_gemv ink_nv_zp, 512, 256, 1, 0
nv_gemv ink_nv_yd, 256, 0, 1, 1
nv_gemv ink_nv_y2, 256, 0, 2, 1
nv_gemv ink_nv_y4, 256, 0, 4, 1
nv_gemv ink_nv_y4p, 256, 256, 4, 1
nv_gemv ink_nv_y4p512, 256, 512, 4, 1

; Arguments: weights, input pointers, output pointers, rows, width,
; tokens. Keep the weight range fixed while walking register panels.
%macro batch_rows 5
section .text.%+%1 progbits alloc exec nowrite align=32
global %1:function
align 32
%1:
    cmp r9, 1
    je .gemv
    test r9, r9
    jz .done
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov rbx, r9
    mov rbp, r8
    mov r12, rcx
    mov r13, rdi
    mov r14, rsi
    mov r15, rdx
.panel:
    mov rdi, r13
    mov rsi, r14
    mov rdx, r15
    mov rcx, r12
    mov r8, rbp
    cmp rbx, 4
    jb .tail
    call %5
    sub rbx, 4
    jz .finish
    add r14, 32
    add r15, 32
    jmp .panel
.tail:
    cmp rbx, 2
    jb .tail1
    je .tail2
    call %4
    jmp .finish
.tail2:
    call %3
    jmp .finish
.tail1:
    mov rsi, [rsi]
    mov rdx, [rdx]
    call %2
.finish:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.done:
    ret
.gemv:
    mov rsi, [rsi]
    mov rdx, [rdx]
    jmp %2
%endmacro

batch_rows ink_q8_batch_rows, ink_q8_yp, ink_q8_group_y2, ink_q8_group_y3, ink_q8_group_y
batch_rows ink_nv_batch_rows, ink_nv_y, ink_nv_group_y2, ink_nv_group_y3, ink_nv_group_shift

section .rodata align=64
align 64
fp4: times 4 db 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
nibbles: db 0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7
         db 8,9,10,11,12,13,14,15, 8,9,10,11,12,13,14,15
         db 16,17,18,19,20,21,22,23, 16,17,18,19,20,21,22,23
         db 24,25,26,27,28,29,30,31, 24,25,26,27,28,29,30,31
all_scales: dd 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3
first_scales: dd 0,0,0,0, 1,1,1,1
second_scales: dd 2,2,2,2, 3,3,3,3
nibble_mask: dd 0x0f0f0f0f
scale_code_mask: dd 127
scale_first_normal: dd 8
scale_base: dd 119 << 23
align 64
ue4m3:
%assign code 0
%rep 256
    %assign e ((code >> 3) & 15)
    %assign m (code & 7)
    %if code == 127 || (e == 0 && m == 0)
        dd 0
    %elif e != 0
        dd ((119 + e) << 23) | (m << 20)
    %elif m < 2
        dd 117 << 23
    %elif m < 4
        dd (118 << 23) | ((m - 2) << 22)
    %else
        dd (119 << 23) | ((m - 4) << 21)
    %endif
    %assign code code+1
%endrep

align 32
nibble_shifts: times 2 db 0,8,16,24,32,40,48,56, 4,12,20,28,36,44,52,60

section .note.GNU-stack noalloc noexec nowrite progbits
