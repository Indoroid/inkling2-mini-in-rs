; System V x86-64.
bits 64
section .text
global ink_f32_rows:function

%macro store_f32_dot 5
    vaddps zmm0, %1, %3
    vaddps zmm1, %2, %4
    vaddps zmm0, zmm0, zmm1
    vextractf32x8 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x55
    vaddss xmm0, xmm0, xmm1
    vmovss [rdx + %5 * 4], xmm0
%endmacro

; (unaligned weights, input, output, row count, width in f32s)
; Width is positive and divisible by 64. Match the four independent ggml
; decode accumulators and its butterfly reduction.
align 32
ink_f32_rows:
    test rcx, rcx
    jz .done
    shl r8, 2
    lea rsi, [rsi + r8]
    cmp rcx, 4
    jb .tail
align 32
.four:
    lea r10, [rdi + r8]
    lea r11, [r10 + r8]
    lea r9, [r11 + r8]
    %assign a 16
    %rep 16
        vxorps zmm%+a, zmm%+a, zmm%+a
        %assign a a+1
    %endrep
    mov rax, r8
    neg rax
    lea rdi, [rdi + r8]
    lea r10, [r10 + r8]
    lea r11, [r11 + r8]
    lea r9, [r9 + r8]
align 32
.block4:
    %assign j 0
    %rep 4
        vmovups zmm0, [rsi + rax + j * 64]
        %assign a 16 + j
        %assign b 20 + j
        %assign c 24 + j
        %assign d 28 + j
        vfmadd231ps zmm%+a, zmm0, [rdi + rax + j * 64]
        vfmadd231ps zmm%+b, zmm0, [r10 + rax + j * 64]
        vfmadd231ps zmm%+c, zmm0, [r11 + rax + j * 64]
        vfmadd231ps zmm%+d, zmm0, [r9 + rax + j * 64]
        %assign j j+1
    %endrep
    add rax, 256
    jnz .block4
    %assign row 0
    %rep 4
        %assign a 16 + 4 * row
        %assign b a + 1
        %assign c a + 2
        %assign d a + 3
        store_f32_dot zmm%+a, zmm%+b, zmm%+c, zmm%+d, row
        %assign row row+1
    %endrep
    mov rdi, r9
    add rdx, 16
    sub rcx, 4
    cmp rcx, 4
    jae .four
.tail:
    test rcx, rcx
    jz .finish
.next:
    %assign a 0
    %rep 4
        vxorps zmm%+a, zmm%+a, zmm%+a
        %assign a a+1
    %endrep
    add rdi, r8
    mov rax, r8
    neg rax
align 32
.block1:
    %assign j 0
    %rep 4
        vmovups zmm4, [rsi + rax + j * 64]
        vfmadd231ps zmm%+j, zmm4, [rdi + rax + j * 64]
        %assign j j+1
    %endrep
    add rax, 256
    jnz .block1
    store_f32_dot zmm0, zmm1, zmm2, zmm3, 0
    add rdx, 4
    dec rcx
    jnz .next
.finish:
    vzeroupper
.done:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
