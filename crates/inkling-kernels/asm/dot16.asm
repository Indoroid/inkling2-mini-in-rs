section .text
global inkling_dot16
; SysV: rdi, rsi point to 16 floats each. Return the dot product in xmm0.
inkling_dot16:
    vmovups zmm0, [rdi]
    vmulps zmm0, zmm0, [rsi]
    vextractf32x8 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vzeroupper
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
