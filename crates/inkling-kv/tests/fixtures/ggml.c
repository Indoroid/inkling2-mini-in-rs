// Generate ggml.txt against the pinned llama.cpp build (docs/TESTING.md).
#include "ggml.h"
#include "ggml-cpu.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { channels = 1024, width = 128 };

static uint64_t hash(const void * ptr, size_t len) {
    const uint8_t * p = ptr;
    uint64_t value = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < len; ++i) {
        value = (value ^ p[i]) * UINT64_C(1099511628211);
    }
    return value;
}

static void sample(float * row, unsigned i) {
    static const uint32_t edge[] = {
        0, 0x80000000, 0x3f808000, 0x3f818000, 0x3f801000, 0x3f803000,
        0x7f800000, 0xff800000, 0x7f800001, 0xfffea321, 0x7fc12345,
        0x00008000, 0x00008001, 0x007f8000, 0x80018000, 0x00800000,
        0x33000000, 0x33000001, 0x33800000, 0x387fe000, 0x38800000,
        0x3a000000, 0x3a000001, 0xba400000, 0x3c700000, 0x3f880000,
        0x3f980000, 0x43d80000, 0x43e00000, 0xc3e10000, 0x477ff000,
    };
    uint32_t random = UINT32_C(0x12345678) + 71 * i;
    for (int j = 0; j < channels; ++j) {
        random = UINT32_C(1664525) * random + UINT32_C(1013904223);
        row[j] = ((int32_t) (random >> 8) - 8388608) * 0x1p-20f;
        if (i == 1) row[j] *= 0x1p-14f;
        if (i == 2) {
            // Equal extrema, exact ties and positive/negative constant blocks.
            static const float ties[] = {127, -127, 0.5f, -0.5f, 1.5f, -1.5f, 0, -0.0f};
            switch ((j / 32) % 4) {
                case 0: row[j] = ties[j % 8]; break;
                case 1: row[j] = -ties[j % 8]; break;
                case 2: row[j] = 0.625f; break;
                case 3: row[j] = -0.625f; break;
            }
        }
        if (i == 3) {
            const uint32_t bits = edge[j % (sizeof(edge) / sizeof(*edge))];
            memcpy(&row[j], &bits, sizeof(bits));
        }
        if (i == 4 || i == 5) row[j] = (i == 4 && j % 2 == 0) ? -0.0f : (i == 4 ? 0.0f : row[j] * 0x1p-60f);
    }
}

int main(void) {
    const enum ggml_type types[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0,
        GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL,
    };
    // Initialize ggml's CPU type traits and any runtime conversion tables.
    ggml_cpu_init();
    for (size_t t = 0; t < sizeof(types) / sizeof(*types); ++t) {
        const enum ggml_type type = types[t];
        const struct ggml_type_traits * traits = ggml_get_type_traits(type);
        const struct ggml_type_traits_cpu * cpu = ggml_get_type_traits_cpu(type);
        _Alignas(64) uint8_t packed[channels * sizeof(float)];
        const size_t len = ggml_row_size(type, channels);
        for (unsigned i = 0; i < 6; ++i) {
            if (ggml_is_quantized(type) && i == 3) continue;
            // IQ4_NL reference code reads untouched scratch for tiny blocks.
            if (type == GGML_TYPE_IQ4_NL && i >= 4) continue;
            float row[channels], decoded[channels];
            sample(row, i);
            if (traits->from_float_ref) traits->from_float_ref(row, packed, channels);
            else memcpy(packed, row, len);
            if (traits->to_float) traits->to_float(packed, decoded, channels);
            else memcpy(decoded, packed, len);
            printf("%s %u %016" PRIx64 " %016" PRIx64 "\n", traits->type_name, i,
                   hash(packed, len), hash(decoded, sizeof(decoded)));
        }
        if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_F16) {
            const unsigned fixture = type == GGML_TYPE_Q8_0 ? 2 : 3;
            float row[channels], decoded[channels];
            sample(row, fixture);
            cpu->from_float(row, packed, channels);
            traits->to_float(packed, decoded, channels);
            printf("%s_cpu %u %016" PRIx64 " %016" PRIx64 "\n",
                   traits->type_name, fixture, hash(packed, len), hash(decoded, sizeof(decoded)));
        }
        if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
            type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_IQ4_NL) {
            float row[channels], q[channels];
            _Alignas(64) uint8_t dotsrc[width * sizeof(float)];
            sample(row, 0);
            sample(q, 2);
            traits->from_float_ref(row, packed, channels);
            const struct ggml_type_traits_cpu * rhs = ggml_get_type_traits_cpu(cpu->vec_dot_type);
            for (int head = 0; head < channels / width; ++head) {
                rhs->from_float(q + head * width, dotsrc, width);
                float result;
                cpu->vec_dot(width, &result, 0, packed + head * ggml_row_size(type, width), 0, dotsrc, 0, 1);
                printf("dot %s %d %.9g\n", traits->type_name, head, result);
            }
        }
    }
}
