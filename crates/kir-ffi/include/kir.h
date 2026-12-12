#ifndef NATIVE_KIR_H
#define NATIVE_KIR_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Experimental, synchronous, same-thread API. Zero signals an error.
   Build a map, compile once and reuse it with different arrays. */
typedef uint64_t kir_map;
enum { KIR_CPU = 0, KIR_G13_SIM = 1 };
enum { KIR_X = 1, KIR_Y = 2, KIR_ALPHA = 3 };
enum { KIR_ADD = 1, KIR_MUL = 2, KIR_FMA = 3 };
kir_map kir_map_new(uint32_t target);
uint32_t kir_map_op(kir_map map, uint32_t op, uint32_t a, uint32_t b, uint32_t c);
uint32_t kir_map_compile(kir_map map, uint32_t result);
/* x and y must each hold n initialized floats. y receives the result. */
uint32_t kir_map_run(kir_map map, uint32_t n, float alpha, const float *x, float *y);
void kir_map_free(kir_map map);
#ifdef __cplusplus
}
#endif
#endif
