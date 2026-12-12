#include "kir.h"
#include <assert.h>

int main(void) {
    kir_map k = kir_map_new(KIR_G13_SIM);
    assert(k);
    uint32_t result = kir_map_op(k, KIR_FMA, KIR_ALPHA, KIR_X, KIR_Y);
    assert(result && kir_map_compile(k, result));
    float x[] = {1, 2, 3}, y[] = {1, 1, 1};
    assert(kir_map_run(k, 3, 2, x, y));
    assert(y[0] == 3 && y[1] == 5 && y[2] == 7);
    kir_map_free(k);
    assert(!kir_map_run(k, 3, 2, x, y));
}
