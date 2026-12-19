#define __host__
#define __device__
#include "../kernels/king_targets.cuh"
#include <cassert>

int main() {
    constexpr int k = 40 * 1629;
    float result[3];
    int rows[] = {k + 1548 + 40, k + 1548, k + 1, k + 79, k + 82,
                  k + 1224 + 9, k + 171 + 38, k + 90 + 41, 73305};
    assert(king_targets::compute(rows, 9, result));
    assert(result[0] == 1.0F / 8);
    assert(result[1] == 6.0F / 8);
    assert(result[2] == 11.0F / 54);
    int rook[] = {k + 1548 + 40, k + 1305 + 36};
    assert(king_targets::compute(rook, 2, result));
    assert(result[0] == 2.0F / 8);
    assert(result[1] == 6.0F / 8);
}
