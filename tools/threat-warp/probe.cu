// Standalone Full Threat benchmark. Table order and reference come from the Rust test.
// stdin is a trusted, little-endian pipe from the same checkout.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        auto e = (expr);                                                                           \
        if (e != cudaSuccess) {                                                                    \
            fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e));                             \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)
#else
#define HD
#endif

using U = uint32_t;
struct Pair {
    U a, b;
};
struct Input {
    unsigned char piece[81], stm, hm[2];
};
struct Output {
    U size;
    Pair pairs[192];
};
static_assert(sizeof(Input) == 84 && sizeof(Pair) == 8);
constexpr int spans = 30 * 81 * 8;
constexpr int bases = 30 * 30 * 2;

// One lane per source square. Stop each direction at the first occupied square,
// even if the blocking piece is excluded (e.g. a king).
HD inline U enumerate(const Input &in, const U *tbl, U from, Pair *found) {
    if (from >= 81)
        return 0;
    const U code = in.piece[from];
    if (code < 2 || code == 16 || code == 17)
        return 0;
    const U *directions = tbl + bases + (code * 81 + from) * 8;
    U n = 0;
    for (U d = 0; d < 8; d++) {
        U range = directions[d];
        U len = range >> 16;
        if (!len)
            break;
        const U *target = tbl + bases + spans + (range & 65535) * 3;
        for (U j = 0; j < len; j++, target += 3) {
            U other = in.piece[target[0]];
            if (other < 2)
                continue;
            const U *base = tbl + 2 * (code * 30 + other);
            if (base[0] != 0xffffffffu) {
                U b = base[0] + ((target[1] >> (16 * in.hm[0])) & 65535);
                U w = base[1] + ((target[2] >> (16 * in.hm[1])) & 65535);
                found[n++] = in.stm ? Pair{w, b} : Pair{b, w};
            }
            break;
        }
    }
    return n;
}

#ifdef __CUDACC__
__global__ void full_threat(const Input *rows, const U *tbl, Output *out, U count) {
    U pos = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (pos >= count)
        return;
    U lane = threadIdx.x % 32;
    U start = 0;
    for (U group = 0; group < 81; group += 32) {
        Pair found[8];
        U n = enumerate(rows[pos], tbl, group + lane, found);
        U prefix = n;
        for (U delta = 1; delta < 32; delta *= 2) {
            U before = __shfl_up_sync(0xffffffffu, prefix, delta);
            if (lane >= delta)
                prefix += before;
        }
        for (U i = 0; i < n; i++) {
            U at = start + prefix - n + i;
            if (at < 192)
                out[pos].pairs[at] = found[i];
        }
        start += __shfl_sync(0xffffffffu, prefix, 31);
    }
    if (!lane)
        out[pos].size = start;
}
#endif

void read_exact(void *p, size_t n) {
    if (fread(p, 1, n, stdin) != n) {
        fprintf(stderr, "short input\n");
        exit(2);
    }
}

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    U n, targets;
    read_exact(&n, 4);
    read_exact(&targets, 4);
    if (!n || n > 65536 || targets > 65536)
        return 2;
    std::vector<U> tbl(bases + spans + targets * 3);
    read_exact(tbl.data(), tbl.size() * 4);
    for (int i = bases; i < bases + spans; i++) {
        U dir = tbl[i], len = dir >> 16;
        if (len > 8 || (dir & 65535) + len > targets)
            return 2;
    }
    for (U i = 0; i < targets; i++)
        if (tbl[bases + spans + i * 3] >= 81)
            return 2;
    std::vector<Input> rows(n);
    std::vector<Output> expected(n), actual(n);
    size_t total = 0;
    for (U i = 0; i < n; i++) {
        read_exact(&rows[i], sizeof(Input));
        for (auto code : rows[i].piece)
            if (code >= 30)
                return 2;
        if (rows[i].stm > 1 || rows[i].hm[0] > 1 || rows[i].hm[1] > 1)
            return 2;
        read_exact(&expected[i].size, 4);
        if (expected[i].size > 192)
            return 2;
        read_exact(expected[i].pairs, expected[i].size * sizeof(Pair));
        total += expected[i].size;
    }
#ifdef __CUDACC__
    Input *x;
    U *t;
    Output *y;
    CHECK(cudaMalloc(&x, n * sizeof(Input)));
    CHECK(cudaMalloc(&y, n * sizeof(Output)));
    CHECK(cudaMalloc(&t, tbl.size() * 4));
    CHECK(cudaMemcpy(x, rows.data(), n * sizeof(Input), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(t, tbl.data(), tbl.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(y, 0xff, n * sizeof(Output)));
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    for (int i = -5; i < 100; i++) {
        if (!i)
            CHECK(cudaEventRecord(begin));
        full_threat<<<(n + 3) / 4, 128>>>(x, t, y, n);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, begin, end));
    CHECK(cudaMemcpy(actual.data(), y, n * sizeof(Output), cudaMemcpyDeviceToHost));
    printf("kernel_us=%.3f (100 launches, excludes transfers and final packing)\n", ms * 10);
    CHECK(cudaFree(x));
    CHECK(cudaFree(t));
    CHECK(cudaFree(y));
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
#else
    for (U i = 0; i < n; i++) {
        Output &r = actual[i];
        r.size = 0;
        // Simulate the warp scan with snapshots of each shuffle step.
        for (U group = 0; group < 81; group += 32) {
            Pair hits[32][8];
            U counts[32], prefix[32];
            for (U lane = 0; lane < 32; lane++)
                prefix[lane] = counts[lane] =
                    enumerate(rows[i], tbl.data(), group + lane, hits[lane]);
            for (int delta = 1; delta < 32; delta *= 2)
                for (int lane = 31; lane >= delta; lane--)
                    prefix[lane] += prefix[lane - delta];
            if (r.size + prefix[31] > 192)
                return 2;
            for (U lane = 0; lane < 32; lane++)
                for (U j = 0; j < counts[lane]; j++)
                    r.pairs[r.size + prefix[lane] - counts[lane] + j] = hits[lane][j];
            r.size += prefix[31];
        }
    }
#endif
    for (U i = 0; i < n; i++) {
        if (actual[i].size != expected[i].size) {
            fprintf(stderr, "row %u: %u vs %u pairs\n", i, actual[i].size, expected[i].size);
            return 1;
        }
        for (U j = 0; j < expected[i].size; j++) {
            Pair a = actual[i].pairs[j], b = expected[i].pairs[j];
            if (a.a != b.a || a.b != b.b) {
                fprintf(stderr, "row %u pair %u mismatch\n", i, j);
                return 1;
            }
        }
    }
    printf("verified rows=%u pairs=%zu codes_bytes=%zu threat_indices_bytes=%zu\n", n, total,
           n * sizeof(Input), total * sizeof(Pair));
}
