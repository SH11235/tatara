#include <cuda_runtime.h>
#include <cuda_fp16.h>

constexpr unsigned FT_GRAD_TILE = 16;
constexpr unsigned FT_GRAD_ACTIVE = 40;
constexpr unsigned FT_GRAD_CAPACITY = FT_GRAD_TILE * FT_GRAD_ACTIVE;
constexpr unsigned FT_GRAD_HASH = 1024;
static_assert(FT_GRAD_HASH > FT_GRAD_CAPACITY);
static_assert((FT_GRAD_HASH & (FT_GRAD_HASH - 1)) == 0);

extern "C" __global__ void ft_gradient_tiles_pack(
    const int* indices, unsigned long long, const int* nnz, unsigned long long,
    const int* order, unsigned long long,
    unsigned* ids, unsigned long long, unsigned* masks, unsigned long long,
    unsigned* counts, unsigned long long, unsigned batch, unsigned order_base, unsigned features
) {
    __shared__ int keys[FT_GRAD_HASH];
    __shared__ unsigned rows[FT_GRAD_HASH];
    __shared__ unsigned count;
    for (unsigned i = threadIdx.x; i < FT_GRAD_HASH; i += blockDim.x) {
        keys[i] = -1;
        rows[i] = 0;
    }
    if (threadIdx.x == 0) count = 0;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < FT_GRAD_CAPACITY; i += blockDim.x) {
        unsigned local = i / FT_GRAD_ACTIVE;
        unsigned pos = blockIdx.x * FT_GRAD_TILE + local;
        if (pos >= batch) continue;
        unsigned row = order[order_base + pos] - order_base;
        unsigned slot = i % FT_GRAD_ACTIVE;
        if (slot >= static_cast<unsigned>(nnz[row])) continue;
        int feature = indices[row * FT_GRAD_ACTIVE + slot];
        if (feature < 0 || static_cast<unsigned>(feature) >= features) continue;
        unsigned hash = (static_cast<unsigned>(feature) * 2654435761U) & (FT_GRAD_HASH - 1);
        while (true) {
            int previous = atomicCAS(keys + hash, -1, feature);
            if (previous == -1 || previous == feature) {
                // Extra occurrences need separate entries; a row mask alone loses multiplicity.
                const unsigned bit = 1U << local;
                if (atomicOr(rows + hash, bit) & bit) {
                    unsigned at = atomicAdd(&count, 1U);
                    ids[blockIdx.x * FT_GRAD_CAPACITY + at] = feature;
                    masks[blockIdx.x * FT_GRAD_CAPACITY + at] = bit;
                }
                break;
            }
            hash = (hash + 1) & (FT_GRAD_HASH - 1);
        }
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < FT_GRAD_HASH; i += blockDim.x) {
        if (keys[i] >= 0) {
            unsigned at = atomicAdd(&count, 1U);
            ids[blockIdx.x * FT_GRAD_CAPACITY + at] = keys[i];
            masks[blockIdx.x * FT_GRAD_CAPACITY + at] = rows[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) counts[blockIdx.x] = count;
}

extern "C" __global__ void ft_gradient_tiles_sum(
    const float* gradient, unsigned long long, const int* order, unsigned long long,
    const unsigned* ids, unsigned long long, const unsigned* masks, unsigned long long,
    const unsigned* counts, unsigned long long,
    float* result, unsigned long long, unsigned batch, unsigned width, unsigned order_base
) {
    __shared__ float tile_gradient[FT_GRAD_TILE][128];
    unsigned col = blockIdx.y * 128 + threadIdx.x;
    for (unsigned row = 0; row < FT_GRAD_TILE; ++row) {
        unsigned pos = blockIdx.x * FT_GRAD_TILE + row;
        tile_gradient[row][threadIdx.x] = pos < batch && col < width
            ? gradient[static_cast<unsigned long long>(order[order_base + pos] - order_base) * width + col] : 0.0F;
    }
    __syncthreads();
    if (col >= width) return;
    unsigned offset = blockIdx.x * FT_GRAD_CAPACITY;
    for (unsigned i = 0; i < counts[blockIdx.x]; ++i) {
        unsigned bits = masks[offset + i];
        float sum = 0.0F;
        while (bits) {
            unsigned row = __ffs(bits) - 1;
            sum += tile_gradient[row][threadIdx.x];
            bits &= bits - 1;
        }
        atomicAdd(result + static_cast<unsigned long long>(ids[offset + i]) * width + col, sum);
    }
}


// Quantize the effective L1 sum once; shared storage is input-major. `pack` also stores the levels.
extern "C" __global__ void qat_weight(
    const float* w, unsigned long long n,
    const float* shared, unsigned long long,
    float* out, unsigned long long,
    signed char* bytes, unsigned long long,
    unsigned int inputs, unsigned int outputs, unsigned int merge, unsigned int bias, unsigned int pack
) {
    const unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value = w[i];
    if (merge) value += shared[bias ? i % outputs : (i % inputs) * outputs + (i / inputs) % outputs];
    const double scale = bias ? 8128.0 : 64.0;
    double q = round(static_cast<double>(value) * scale);
    q = fmin(bias ? 2147483647.0 : 127.0, fmax(bias ? -2147483648.0 : -128.0, q));
    out[i] = static_cast<float>(q / scale);
    if (pack) bytes[i] = static_cast<signed char>(q);
}

// Single-precision forms of the QAT rounding; double throughput on consumer GPUs is 1/64 of float.
// `round(double(bias) * 8128)` with saturation to int. Below 1024 the product stays under 2^23, so
// `product - nearest` is exact and `error` holds the rest of the exact product. A tie of the exact
// value rounds away from zero, and a remainder below one half cannot be carried over it by `error`.
__device__ __forceinline__ long long qat_bias_level(float bias) {
    if (fabsf(bias) < 1024.0F) {
        const float product = __fmul_rn(bias, 8128.0F);
        const float error = fmaf(bias, 8128.0F, -product);
        const float nearest = rintf(product);
        const float remainder = product - nearest;
        int level = static_cast<int>(nearest);
        if (remainder == 0.5F && (error > 0.0F || (error == 0.0F && product > 0.0F))) ++level;
        if (remainder == -0.5F && (error < 0.0F || (error == 0.0F && product < 0.0F))) --level;
        return level;
    }
    return static_cast<long long>(
        fmin(2147483647.0, fmax(-2147483648.0, round(static_cast<double>(bias) * 8128.0))));
}

// `float(double(raw) / 8128)`. An int up to 2^24 is exact in float, where rounding the quotient
// through double first gives the same value as one correctly rounded float division.
__device__ __forceinline__ float qat_affine_value(int raw) {
    if (raw >= -(1 << 24) && raw <= (1 << 24)) return static_cast<float>(raw) / 8128.0F;
    return static_cast<float>(static_cast<double>(raw) / 8128.0);
}

// Integer MAC avoids flooring an activation just below its lattice point after a floating sum.
extern "C" __global__ void qat_dense(
    const float* x, unsigned long long,
    const float* w, unsigned long long,
    const float* bias, unsigned long long,
    const float* shared_bias, unsigned long long,
    const int* bucket, unsigned long long,
    float* out, unsigned long long,
    int* raw, unsigned long long,
    unsigned int batch, unsigned int inputs, unsigned int outputs, unsigned int merge
) {
    const unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lanes = inputs >= 256 || outputs == 1 ? 32 : 1;
    const unsigned int lane = thread % lanes;
    const unsigned int i = thread / lanes;
    if (i >= batch * outputs) return;
    const unsigned int row = i / outputs;
    const unsigned int neuron = bucket[row] * outputs + i % outputs;
    float b = bias[neuron];
    if (merge) b += shared_bias[i % outputs];
    long long sum = 0;
    for (unsigned int j = lane; j < inputs; j += lanes)
        // Inputs are on the [0,127]/127 lattice and weights on the i8/64 lattice.
        // Their f32 round trips are far from half-integers, so nearest-even recovers
        // the same integers as half-away rounding without general f64 conversion.
        sum += static_cast<long long>(__float2int_rn(x[row * inputs + j] * 127.0F))
             * __float2int_rn(w[neuron * inputs + j] * 64.0F);
    // Quantized products sum exactly in i64; warp reduction preserves integer results.
    if (lanes == 32) {
        for (unsigned int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane != 0) return;
    sum += qat_bias_level(b);
    raw[i] = static_cast<int>(sum);
    out[i] = qat_affine_value(raw[i]);
}

// `qat_dense` for wide inputs: one warp per (row, group of 8 outputs). Each lane quantizes its
// strided slice of the input row once and accumulates it into all outputs of the group, so the
// row is read once per group rather than once per output. Products are bounded by 127 * 128 and
// a row has at most `inputs` of them, so for `inputs <= 131072` the dot product fits in `int`
// and the result matches the `long long` accumulation of `qat_dense` bit for bit.
extern "C" __global__ void qat_dense_wide(
    const float* x, unsigned long long,
    const float* w, unsigned long long,
    const float* bias, unsigned long long,
    const float* shared_bias, unsigned long long,
    const int* bucket, unsigned long long,
    float* out, unsigned long long,
    int* raw, unsigned long long,
    unsigned int batch, unsigned int inputs, unsigned int outputs, unsigned int merge
) {
    constexpr unsigned int GROUP = 8;
    const unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = thread % 32;
    const unsigned int warp = thread / 32;
    const unsigned int groups = (outputs + GROUP - 1) / GROUP;
    if (warp >= batch * groups) return;
    const unsigned int row = warp / groups;
    const unsigned int first = (warp % groups) * GROUP;
    const unsigned int count = outputs - first < GROUP ? outputs - first : GROUP;
    const unsigned int neuron_base = static_cast<unsigned int>(bucket[row]) * outputs + first;
    int sums[GROUP] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned int j = lane; j < inputs; j += 32) {
        const int q = __float2int_rn(x[static_cast<unsigned long long>(row) * inputs + j] * 127.0F);
#pragma unroll
        for (unsigned int o = 0; o < GROUP; ++o) {
            if (o < count) {
                sums[o] += q * __float2int_rn(
                    w[static_cast<unsigned long long>(neuron_base + o) * inputs + j] * 64.0F
                );
            }
        }
    }
#pragma unroll
    for (unsigned int o = 0; o < GROUP; ++o) {
        for (unsigned int offset = 16; offset; offset >>= 1)
            sums[o] += __shfl_down_sync(0xffffffff, sums[o], offset);
    }
    if (lane != 0) return;
    for (unsigned int o = 0; o < count; ++o) {
        const unsigned int i = row * outputs + first + o;
        float b = bias[neuron_base + o];
        if (merge) b += shared_bias[first + o];
        const long long sum = static_cast<long long>(sums[o])
            + qat_bias_level(b);
        raw[i] = static_cast<int>(sum);
        out[i] = qat_affine_value(raw[i]);
    }
}

__device__ __forceinline__ int dot_signed_bytes(int a, int b, int sum) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, sum);
#else
#pragma unroll
    for (unsigned int byte = 0; byte < 4; ++byte) {
        const int x = static_cast<signed char>(static_cast<unsigned int>(a) >> (8 * byte));
        const int w = static_cast<signed char>(static_cast<unsigned int>(b) >> (8 * byte));
        sum += x * w;
    }
    return sum;
#endif
}

__device__ __forceinline__ int load_qat_bytes(
    const signed char* src, unsigned int stride, unsigned int remaining
) {
    // Each group starts at a multiple of four within a row, but row strides can be odd.
    if ((stride & 3U) == 0) {
        int packed;
        memcpy(&packed, __builtin_assume_aligned(src, 4), sizeof(packed));
        return packed;
    }
    unsigned int word = 0;
#pragma unroll
    for (unsigned int i = 0; i < 4; ++i) {
        if (i < remaining) word |= static_cast<unsigned int>(static_cast<unsigned char>(src[i])) << (8 * i);
    }
    return static_cast<int>(word);
}

// `qat_dense` for narrow layers with several outputs: a block covers `blockDim.x / outputs` whole
// rows, quantizes each input once into shared memory and reads the weight levels as bytes. Inputs
// are activations in [0, 127] and `inputs` is below 256, so the dot product is exact in `int`.
extern "C" __global__ void qat_dense_tile(
    const float* x, unsigned long long,
    const signed char* w, unsigned long long,
    const float* bias, unsigned long long,
    const int* bucket, unsigned long long,
    float* out, unsigned long long,
    int* raw, unsigned long long,
    unsigned int batch, unsigned int inputs, unsigned int outputs
) {
    constexpr unsigned int MAX_ROWS = 16;
    constexpr unsigned int MAX_WORDS = 64;
    __shared__ int x_tile[MAX_ROWS * MAX_WORDS];
    const unsigned int rows = blockDim.x / outputs;
    const unsigned int words = (inputs + 3U) / 4U;
    const unsigned int first = blockIdx.x * rows;
    for (unsigned int k = threadIdx.x; k < rows * words; k += blockDim.x) {
        const unsigned int row = first + k / words;
        const unsigned int j = (k % words) * 4U;
        unsigned int packed = 0;
        if (row < batch) {
#pragma unroll
            for (unsigned int i = 0; i < 4; ++i) {
                if (j + i < inputs) {
                    const int q = __float2int_rn(x[static_cast<unsigned long long>(row) * inputs + j + i] * 127.0F);
                    packed |= static_cast<unsigned int>(q & 0xff) << (8 * i);
                }
            }
        }
        x_tile[k] = static_cast<int>(packed);
    }
    __syncthreads();
    const unsigned int local = threadIdx.x / outputs;
    const unsigned int row = first + local;
    if (row >= batch) return;
    const unsigned int neuron = static_cast<unsigned int>(bucket[row]) * outputs + threadIdx.x % outputs;
    const signed char* weights = w + static_cast<unsigned long long>(neuron) * inputs;
    int sum = 0;
    for (unsigned int k = 0; k < words; ++k) {
        sum = dot_signed_bytes(
            x_tile[local * words + k], load_qat_bytes(weights + 4U * k, inputs, inputs - 4U * k), sum);
    }
    const unsigned long long i = static_cast<unsigned long long>(row) * outputs + threadIdx.x % outputs;
    raw[i] = static_cast<int>(sum + qat_bias_level(bias[neuron]));
    out[i] = qat_affine_value(raw[i]);
}

// `qat_dense_wide` over bucket-sorted rows, writing to `permutation[sorted_row]`. A 16-row tile
// shares one bucket because bucket segments start on 16-row boundaries, so its quantized weights
// are staged in shared memory once per tile. The partial sums are integers, so combining the 16
// lanes of a row in any order reproduces `qat_dense_wide` exactly.
extern "C" __global__ void qat_dense_wide_sorted(
    const signed char* x_sorted, unsigned long long,
    const signed char* w, unsigned long long,
    const float* bias, unsigned long long,
    const float* shared_bias, unsigned long long,
    const int* bucket_sorted, unsigned long long,
    const int* permutation, unsigned long long,
    float* out, unsigned long long,
    int* raw, unsigned long long,
    unsigned int inputs, unsigned int outputs, unsigned int merge
) {
    constexpr unsigned int ROWS = 16;
    constexpr unsigned int GROUP = 16;
    constexpr unsigned int CHUNK = 512;
    constexpr unsigned int PACKED = CHUNK / 4;
    __shared__ int weight_tile[GROUP][PACKED];
    const unsigned int tile_row = blockIdx.x * ROWS;
    const int bucket = bucket_sorted[tile_row];
    if (bucket < 0) {
        return;
    }
    const unsigned int first = blockIdx.y * GROUP;
    const unsigned int count = outputs - first < GROUP ? outputs - first : GROUP;
    const unsigned int neuron_base = static_cast<unsigned int>(bucket) * outputs + first;
    const unsigned int local_row = threadIdx.x / GROUP;
    const unsigned int lane = threadIdx.x % GROUP;
    const unsigned long long row_base =
        static_cast<unsigned long long>(tile_row + local_row) * inputs;
    int sums[GROUP] = {};
    for (unsigned int base = 0; base < inputs; base += CHUNK) {
        const unsigned int width = inputs - base < CHUNK ? inputs - base : CHUNK;
        for (unsigned int k = threadIdx.x; k < GROUP * PACKED; k += blockDim.x) {
            const unsigned int o = k / PACKED;
            const unsigned int j = (k % PACKED) * 4;
            weight_tile[o][j / 4] = o < count && j < width
                ? load_qat_bytes(w + static_cast<unsigned long long>(neuron_base + o) * inputs
                                 + base + j, inputs, width - j)
                : 0;
        }
        __syncthreads();
        for (unsigned int j = lane * 4; j < width; j += GROUP * 4) {
            const int packed = load_qat_bytes(x_sorted + row_base + base + j, inputs, width - j);
#pragma unroll
            for (unsigned int o = 0; o < GROUP; ++o) {
                sums[o] = dot_signed_bytes(packed, weight_tile[o][j / 4], sums[o]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned int o = 0; o < GROUP; ++o) {
        for (unsigned int offset = GROUP / 2; offset; offset >>= 1) {
            sums[o] += __shfl_xor_sync(0xffffffff, sums[o], offset, GROUP);
        }
    }
    const int row = permutation[tile_row + local_row];
    if (row < 0 || lane >= count) {
        return;
    }
    int total = 0;
#pragma unroll
    for (unsigned int o = 0; o < GROUP; ++o) {
        if (o == lane) {
            total = sums[o];
        }
    }
    const unsigned int i = static_cast<unsigned int>(row) * outputs + first + lane;
    float b = bias[neuron_base + lane];
    if (merge) b += shared_bias[first + lane];
    const long long sum = static_cast<long long>(total)
        + qat_bias_level(b);
    raw[i] = static_cast<int>(sum);
    out[i] = qat_affine_value(raw[i]);
}

__device__ __forceinline__ int ft_pairwise_qa255_level(float a, float b) {
    const int qa = static_cast<int>(roundf(fminf(1.0F, fmaxf(0.0F, a)) * 255.0F));
    const int qb = static_cast<int>(roundf(fminf(1.0F, fmaxf(0.0F, b)) * 255.0F));
    return (qa * qb) >> 9;
}

// The FT activation `clamp(x, 0, 1)` in units of 1/255, from the integer sum of the weight levels
// and a bias already rounded to a multiple of 1/255.
__device__ __forceinline__ unsigned int ft_activation_level_qa255(int sum, float bias) {
    const int level = sum + __float2int_rn(bias * 255.0F);
    return static_cast<unsigned int>(min(255, max(0, level)));
}

// `floor(clamp(x * 127, 0, 127))` evaluated in single precision without rounding the
// product first. While `x * 127` is finite, `product` is its nearest float and `error`, from
// `fmaf`, the exact remainder. Inside the unsaturated range, a `product` that is not an integer
// floors like the exact value, because an integer between the two would have been the nearer
// float, and an integer `product` exceeds the exact value only when `error` is negative. Outside
// that range the correction may be lost to rounding or to an infinite / NaN `error`, but `level`
// stays on the same side of the clamp, so the clamp gives the same endpoint. Clamping the floored
// integer equals flooring the clamped value, and `fmaxf` returns +0 for NaN and for -0.
__device__ __forceinline__ float activation_level(float value) {
    const float product = __fmul_rn(value, 127.0F);
    const float error = fmaf(value, 127.0F, -product);
    float level = floorf(product);
    if (level == product && error < 0.0F) {
        level -= 1.0F;
    }
    return fminf(127.0F, fmaxf(0.0F, level));
}

extern "C" __global__ void qat_activation(
    float* x, unsigned long long,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = activation_level(x[i]) / 127.0F;
    }
}

extern "C" __global__ void qat_l1_activation(
    const int* raw, unsigned long long,
    const float* total, unsigned long long,
    float* linear, unsigned long long,
    float* pre, unsigned long long,
    float* out, unsigned long long,
    unsigned int batch, unsigned int outputs, float scale
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int main = outputs - 1;
    if (i >= batch * main) return;
    const unsigned int row = i / main, col = i % main;
    // The STE uses the unclipped affine and squared values, including at saturation.
    const float x = total[row * outputs + col];
    linear[i] = x;
    pre[row * main * 2 + col] = x * x * scale;
    pre[row * main * 2 + main + col] = x;
    const long long q = raw[row * outputs + col];
    out[row * main * 2 + col] = static_cast<float>(min(127LL, (q * q) >> 19)) / 127.0F;
    out[row * main * 2 + main + col] = static_cast<float>(fmin(127.0, fmax(0.0, floor(q / 64.0)))) / 127.0F;
}

extern "C" __global__ void qat_relu_activation(
    const int* raw, unsigned long long,
    float* out, unsigned long long,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double q = raw[i];
    out[i] = static_cast<float>(fmin(127.0, fmax(0.0, floor(q / 64.0)))) / 127.0F;
}

extern "C" __global__ void qat_output(
    const int* l1, unsigned long long,
    const int* l3, unsigned long long,
    float* out, unsigned long long,
    unsigned int batch, unsigned int outputs
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;
    const int raw = static_cast<int>(static_cast<long long>(l3[i]) + l1[i * outputs + outputs - 1]);
    out[i] = qat_affine_value(raw);
}


extern "C" __global__ void native_vec_add(
    const float* lhs,
    const float* rhs,
    float* output,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        output[i] = lhs[i] + rhs[i];
    }
}

// Keep the integer mixer and uniform conversion in sync with the CPU reference.
static __device__ __forceinline__ unsigned long long wdl_mix_bits(unsigned long long value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

static __device__ __forceinline__ float wdl_unit_uniform(unsigned long long bits) {
    return (static_cast<float>(bits >> 41) + 0.5F) * (1.0F / 8388608.0F);
}

static __device__ __forceinline__ float wdl_row_lambda(
    double lambda, float sample_std, unsigned long long sample_key, unsigned int clamp_lambda,
    float wdl, unsigned int ignore_draws, unsigned int row
) {
    if (wdl < 0.0F || (ignore_draws != 0 && wdl == 0.5F)) {
        return 0.0F;
    }
    if (clamp_lambda == 0) {
        return static_cast<float>(lambda);
    }
    if (sample_std != 0.0F) {
        const unsigned long long counter = 2ULL * row;
        const float u1 = wdl_unit_uniform(wdl_mix_bits(sample_key ^ counter));
        const float u2 = wdl_unit_uniform(wdl_mix_bits(sample_key ^ (counter | 1ULL)));
        const float normal = sqrtf(-2.0F * logf(u1)) * cosf(6.283185307179586F * u2);
        lambda += static_cast<double>(sample_std) * static_cast<double>(normal);
    }
    return static_cast<float>(fmin(fmax(lambda, 0.0), 1.0));
}

extern "C" __global__ void native_loss_wrm_default(
    const float* output,
    const float* score,
    const float* wdl,
    float per_pos_norm,
    float* output_gradient,
    double* loss_accumulator,
    double lambda,
    float sample_std,
    unsigned long long sample_key,
    unsigned int clamp_lambda,
    float nnue2score,
    float input_scaling,
    float input_offset,
    float target_offset,
    float target_scaling,
    unsigned int ignore_draws,
    unsigned int n
) {
    __shared__ double partial[256];
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int tid = threadIdx.x;
    double contribution = 0.0;

    if (i < n) {
        const float s = score[i];
        const float target_positive = 1.0F / (1.0F + expf(-((s - target_offset) / target_scaling)));
        const float target_negative = 1.0F / (1.0F + expf(-((-s - target_offset) / target_scaling)));
        const float target_wrm = 0.5F * (1.0F + target_positive - target_negative);
        const float lam = wdl_row_lambda(lambda, sample_std, sample_key, clamp_lambda, wdl[i], ignore_draws, i);
        const float target = lam * wdl[i] + (1.0F - lam) * target_wrm;

        const float score_net = output[i] * nnue2score;
        const float q = 1.0F / (1.0F + expf(-((score_net - input_offset) / input_scaling)));
        const float qm = 1.0F / (1.0F + expf(-((-score_net - input_offset) / input_scaling)));
        const float prediction = 0.5F * (1.0F + q - qm);
        const float error = prediction - target;

        output_gradient[i] = error
            * (nnue2score / input_scaling)
            * (q * (1.0F - q) + qm * (1.0F - qm))
            * per_pos_norm;
        contribution = static_cast<double>(error) * static_cast<double>(error);
    }

    partial[tid] = contribution;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(loss_accumulator, partial[0]);
    }
}

extern "C" __global__ void native_radam_step(
    float* weights,
    float* momentum,
    float* velocity,
    float* gradient,
    float learning_rate,
    float step_size,
    int use_variance_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    const float g = gradient[i];
    const float rate = learning_rate * step_size;
    float p = weights[i];
    p *= 1.0F - decay * rate;
    const float m = beta1 * momentum[i] + (1.0F - beta1) * g;
    const float v = beta2 * velocity[i] + (1.0F - beta2) * g * g;
    momentum[i] = m;
    velocity[i] = v;
    float value = m;
    if (use_variance_denom != 0) {
        value /= sqrtf(v) + epsilon;
    }
    p -= rate * value;
    if (p < min_weight) {
        p = min_weight;
    } else if (p > max_weight) {
        p = max_weight;
    }
    weights[i] = p;
    gradient[i] = 0.0F;
}

extern "C" __global__ void native_sparse_ft_forward(
    const float* weight,
    const int* indices,
    const int* nonzero_counts,
    float* output,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    const unsigned int packed_rows = rows / 4;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch * packed_rows) {
        return;
    }
    const unsigned int batch_index = tid / packed_rows;
    const unsigned int row = (tid % packed_rows) * 4;
    float sum0 = 0.0F;
    float sum1 = 0.0F;
    float sum2 = 0.0F;
    float sum3 = 0.0F;
    const unsigned int index_base = batch_index * max_active;
    const int count = nonzero_counts[batch_index];
    for (int active = 0; active < count; ++active) {
        const int column = indices[index_base + static_cast<unsigned int>(active)];
        if (column >= 0 && static_cast<unsigned int>(column) < columns) {
            const unsigned int weight_base = static_cast<unsigned int>(column) * rows + row;
            sum0 += weight[weight_base];
            sum1 += weight[weight_base + 1];
            sum2 += weight[weight_base + 2];
            sum3 += weight[weight_base + 3];
        }
    }
    const unsigned int output_base = batch_index * rows + row;
    output[output_base] = sum0;
    output[output_base + 1] = sum1;
    output[output_base + 2] = sum2;
    output[output_base + 3] = sum3;
}

// Trainer ABI wrappers. cuda-oxide marshals every Rust slice as a device pointer followed by a
// u64 length. Both host backends use this packet layout so one fat binary can be checked against
// the cuda-oxide reference without changing allocation, stream, or cuBLAS semantics.
extern "C" __global__ void sparse_ft_forward(
    const float* weight,
    unsigned long long,
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    const unsigned int packed_rows = rows / 4;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch * packed_rows) {
        return;
    }
    const unsigned int batch_index = tid / packed_rows;
    const unsigned int row = (tid % packed_rows) * 4;
    float sums[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const unsigned int index_base = batch_index * max_active;
    const int count = nonzero_counts[batch_index];
    for (int active = 0; active < count; ++active) {
        const int column = indices[index_base + static_cast<unsigned int>(active)];
        if (column >= 0 && static_cast<unsigned int>(column) < columns) {
            const unsigned long long weight_base =
                static_cast<unsigned long long>(column) * rows + row;
#pragma unroll
            for (unsigned int lane = 0; lane < 4; ++lane) {
                sums[lane] += weight[weight_base + lane];
            }
        }
    }
    const unsigned int output_base = batch_index * rows + row;
#pragma unroll
    for (unsigned int lane = 0; lane < 4; ++lane) {
        output[output_base + lane] = sums[lane];
    }
}

__device__ __forceinline__ unsigned long long ft_piece_virtual_row(
    unsigned long long feature,
    unsigned int piece_inputs,
    unsigned int effect_bucket_factorize
) {
    const unsigned int nb = effect_bucket_factorize & 0xffffU;
    const unsigned int mode = effect_bucket_factorize >> 16;
    if (mode == 0) {
        return feature % piece_inputs;
    }
    const unsigned long long piece = (feature / nb) % piece_inputs;
    return mode == 2 ? piece * nb + feature % nb : piece;
}

__device__ __forceinline__ unsigned long long ft_threat_partner_index(
    unsigned long long feature,
    unsigned int column,
    unsigned int width,
    unsigned long long virtual_base,
    const unsigned int* pair_starts,
    unsigned long long pair_len
) {
    if (pair_len < 2) {
        return ~0ULL;
    }
    unsigned long long pair = 0;
    unsigned long long end = pair_len - 1;
    while (pair + 1 < end) {
        const auto mid = (pair + end) / 2;
        if (pair_starts[mid] <= feature) {
            pair = mid;
        } else {
            end = mid;
        }
    }
    return virtual_base + pair * width + column;
}

// Index of the factorizer virtual weight folded into real FT element (feature, column), or
// `~0ULL` when the feature has no virtual partner. Shared by the fold kernels and the fused FT
// optimizer so both resolve the same virtual row.
__device__ __forceinline__ unsigned long long ft_fold_partner_index(
    unsigned long long feature,
    unsigned int column,
    const unsigned int* threat_pair_starts,
    unsigned long long threat_pair_starts_len,
    unsigned int base_ft_in,
    unsigned int ft_in,
    unsigned int ft_out,
    unsigned int piece_inputs,
    unsigned int effect_bucket_factorize
) {
    const unsigned int nb = effect_bucket_factorize & 0xffffU;
    const unsigned int mode = effect_bucket_factorize >> 16;
    if (feature < base_ft_in) {
        const auto virtual_row = ft_piece_virtual_row(feature, piece_inputs, effect_bucket_factorize);
        return (static_cast<unsigned long long>(ft_in) + virtual_row) * ft_out + column;
    }
    const unsigned long long base_virtual_rows = mode == 2
        ? static_cast<unsigned long long>(piece_inputs) * nb
        : piece_inputs;
    return ft_threat_partner_index(feature - base_ft_in, column, ft_out,
        (ft_in + base_virtual_rows) * ft_out, threat_pair_starts, threat_pair_starts_len);
}

__device__ __forceinline__ signed char ft_i8_clamp(float value) {
    const float q = rintf(value * 255.0F);
    return isnan(q) ? 0 : static_cast<signed char>(fminf(127.0F, fmaxf(-127.0F, q)));
}

__device__ __forceinline__ float ft_qat_value(float value, bool threat, bool qa_255) {
    const float qa = qa_255 ? 255.0F : 127.0F;
    const float lower = threat ? -127.0F : -32768.0F;
    const float upper = threat ? 127.0F : 32767.0F;
    const float q = rintf(value * qa);
    if (q == 0.0F || isnan(q)) return 0.0F;
    const float bounded = q < lower ? lower : (q > upper ? upper : q);
    // Correct the reciprocal product to match division for every i16 value.
    const float inverse = qa_255 ? 1.0F / 255.0F : 1.0F / 127.0F;
    const float estimate = bounded * inverse;
    const float residual = __fmaf_rn(-qa, estimate, bounded);
    return __fmaf_rn(residual, inverse, estimate);
}

// The low bit selects scale 255 in LayerStack. Simple uses UINT32_MAX for piece-only QAT.
__device__ __forceinline__ float ft_qat_mirror(float value, unsigned int qat, unsigned int index) {
    if (!qat) return value;
    const bool qa_255 = (qat & 1U) && qat != ~0U;
    const unsigned int boundary = qa_255 ? qat & ~1U : qat;
    return ft_qat_value(value, index >= boundary, qa_255);
}

extern "C" __global__ void ft_qat_copy(
    const float* source, unsigned long long, float* destination, unsigned long long n,
    unsigned long long threat_start
) {
    const auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const bool qa_255 = threat_start >> 63;
        destination[i] = ft_qat_value(source[i], i >= (threat_start & ~(1ULL << 63)), qa_255);
    }
}

constexpr unsigned int FT_FOLD_QAT = 1U << 31;
constexpr unsigned int FT_FOLD_QA_255 = 1U << 30;

extern "C" __global__ void ft_fold_virtual(
    const float* weights,
    unsigned long long,
    float* combined,
    unsigned long long,
    const unsigned int* threat_pair_starts,
    unsigned long long threat_pair_starts_len,
    unsigned long long ft_bounds,
    unsigned int ft_out,
    unsigned int piece_inputs,
    unsigned int effect_bucket_factorize
) {
    const unsigned int base_ft_in = static_cast<unsigned int>(ft_bounds);
    const unsigned int ft_in = static_cast<unsigned int>(ft_bounds >> 32);
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long n = static_cast<unsigned long long>(ft_in) * ft_out;
    if (i >= n) {
        return;
    }

    const unsigned long long feature = i / ft_out;
    const unsigned int column = static_cast<unsigned int>(i - feature * ft_out);
    float value = weights[i];
    const unsigned long long partner = ft_fold_partner_index(
        feature, column, threat_pair_starts, threat_pair_starts_len, base_ft_in, ft_in, ft_out,
        piece_inputs, effect_bucket_factorize & ~(FT_FOLD_QAT | FT_FOLD_QA_255)
    );
    if (partner != ~0ULL) {
        value += weights[partner];
    }
    if (effect_bucket_factorize & FT_FOLD_QAT) {
        value = ft_qat_value(value, feature >= base_ft_in, (effect_bucket_factorize & FT_FOLD_QA_255) != 0);
    }
    combined[i] = value;
}

extern "C" __global__ void ft_fold_virtual_f16(
    const float* weights,
    unsigned long long,
    __half* combined,
    unsigned long long,
    const unsigned int* threat_pair_starts,
    unsigned long long threat_pair_starts_len,
    unsigned long long ft_bounds,
    unsigned int ft_out,
    unsigned int piece_inputs,
    unsigned int effect_bucket_factorize
) {
    const unsigned int base_ft_in = static_cast<unsigned int>(ft_bounds);
    const unsigned int ft_in = static_cast<unsigned int>(ft_bounds >> 32);
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long n = static_cast<unsigned long long>(ft_in) * ft_out;
    if (i >= n) {
        return;
    }

    const unsigned long long feature = i / ft_out;
    const unsigned int column = static_cast<unsigned int>(i - feature * ft_out);
    float value = weights[i];
    const unsigned long long partner = ft_fold_partner_index(
        feature, column, threat_pair_starts, threat_pair_starts_len, base_ft_in, ft_in, ft_out,
        piece_inputs, effect_bucket_factorize & ~(FT_FOLD_QAT | FT_FOLD_QA_255)
    );
    if (partner != ~0ULL) {
        value += weights[partner];
    }
    if (effect_bucket_factorize & FT_FOLD_QAT) {
        value = ft_qat_value(value, feature >= base_ft_in, (effect_bucket_factorize & FT_FOLD_QA_255) != 0);
    }
    combined[i] = __float2half_rn(value);
}

__device__ __forceinline__ bool clamp_ft_weight(
    float& real, float shared, float bound, bool& invalid
) {
    if (!isfinite(real) || !isfinite(shared)) {
        invalid = true;
        return false;
    }
    const float merged = real + shared;

    // Round the subtraction into the interval so folding cannot overshoot an endpoint.
    if (merged > bound) {
        real = __fsub_rd(bound, shared);
        return true;
    }
    if (merged < -bound) {
        real = __fsub_ru(-bound, shared);
        return true;
    }
    return false;
}

__device__ __forceinline__ void count_ft_weight_clamps(
    unsigned long long* counts, bool moved, bool invalid
) {
    const auto block_moved = __syncthreads_count(moved);
    const auto block_invalid = __syncthreads_count(invalid);
    if (threadIdx.x == 0) {
        if (block_moved != 0) atomicAdd(counts, static_cast<unsigned long long>(block_moved));
        if (block_invalid != 0) atomicAdd(counts + 1, static_cast<unsigned long long>(block_invalid));
    }
}

extern "C" __global__ void clamp_piece_ft_weights(
    float* weights, unsigned long long,
    float* slow, unsigned long long,
    unsigned long long* counts, unsigned long long,
    unsigned long long piece_elements,
    unsigned long long virtual_base,
    unsigned int ft_out,
    unsigned int piece_inputs,
    unsigned int fold_mode,
    unsigned int clamp_slow,
    float bound,
    const unsigned int* region_partners, unsigned long long,
    unsigned long long region_base
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool moved = false;
    bool invalid = false;
    if (i < piece_elements) {
        const auto partner = piece_inputs == 0 ? 0 : virtual_base
            + ft_piece_virtual_row(i / ft_out, piece_inputs, fold_mode) * ft_out + i % ft_out;
        const unsigned region = region_base == 0 ? ~0U : region_partners[i / ft_out];
        const auto region_index = region_base + static_cast<unsigned long long>(region) * ft_out + i % ft_out;
        float shared = piece_inputs == 0 ? 0.0F : weights[partner];
        if (region != ~0U) shared = __fadd_rn(shared, weights[region_index]);
        moved = clamp_ft_weight(weights[i], shared, bound, invalid);
        if (clamp_slow != 0) {
            float slow_shared = piece_inputs == 0 ? 0.0F : slow[partner];
            if (region != ~0U) slow_shared = __fadd_rn(slow_shared, slow[region_index]);
            clamp_ft_weight(slow[i], slow_shared, bound, invalid);
        }
    }
    count_ft_weight_clamps(counts, moved, invalid);
}

extern "C" __global__ void clamp_threat_ft_weights(
    float* weights, unsigned long long,
    float* slow, unsigned long long,
    unsigned long long* counts, unsigned long long,
    const unsigned int* pair_starts, unsigned long long pair_len,
    unsigned long long real_base,
    unsigned long long real_end,
    unsigned long long virtual_base,
    unsigned int width,
    unsigned int clamp_slow,
    float bound
) {
    const auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto real = real_base + i;
    bool moved = false;
    bool invalid = false;
    if (real < real_end) {
        const auto partner = ft_threat_partner_index(
            i / width, i % width, width, virtual_base, pair_starts, pair_len);
        const float shared = partner == ~0ULL ? 0.0F : weights[partner];
        moved = clamp_ft_weight(weights[real], shared, bound, invalid);
        if (clamp_slow != 0) {
            const float slow_shared = partner == ~0ULL ? 0.0F : slow[partner];
            clamp_ft_weight(slow[real], slow_shared, bound, invalid);
        }
    }
    count_ft_weight_clamps(counts, moved, invalid);
}

__device__ __forceinline__ float threat_square_shared(
    const float* weights, unsigned long long pair_index, const unsigned* square_partners,
    unsigned long long square_base, unsigned long long feature, unsigned width, unsigned column) {
    float shared = weights[pair_index];
    const auto* groups = square_partners + 3ULL * feature;
    if (groups[0] == 0xffffffffU) {
        return shared;
    }
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        const auto group = static_cast<unsigned long long>(groups[j]);
        shared = __fadd_rn(shared, weights[square_base + group * width + column]);
    }
    return shared;
}

// `clamp_threat_ft_weights` with the Threat square factors folded into the shared value.
extern "C" __global__ void clamp_threat_ft_weights_squares(
    float* weights, unsigned long long,
    float* slow, unsigned long long,
    unsigned long long* counts, unsigned long long,
    const unsigned int* pair_starts, unsigned long long pair_len,
    const unsigned int* square_partners, unsigned long long,
    unsigned long long real_base,
    unsigned long long real_end,
    unsigned long long virtual_base,
    unsigned long long square_base,
    unsigned int width,
    unsigned int clamp_slow,
    float bound
) {
    const auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto real = real_base + i;
    bool moved = false;
    bool invalid = false;
    if (real < real_end) {
        const auto feature = i / width;
        const auto column = static_cast<unsigned>(i % width);
        const auto partner = ft_threat_partner_index(
            feature, column, width, virtual_base, pair_starts, pair_len);
        const float shared = threat_square_shared(
            weights, partner, square_partners, square_base, feature, width, column);
        moved = clamp_ft_weight(weights[real], shared, bound, invalid);
        if (clamp_slow != 0) {
            const float slow_shared = threat_square_shared(
                slow, partner, square_partners, square_base, feature, width, column);
            clamp_ft_weight(slow[real], slow_shared, bound, invalid);
        }
    }
    count_ft_weight_clamps(counts, moved, invalid);
}

// Real-row FT gradient for the virtual-row reduction. Rows with `active_rows[row] == 0` were not
// written by the masked backward gather and hold stale values, so they read as zero.
__device__ __forceinline__ float ft_real_row_grad(
    const float* gradient,
    const unsigned int* active_rows,
    unsigned long long row,
    unsigned int ft_out,
    unsigned int column
) {
    if (active_rows != nullptr && active_rows[row] == 0U) {
        return 0.0F;
    }
    return gradient[row * ft_out + column];
}

__device__ __forceinline__ void ft_reduce_virtual_grad_impl(
    float* gradient,
    const unsigned int* active_rows,
    const unsigned int* threat_pair_starts,
    unsigned long long threat_pair_starts_len,
    unsigned long long ft_bounds,
    unsigned int ft_out,
    unsigned int piece_inputs,
    unsigned int effect_bucket_factorize
) {
    const unsigned int base_ft_in = static_cast<unsigned int>(ft_bounds);
    const unsigned int ft_in = static_cast<unsigned int>(ft_bounds >> 32);
    const unsigned int nb = effect_bucket_factorize & 0xffffU;
    const unsigned int mode = effect_bucket_factorize >> 16;
    const unsigned int base_virtual_rows = mode == 2 ? piece_inputs * nb : piece_inputs;
    const unsigned long long threat_virtual_rows = threat_pair_starts_len == 0
        ? 0
        : threat_pair_starts_len - 1;
    const unsigned long long virtual_rows = base_virtual_rows + threat_virtual_rows;
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= virtual_rows * ft_out) {
        return;
    }

    const unsigned long long virtual_row = i / ft_out;
    const unsigned int column = static_cast<unsigned int>(i - virtual_row * ft_out);
    float sum = 0.0F;
    if (virtual_row >= base_virtual_rows) {
        const unsigned long long pair = virtual_row - base_virtual_rows;
        const unsigned long long start =
            static_cast<unsigned long long>(base_ft_in) + threat_pair_starts[pair];
        const unsigned long long end =
            static_cast<unsigned long long>(base_ft_in) + threat_pair_starts[pair + 1];
        for (unsigned long long feature = start; feature < end; ++feature) {
            sum += ft_real_row_grad(gradient, active_rows, feature, ft_out, column);
        }
        gradient[(static_cast<unsigned long long>(ft_in) + virtual_row) * ft_out + column] = sum;
        return;
    }

    const unsigned int piece = mode == 2 ? virtual_row / nb : virtual_row;
    const unsigned int bucket = mode == 2 ? virtual_row - piece * nb : 0;
    const unsigned int king_buckets = mode == 0
        ? base_ft_in / piece_inputs
        : base_ft_in / (piece_inputs * nb);
    if (mode == 1) {
        const unsigned long long king_stride = static_cast<unsigned long long>(piece_inputs) * nb;
        for (unsigned int king_bucket = 0; king_bucket < king_buckets; ++king_bucket) {
            const unsigned long long base =
                static_cast<unsigned long long>(king_bucket) * king_stride
                + static_cast<unsigned long long>(piece) * nb;
            for (unsigned int effect_bucket = 0; effect_bucket < nb; ++effect_bucket) {
                sum += ft_real_row_grad(
                    gradient, active_rows, base + effect_bucket, ft_out, column
                );
            }
        }
        gradient[(static_cast<unsigned long long>(ft_in) + virtual_row) * ft_out + column] = sum;
        return;
    }

    const unsigned long long row_stride = mode == 0
        ? static_cast<unsigned long long>(piece_inputs)
        : static_cast<unsigned long long>(piece_inputs) * nb;
    const unsigned long long base = mode == 0
        ? static_cast<unsigned long long>(piece)
        : static_cast<unsigned long long>(piece) * nb + bucket;
    float sum0 = 0.0F;
    float sum1 = 0.0F;
    float sum2 = 0.0F;
    float sum3 = 0.0F;
    unsigned int king_bucket = 0;
    const unsigned int unroll_end = king_buckets > 3 ? king_buckets - 3 : 0;
    while (king_bucket < unroll_end) {
        const unsigned long long row = base + static_cast<unsigned long long>(king_bucket) * row_stride;
        sum0 += ft_real_row_grad(gradient, active_rows, row, ft_out, column);
        sum1 += ft_real_row_grad(gradient, active_rows, row + row_stride, ft_out, column);
        sum2 += ft_real_row_grad(gradient, active_rows, row + 2 * row_stride, ft_out, column);
        sum3 += ft_real_row_grad(gradient, active_rows, row + 3 * row_stride, ft_out, column);
        king_bucket += 4;
    }
    while (king_bucket < king_buckets) {
        sum0 += ft_real_row_grad(
            gradient, active_rows, base + static_cast<unsigned long long>(king_bucket) * row_stride,
            ft_out, column
        );
        ++king_bucket;
    }
    sum = (sum0 + sum1) + (sum2 + sum3);
    gradient[(static_cast<unsigned long long>(ft_in) + virtual_row) * ft_out + column] = sum;
}

extern "C" __global__ void ft_reduce_virtual_grad(
    float* gradient,
    unsigned long long,
    const unsigned int* threat_pair_starts,
    unsigned long long threat_pair_starts_len,
    unsigned long long ft_bounds,
    unsigned int ft_out,
    unsigned int piece_inputs,
    unsigned int effect_bucket_factorize
) {
    ft_reduce_virtual_grad_impl(
        gradient, nullptr, threat_pair_starts, threat_pair_starts_len, ft_bounds, ft_out,
        piece_inputs, effect_bucket_factorize
    );
}

extern "C" __global__ void ft_reduce_virtual_grad_active(
    float* gradient,
    unsigned long long,
    const unsigned int* active_rows,
    unsigned long long,
    const unsigned int* threat_pair_starts,
    unsigned long long threat_pair_starts_len,
    unsigned long long ft_bounds,
    unsigned int ft_out,
    unsigned int piece_inputs,
    unsigned int effect_bucket_factorize
) {
    ft_reduce_virtual_grad_impl(
        gradient, active_rows, threat_pair_starts, threat_pair_starts_len, ft_bounds, ft_out,
        piece_inputs, effect_bucket_factorize
    );
}

struct WrmLossRow {
    float target_wrm;
    float target;
    float q;
    float qm;
    float prediction;
    float error;
};

// `row` is the position's index in the batch, which keys its random WDL weight.
static __device__ __forceinline__ WrmLossRow wrm_loss_row(
    float output, float score, float wdl,
    double lambda, float sample_std, unsigned long long sample_key, unsigned int clamp_lambda,
    float nnue2score, float input_scaling, float input_offset,
    float target_offset, float target_scaling, unsigned int ignore_draws, unsigned int row
) {
    const float target_positive = 1.0F / (1.0F + expf(-((score - target_offset) / target_scaling)));
    const float target_negative = 1.0F / (1.0F + expf(-((-score - target_offset) / target_scaling)));
    const float target_wrm = 0.5F * (1.0F + target_positive - target_negative);
    const float lam = wdl_row_lambda(lambda, sample_std, sample_key, clamp_lambda, wdl, ignore_draws, row);
    const float target = lam * wdl + (1.0F - lam) * target_wrm;
    const float score_net = output * nnue2score;
    const float q = 1.0F / (1.0F + expf(-((score_net - input_offset) / input_scaling)));
    const float qm = 1.0F / (1.0F + expf(-((-score_net - input_offset) / input_scaling)));
    const float prediction = 0.5F * (1.0F + q - qm);
    return {target_wrm, target, q, qm, prediction, prediction - target};
}

// Output gradient of the squared error.
static __device__ __forceinline__ float wrm_squared_error_gradient(
    const WrmLossRow& loss, float nnue2score, float input_scaling, float per_pos_norm
) {
    return loss.error
        * (nnue2score / input_scaling)
        * (loss.q * (1.0F - loss.q) + loss.qm * (1.0F - loss.qm))
        * per_pos_norm;
}

// Weight that emphasizes positions near a decided result.
static __device__ __forceinline__ float wrm_loss_weight(
    float target_wrm, float weight_boost_w1, float weight_boost_w2
) {
    const float weight_base = (target_wrm - 0.5F) * (target_wrm - 0.5F)
        * target_wrm * (1.0F - target_wrm);
    return 1.0F + (powf(2.0F, weight_boost_w1) - 1.0F) * powf(weight_base, weight_boost_w2);
}

// Writes the output gradient of the weighted, asymmetric power of the error and returns the row's
// share of the loss. `*weight_sum` covers all `n` rows of the batch.
static __device__ __forceinline__ double wrm_extended_loss(
    const WrmLossRow& loss, float nnue2score, float input_scaling, float pow_exp,
    float qp_asymmetry, float weight_boost_w1, float weight_boost_w2, const double* weight_sum,
    unsigned int n, float* gradient
) {
    const float weight = wrm_loss_weight(loss.target_wrm, weight_boost_w1, weight_boost_w2);
    const float asymmetry = loss.prediction > loss.target ? 1.0F + qp_asymmetry : 1.0F;
    const float absolute_error = fabsf(loss.error);
    const float absolute_power = powf(absolute_error, pow_exp - 1.0F);
    const float signed_power = loss.error < 0.0F ? -absolute_power : absolute_power;
    const float inverse_weight_sum = static_cast<float>(1.0 / *weight_sum);
    const float prediction_gradient = 0.5F * (nnue2score / input_scaling)
        * (loss.q * (1.0F - loss.q) + loss.qm * (1.0F - loss.qm));
    *gradient = (weight * inverse_weight_sum)
        * (asymmetry * pow_exp * signed_power) * prediction_gradient;
    return static_cast<double>(
        asymmetry * powf(absolute_error, pow_exp) * weight
        * static_cast<float>(n) * inverse_weight_sum
    );
}

struct WdlLossRow {
    float gradient;
    float error;
};

static __device__ __forceinline__ WdlLossRow wdl_loss_row(
    float output, float score, float wdl, float per_pos_norm,
    double lambda, float sample_std, unsigned long long sample_key, unsigned int clamp_lambda,
    float scale, unsigned int ignore_draws, unsigned int row
) {
    const float prediction = 1.0F / (1.0F + expf(-(output * scale)));
    const float score_target = 1.0F / (1.0F + expf(-(score * scale)));
    const float lam = wdl_row_lambda(lambda, sample_std, sample_key, clamp_lambda, wdl, ignore_draws, row);
    const float target = lam * wdl + (1.0F - lam) * score_target;
    const float error = prediction - target;
    return {2.0F * error * prediction * (1.0F - prediction) * scale * per_pos_norm, error};
}

extern "C" __global__ void loss_wrm(
    const float* output,
    unsigned long long,
    const float* score,
    unsigned long long,
    const float* wdl,
    unsigned long long,
    float per_pos_norm,
    float* output_gradient,
    unsigned long long,
    double* loss_accumulator,
    unsigned long long,
    double lambda,
    float sample_std,
    unsigned long long sample_key,
    unsigned int clamp_lambda,
    float nnue2score,
    float input_scaling,
    float input_offset,
    float target_offset,
    float target_scaling,
    float pow_exp,
    float qp_asymmetry,
    float weight_boost_w1,
    float weight_boost_w2,
    const double* weight_sum_accumulator,
    unsigned long long,
    unsigned int extended,
    unsigned int ignore_draws,
    unsigned int n
) {
    __shared__ double partial[256];
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int tid = threadIdx.x;
    double contribution = 0.0;

    if (i < n) {
        const auto loss = wrm_loss_row(
            output[i], score[i], wdl[i], lambda, sample_std, sample_key, clamp_lambda,
            nnue2score, input_scaling, input_offset, target_offset, target_scaling, ignore_draws, i);
        if (extended == 0) {
            output_gradient[i] =
                wrm_squared_error_gradient(loss, nnue2score, input_scaling, per_pos_norm);
            contribution = static_cast<double>(loss.error) * static_cast<double>(loss.error);
        } else {
            contribution = wrm_extended_loss(
                loss, nnue2score, input_scaling, pow_exp, qp_asymmetry, weight_boost_w1,
                weight_boost_w2, weight_sum_accumulator, n, &output_gradient[i]);
        }
    }

    partial[tid] = contribution;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(loss_accumulator, partial[0]);
    }
}

extern "C" __global__ void loss_wdl(
    const float* output,
    unsigned long long,
    const float* score,
    unsigned long long,
    const float* wdl,
    unsigned long long,
    float per_pos_norm,
    float* output_gradient,
    unsigned long long,
    double* loss_accumulator,
    unsigned long long,
    double lambda,
    float sample_std,
    unsigned long long sample_key,
    unsigned int clamp_lambda,
    float scale,
    unsigned int ignore_draws,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const auto loss = wdl_loss_row(
        output[i], score[i], wdl[i], per_pos_norm, lambda, sample_std, sample_key, clamp_lambda,
        scale, ignore_draws, i);
    output_gradient[i] = loss.gradient;
    atomicAdd(loss_accumulator, static_cast<double>(loss.error) * static_cast<double>(loss.error));
}

extern "C" __global__ void wrm_weight_sum(
    const float* score,
    unsigned long long,
    double* weight_sum_accumulator,
    unsigned long long,
    float weight_boost_w1,
    float weight_boost_w2,
    float target_offset,
    float target_scaling,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float s = score[i];
    const float target_positive = 1.0F / (1.0F + expf(-((s - target_offset) / target_scaling)));
    const float target_negative = 1.0F / (1.0F + expf(-((-s - target_offset) / target_scaling)));
    const float target_wrm = 0.5F * (1.0F + target_positive - target_negative);
    const float weight = wrm_loss_weight(target_wrm, weight_boost_w1, weight_boost_w2);
    atomicAdd(weight_sum_accumulator, static_cast<double>(weight));
}

extern "C" __global__ void norm_loss_reduce(
    const float* weight,
    unsigned long long,
    float* norms,
    unsigned long long,
    unsigned int n_groups,
    unsigned int group_pitch,
    unsigned int element_stride,
    unsigned int group_length
) {
    const unsigned int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= n_groups) {
        return;
    }
    const unsigned long long base = static_cast<unsigned long long>(group) * group_pitch;
    float sum_squared = 0.0F;
    for (unsigned int position = blockIdx.y; position < group_length; position += gridDim.y) {
        const float value = weight[base + static_cast<unsigned long long>(position) * element_stride];
        sum_squared += value * value;
    }
    if (sum_squared != 0.0F) {
        atomicAdd(norms + group, sum_squared);
    }
}

extern "C" __global__ void bias_grad(
    const float* output_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int output_dimension
) {
    const unsigned long long index = static_cast<unsigned long long>(blockIdx.x) * blockDim.x
        + threadIdx.x;
    const unsigned long long count = static_cast<unsigned long long>(batch) * output_dimension;
    if (index < count) {
        atomicAdd(bias_gradient + index % output_dimension, output_gradient[index]);
    }
}

extern "C" __global__ void norm_loss_finalize(
    float* norms,
    unsigned long long,
    unsigned int n_groups
) {
    const unsigned int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group < n_groups) {
        norms[group] = sqrtf(norms[group]);
    }
}

extern "C" __global__ void norm_loss_finalize_f64(
    const double* sum_squared,
    unsigned long long,
    float* norms,
    unsigned long long,
    unsigned int n_groups
) {
    const unsigned int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group < n_groups) {
        norms[group] = static_cast<float>(sqrt(sum_squared[group]));
    }
}

extern "C" __global__ void norm_loss_apply(
    float* weight,
    unsigned long long,
    const float* norms,
    unsigned long long,
    float factor,
    float learning_rate,
    float epsilon,
    unsigned int n_groups,
    unsigned int group_pitch,
    unsigned int element_stride,
    unsigned int group_length
) {
    const unsigned long long index = static_cast<unsigned long long>(blockIdx.x) * blockDim.x
        + threadIdx.x;
    const unsigned long long count = static_cast<unsigned long long>(n_groups) * group_length;
    if (index >= count) {
        return;
    }
    unsigned int group;
    unsigned int position;
    if (group_pitch == 1) {
        group = static_cast<unsigned int>(index % n_groups);
        position = static_cast<unsigned int>(index / n_groups);
    } else {
        group = static_cast<unsigned int>(index / group_length);
        position = static_cast<unsigned int>(index % group_length);
    }
    const unsigned long long offset = static_cast<unsigned long long>(group) * group_pitch
        + static_cast<unsigned long long>(position) * element_stride;
    const float correction = 2.0F * factor * (1.0F - 1.0F / (norms[group] + epsilon));
    weight[offset] *= 1.0F - learning_rate * correction;
}

__device__ __forceinline__ float native_clamp_unit(float value) {
    return value < 0.0F ? 0.0F : (value > 1.0F ? 1.0F : value);
}

__device__ __forceinline__ float native_clamp_half(float value, unsigned long long* clamps) {
    if (value > 65504.0F) {
        atomicAdd(clamps, 1ULL);
        return 65504.0F;
    }
    if (value < -65504.0F) {
        atomicAdd(clamps, 1ULL);
        return -65504.0F;
    }
    return value;
}

extern "C" __global__ void cast_f32_to_f16(
    const float* source,
    unsigned long long,
    __half* destination,
    unsigned long long,
    unsigned int n,
    unsigned int qat
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        destination[i] = __float2half_rn(ft_qat_mirror(source[i], qat, i));
    }
}

template <typename Output>
__device__ __forceinline__ void native_sparse_ft_forward_fp16(
    const __half* weight,
    const int* indices,
    const int* nonzero_counts,
    Output* output,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    const unsigned int rows_quarter = rows / 4;
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long count = static_cast<unsigned long long>(batch) * rows_quarter;
    if (index >= count) {
        return;
    }
    const unsigned int batch_index = index / rows_quarter;
    const unsigned int row = (index % rows_quarter) * 4;
    float sums[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const unsigned int index_base = batch_index * max_active;
    const int row_nonzero_count = nonzero_counts[batch_index];
    for (int active = 0; active < row_nonzero_count; ++active) {
        const int column = indices[index_base + static_cast<unsigned int>(active)];
        if (column >= 0 && static_cast<unsigned int>(column) < columns) {
            const unsigned long long weight_base =
                static_cast<unsigned long long>(column) * rows + row;
#pragma unroll
            for (unsigned int lane = 0; lane < 4; ++lane) {
                sums[lane] += __half2float(weight[weight_base + lane]);
            }
        }
    }
    const unsigned long long output_base =
        static_cast<unsigned long long>(batch_index) * rows + row;
#pragma unroll
    for (unsigned int lane = 0; lane < 4; ++lane) {
        output[output_base + lane] = sums[lane];
    }
}

template <>
__device__ __forceinline__ void native_sparse_ft_forward_fp16<__half>(
    const __half* weight,
    const int* indices,
    const int* nonzero_counts,
    __half* output,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    const unsigned int rows_quarter = rows / 4;
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long count = static_cast<unsigned long long>(batch) * rows_quarter;
    if (index >= count) {
        return;
    }
    const unsigned int batch_index = index / rows_quarter;
    const unsigned int row = (index % rows_quarter) * 4;
    float sums[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const unsigned int index_base = batch_index * max_active;
    const int row_nonzero_count = nonzero_counts[batch_index];
    for (int active = 0; active < row_nonzero_count; ++active) {
        const int column = indices[index_base + static_cast<unsigned int>(active)];
        if (column >= 0 && static_cast<unsigned int>(column) < columns) {
            const unsigned long long weight_base =
                static_cast<unsigned long long>(column) * rows + row;
#pragma unroll
            for (unsigned int lane = 0; lane < 4; ++lane) {
                sums[lane] += __half2float(weight[weight_base + lane]);
            }
        }
    }
    const unsigned long long output_base =
        static_cast<unsigned long long>(batch_index) * rows + row;
#pragma unroll
    for (unsigned int lane = 0; lane < 4; ++lane) {
        output[output_base + lane] = __float2half_rn(sums[lane]);
    }
}

extern "C" __global__ void sparse_ft_forward_fp16(
    const __half* weight,
    unsigned long long,
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    native_sparse_ft_forward_fp16(
        weight, indices, nonzero_counts, output, batch, rows, columns, max_active
    );
}

extern "C" __global__ void sparse_ft_forward_fp16_out(
    const __half* weight,
    unsigned long long,
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    __half* output,
    unsigned long long,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    native_sparse_ft_forward_fp16(
        weight, indices, nonzero_counts, output, batch, rows, columns, max_active
    );
}

// Sort key that groups positions by king bucket for `sparse_ft_forward*_ordered`. Entry `i < batch`
// is the stm key of position `i`, entry `batch + i` its nstm key offset by `king_buckets`, so one
// counting sort over `2 * king_buckets` bins yields both orders back to back. Base features of one
// king bucket occupy `king_stride` consecutive indices (`piece_inputs`, times the effect bucket
// count when effect buckets expand the index), so the bucket is any base feature of the
// perspective divided by `king_stride`; a position without one goes to the last bucket of its
// perspective.
extern "C" __global__ void ft_king_group_keys(
    const int* stm_indices,
    unsigned long long,
    const int* nstm_indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    int* keys,
    unsigned long long,
    unsigned int batch,
    unsigned int max_active,
    unsigned int king_stride,
    unsigned int king_buckets
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2U * batch) {
        return;
    }
    const unsigned int perspective = i >= batch ? 1U : 0U;
    const unsigned int position = i - perspective * batch;
    const int* indices = perspective == 0U ? stm_indices : nstm_indices;
    const unsigned int base_columns = king_stride * king_buckets;
    const unsigned int index_base = position * max_active;
    const int count = nonzero_counts[position];
    unsigned int piece_column = base_columns;
    for (int active = 0; active < count; ++active) {
        const int column = indices[index_base + static_cast<unsigned int>(active)];
        // Every piece column of one perspective lies in the same king bucket.
        if (column >= 0 && static_cast<unsigned int>(column) < base_columns) {
            piece_column = static_cast<unsigned int>(column);
            break;
        }
    }
    const unsigned int group =
        piece_column < base_columns ? piece_column / king_stride : king_buckets - 1U;
    keys[i] = static_cast<int>(perspective * king_buckets + group);
}

// Loads 4 consecutive FT weights as one vector access. `source` must be aligned to 4 elements.
__device__ __forceinline__ void ft_forward_load4(const float* source, float* values) {
    const float4 packed = *reinterpret_cast<const float4*>(source);
    values[0] = packed.x;
    values[1] = packed.y;
    values[2] = packed.z;
    values[3] = packed.w;
}

// The four `__half` bit patterns arrive as one 8-byte integer load and are converted with
// `__ushort_as_half`, so no integer object is read through a `__half2` pointer.
__device__ __forceinline__ void ft_forward_load4(const __half* source, float* values) {
    const uint2 packed = *reinterpret_cast<const uint2*>(source);
    values[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed.x & 0xffffU)));
    values[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed.x >> 16)));
    values[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed.y & 0xffffU)));
    values[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed.y >> 16)));
}

__device__ __forceinline__ void ft_forward_store(float* destination, float value) {
    *destination = value;
}

__device__ __forceinline__ void ft_forward_store(__half* destination, float value) {
    *destination = __float2half_rn(value);
}

// Neighbors in king order often read the same weight rows. Aligning their warps
// on one column tile lets those reads hit in L1.
template <unsigned Lanes>
__device__ __forceinline__ bool ft_column_tile(unsigned batch, unsigned rows, unsigned& position, unsigned& col) {
    position = blockIdx.x * 8 + threadIdx.x / 32;
    col = (blockIdx.y * 32 + threadIdx.x % 32) * Lanes;
    return position < batch && col < rows;
}

// `sparse_ft_forward*` with positions visited in `order[order_base + j] - order_base` order
// instead of `j`. Each position's sum and output row are the same as the unordered kernels; only
// which positions run concurrently changes. The base features of one king bucket form a
// contiguous block of weight rows, so positions running together under this order draw their rows
// from a few such blocks rather than from the whole table, which gives L2 a chance to reuse them.
template <bool AllowTiles = false, typename Weight, typename Output>
__device__ __forceinline__ void native_sparse_ft_forward_ordered(
    const Weight* weight,
    const int* indices,
    const int* nonzero_counts,
    const int* order,
    unsigned int order_base,
    Output* output,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    unsigned position, row;
    if (AllowTiles && gridDim.y > 1) {
        if (!ft_column_tile<4>(batch, rows, position, row)) return;
    } else {
        const unsigned vectors = rows / 4;
        const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= static_cast<unsigned long long>(batch) * vectors) return;
        position = index / vectors;
        row = (index % vectors) * 4;
    }
    const unsigned batch_index = static_cast<unsigned>(order[order_base + position]) - order_base;
    float sums[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const unsigned int index_base = batch_index * max_active;
    const int row_nonzero_count = nonzero_counts[batch_index];
    for (int active = 0; active < row_nonzero_count; ++active) {
        const int column = indices[index_base + static_cast<unsigned int>(active)];
        if (column >= 0 && static_cast<unsigned int>(column) < columns) {
            // `rows` and `row` are multiples of 4, so `weight_base` keeps the vector load aligned.
            const unsigned long long weight_base =
                static_cast<unsigned long long>(column) * rows + row;
            float values[4];
            ft_forward_load4(weight + weight_base, values);
#pragma unroll
            for (unsigned int lane = 0; lane < 4; ++lane) {
                sums[lane] += values[lane];
            }
        }
    }
    const unsigned long long output_base =
        static_cast<unsigned long long>(batch_index) * rows + row;
#pragma unroll
    for (unsigned int lane = 0; lane < 4; ++lane) {
        ft_forward_store(output + output_base + lane, sums[lane]);
    }
}

extern "C" __global__ void sparse_ft_forward_ordered(
    const float* weight,
    unsigned long long,
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    const int* order,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int order_base,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    native_sparse_ft_forward_ordered(
        weight, indices, nonzero_counts, order, order_base, output, batch, rows, columns,
        max_active
    );
}

extern "C" __global__ void sparse_ft_forward_fp16_ordered(
    const __half* weight,
    unsigned long long,
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    const int* order,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int order_base,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    native_sparse_ft_forward_ordered(
        weight, indices, nonzero_counts, order, order_base, output, batch, rows, columns,
        max_active
    );
}

extern "C" __global__ void sparse_ft_forward_fp16_out_ordered(
    const __half* weight,
    unsigned long long,
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    const int* order,
    unsigned long long,
    __half* output,
    unsigned long long,
    unsigned int order_base,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    native_sparse_ft_forward_ordered<true>(
        weight, indices, nonzero_counts, order, order_base, output, batch, rows, columns,
        max_active
    );
}

extern "C" __global__ void sparse_ft_forward_fp16_out_ordered_wide(
    const __half* weight,
    unsigned long long,
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    const int* order,
    unsigned long long,
    __half* output,
    unsigned long long,
    unsigned int order_base,
    unsigned int batch,
    unsigned int rows,
    unsigned int columns,
    unsigned int max_active
) {
    const unsigned int vectors = rows / 8U;
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned long long>(batch) * vectors) {
        return;
    }
    const unsigned int position = static_cast<unsigned int>(order[order_base + i / vectors]) - order_base;
    const unsigned int row = (i % vectors) * 8U;
    // Both rows and row are multiples of 8, keeping the uint4 loads and stores 16-byte aligned.
    const int* indices_row = indices + static_cast<unsigned long long>(position) * max_active;
    const int count = nonzero_counts[position];
    float sums[8] = {};
    for (int active = 0; active < count; ++active) {
        const int feature = indices_row[active];
        if (static_cast<unsigned int>(feature) < columns) {
            const auto source = weight + static_cast<unsigned long long>(feature) * rows + row;
            const uint4 packed = *reinterpret_cast<const uint4*>(source);
            const unsigned int pairs[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (unsigned int j = 0; j < 4; ++j) {
                sums[2 * j] += __half2float(__ushort_as_half(static_cast<unsigned short>(pairs[j])));
                sums[2 * j + 1] += __half2float(__ushort_as_half(static_cast<unsigned short>(pairs[j] >> 16)));
            }
        }
    }
    auto destination = output + static_cast<unsigned long long>(position) * rows + row;
    unsigned int pairs[4];
#pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
        const unsigned int lo = __half_as_ushort(__float2half_rn(sums[2 * j]));
        const unsigned int hi = __half_as_ushort(__float2half_rn(sums[2 * j + 1]));
        pairs[j] = lo | (hi << 16);
    }
    *reinterpret_cast<uint4*>(destination) = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

template <bool Squared>
__device__ __forceinline__ void native_simple_bias_act_fwd_fp16(
    const __half* ft_output,
    const float* bias,
    float* combined,
    unsigned int combined_stride,
    unsigned int column_offset,
    unsigned int batch,
    unsigned int ft_dimension
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long count = static_cast<unsigned long long>(batch) * ft_dimension;
    if (index >= count) {
        return;
    }
    const unsigned int row = index % ft_dimension;
    const unsigned int batch_index = index / ft_dimension;
    const float activated = native_clamp_unit(__half2float(ft_output[index]) + bias[row]);
    combined[static_cast<unsigned long long>(batch_index) * combined_stride
        + column_offset + row] = Squared ? activated * activated : activated;
}

extern "C" __global__ void simple_bias_act_fwd_fp16_in_crelu(
    const __half* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* combined,
    unsigned long long,
    unsigned int combined_stride,
    unsigned int column_offset,
    unsigned int batch,
    unsigned int ft_dimension
) {
    native_simple_bias_act_fwd_fp16<false>(
        ft_output, bias, combined, combined_stride, column_offset, batch, ft_dimension
    );
}

extern "C" __global__ void simple_bias_act_fwd_fp16_in_screlu(
    const __half* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* combined,
    unsigned long long,
    unsigned int combined_stride,
    unsigned int column_offset,
    unsigned int batch,
    unsigned int ft_dimension
) {
    native_simple_bias_act_fwd_fp16<true>(
        ft_output, bias, combined, combined_stride, column_offset, batch, ft_dimension
    );
}

extern "C" __global__ void ft_post_perspective_fwd_fp16(
    const __half* stm_output,
    unsigned long long,
    const __half* nstm_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* combined,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float scale
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long count = static_cast<unsigned long long>(batch) * ft_dimension;
    if (index >= count) {
        return;
    }
    const unsigned int batch_index = index / ft_dimension;
    const unsigned int row = index % ft_dimension;
    const unsigned int half = ft_dimension / 2;
    const __half* source = row < half ? stm_output : nstm_output;
    const unsigned int pair = row < half ? row : row - half;
    const unsigned long long base = static_cast<unsigned long long>(batch_index) * ft_dimension;
    const float first = native_clamp_unit(__half2float(source[base + pair]) + bias[pair]);
    const float second = native_clamp_unit(
        __half2float(source[base + half + pair]) + bias[half + pair]
    );
    combined[index] = first * second * scale;
}

template <bool Quantize, bool Qa255 = false, bool WriteCombined = true>
__device__ __forceinline__ void ft_post_perspective_fwd_fp16_sorted_impl(
    const __half* stm_output,
    const __half* nstm_output,
    const float* bias,
    const int* inverse_permutation,
    float* combined,
    unsigned int batch,
    unsigned int ft_dimension,
    float scale,
    signed char* levels = nullptr
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long count = static_cast<unsigned long long>(batch) * ft_dimension;
    if (index >= count) {
        return;
    }
    const unsigned int batch_index = index / ft_dimension;
    const unsigned int row = index % ft_dimension;
    const unsigned int half = ft_dimension / 2;
    const __half* source = row < half ? stm_output : nstm_output;
    const unsigned int pair = row < half ? row : row - half;
    const unsigned long long base = static_cast<unsigned long long>(batch_index) * ft_dimension;
    const float first = native_clamp_unit(__half2float(source[base + pair]) + bias[pair]);
    const float second = native_clamp_unit(
        __half2float(source[base + half + pair]) + bias[half + pair]
    );
    const unsigned long long dst = static_cast<unsigned long long>(inverse_permutation[batch_index]) * ft_dimension + row;
    if constexpr (Quantize) {
        const float level = Qa255 ? static_cast<float>(ft_pairwise_qa255_level(first, second))
                                  : activation_level(first * second * scale);
        levels[dst] = static_cast<signed char>(level);
        if constexpr (WriteCombined) {
            combined[dst] = level / 127.0F;
        }
    } else {
        combined[dst] = first * second * scale;
    }
}

extern "C" __global__ void ft_post_perspective_fwd_fp16_sorted(
    const __half* stm_output,
    unsigned long long,
    const __half* nstm_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const int* inverse_permutation,
    unsigned long long,
    float* combined,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float scale
) {
    ft_post_perspective_fwd_fp16_sorted_impl<false>(stm_output, nstm_output, bias, inverse_permutation, combined, batch, ft_dimension, scale);
}

// `ft_post_perspective_fwd_fp16_qat_qa255_sorted` for activations stored as levels of 1/255.
// Each thread writes four columns, so half of `ft_dimension` must be a multiple of four.
extern "C" __global__ void ft_post_perspective_fwd_u8_sorted(
    const unsigned char* stm_output, unsigned long long,
    const unsigned char* nstm_output, unsigned long long,
    const int* inverse_permutation, unsigned long long,
    float* combined, unsigned long long,
    signed char* levels, unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    unsigned int write_combined
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int stride = ft_dimension / 4;
    const unsigned int batch_index = index / stride;
    if (batch_index >= batch) {
        return;
    }
    const unsigned int row = (index % stride) * 4;
    const unsigned int half = ft_dimension / 2;
    const unsigned char* source = (row < half ? stm_output : nstm_output) +
        static_cast<unsigned long long>(batch_index) * ft_dimension + row % half;
    const uchar4 first = *reinterpret_cast<const uchar4*>(source);
    const uchar4 second = *reinterpret_cast<const uchar4*>(source + half);
    const uchar4 level = make_uchar4(
        (first.x * second.x) >> 9, (first.y * second.y) >> 9,
        (first.z * second.z) >> 9, (first.w * second.w) >> 9);
    const unsigned long long dst =
        static_cast<unsigned long long>(inverse_permutation[batch_index]) * ft_dimension + row;
    *reinterpret_cast<uchar4*>(levels + dst) = level;
    if (write_combined) {
        *reinterpret_cast<float4*>(combined + dst) = make_float4(
            level.x / 127.0F, level.y / 127.0F, level.z / 127.0F, level.w / 127.0F);
    }
}

extern "C" __global__ void ft_post_perspective_fwd_fp16_qat_sorted(
    const __half* stm_output,
    unsigned long long,
    const __half* nstm_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const int* inverse_permutation,
    unsigned long long,
    float* combined,
    unsigned long long,
    signed char* levels, unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float scale
) {
    ft_post_perspective_fwd_fp16_sorted_impl<true>(stm_output, nstm_output, bias, inverse_permutation, combined, batch, ft_dimension, scale, levels);
}

extern "C" __global__ void ft_post_perspective_fwd_fp16_qat_qa255_sorted(
    const __half* stm_output,
    unsigned long long,
    const __half* nstm_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const int* inverse_permutation,
    unsigned long long,
    float* combined,
    unsigned long long,
    signed char* levels, unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float scale
) {
    ft_post_perspective_fwd_fp16_sorted_impl<true, true>(stm_output, nstm_output, bias, inverse_permutation, combined, batch, ft_dimension, scale, levels);
}

// `ft_post_perspective_fwd_fp16_qat_sorted` and `ft_post_perspective_fwd_fp16_qat_qa255_sorted`
// without the floating copy of the levels.
extern "C" __global__ void ft_post_perspective_fwd_fp16_qat_levels_sorted(
    const __half* stm_output, unsigned long long,
    const __half* nstm_output, unsigned long long,
    const float* bias, unsigned long long,
    const int* inverse_permutation, unsigned long long,
    signed char* levels, unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float scale
) {
    ft_post_perspective_fwd_fp16_sorted_impl<true, false, false>(stm_output, nstm_output, bias, inverse_permutation, nullptr, batch, ft_dimension, scale, levels);
}

extern "C" __global__ void ft_post_perspective_fwd_fp16_qat_qa255_levels_sorted(
    const __half* stm_output, unsigned long long,
    const __half* nstm_output, unsigned long long,
    const float* bias, unsigned long long,
    const int* inverse_permutation, unsigned long long,
    signed char* levels, unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float scale
) {
    ft_post_perspective_fwd_fp16_sorted_impl<true, true, false>(stm_output, nstm_output, bias, inverse_permutation, nullptr, batch, ft_dimension, scale, levels);
}

template <bool Squared>
__device__ __forceinline__ void native_simple_act_grad_to_fp16(
    const __half* ft_output,
    const float* bias,
    const float* combined_gradient,
    unsigned int combined_stride,
    unsigned int column_offset,
    __half* ft_gradient,
    unsigned long long* clamp_counter,
    unsigned int batch,
    unsigned int ft_dimension,
    float gradient_scale
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long count = static_cast<unsigned long long>(batch) * ft_dimension;
    if (index >= count) {
        return;
    }
    const unsigned int row = index % ft_dimension;
    const unsigned int batch_index = index / ft_dimension;
    const float x = __half2float(ft_output[index]) + bias[row];
    const float activated = native_clamp_unit(x);
    const float derivative = Squared
        ? (activated > 0.0F && activated < 1.0F ? 2.0F * activated : 0.0F)
        : (x > 0.0F && x < 1.0F ? 1.0F : 0.0F);
    const float upstream = combined_gradient[
        static_cast<unsigned long long>(batch_index) * combined_stride + column_offset + row
    ];
    const float scaled = upstream * derivative * gradient_scale;
    ft_gradient[index] = __float2half_rn(native_clamp_half(scaled, clamp_counter));
}

extern "C" __global__ void simple_act_grad_to_fp16_crelu_with_scale(
    const __half* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const float* combined_gradient,
    unsigned long long,
    unsigned int combined_stride,
    unsigned int column_offset,
    __half* ft_gradient,
    unsigned long long,
    unsigned long long* clamp_counter,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float gradient_scale
) {
    native_simple_act_grad_to_fp16<false>(
        ft_output, bias, combined_gradient, combined_stride, column_offset, ft_gradient,
        clamp_counter, batch, ft_dimension, gradient_scale
    );
}

extern "C" __global__ void simple_act_grad_to_fp16_screlu_with_scale(
    const __half* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const float* combined_gradient,
    unsigned long long,
    unsigned int combined_stride,
    unsigned int column_offset,
    __half* ft_gradient,
    unsigned long long,
    unsigned long long* clamp_counter,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float gradient_scale
) {
    native_simple_act_grad_to_fp16<true>(
        ft_output, bias, combined_gradient, combined_stride, column_offset, ft_gradient,
        clamp_counter, batch, ft_dimension, gradient_scale
    );
}

extern "C" __global__ void ft_post_perspective_grad_fp16(
    const float* combined_gradient,
    unsigned long long,
    const __half* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    __half* ft_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned long long* clamp_counter,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    unsigned int combined_offset,
    unsigned int combined_stride,
    float scale,
    float gradient_scale
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int half = ft_dimension / 2;
    const unsigned long long count = static_cast<unsigned long long>(batch) * half;
    if (index >= count) {
        return;
    }
    const unsigned int batch_index = index / half;
    const unsigned int pair = index % half;
    const float upstream = combined_gradient[
        static_cast<unsigned long long>(batch_index) * combined_stride + combined_offset + pair
    ];
    const unsigned long long base = static_cast<unsigned long long>(batch_index) * ft_dimension;
    const float x_first = __half2float(ft_output[base + pair]) + bias[pair];
    const float x_second = __half2float(ft_output[base + half + pair]) + bias[half + pair];
    const float first = native_clamp_unit(x_first);
    const float second = native_clamp_unit(x_second);
    const float first_gradient = x_first > 0.0F && x_first < 1.0F
        ? upstream * second * scale : 0.0F;
    const float second_gradient = x_second > 0.0F && x_second < 1.0F
        ? upstream * first * scale : 0.0F;
    ft_gradient[base + pair] = __float2half_rn(native_clamp_half(
        first_gradient * gradient_scale, clamp_counter
    ));
    ft_gradient[base + half + pair] = __float2half_rn(native_clamp_half(
        second_gradient * gradient_scale, clamp_counter
    ));
    atomicAdd(bias_gradient + pair, first_gradient);
    atomicAdd(bias_gradient + half + pair, second_gradient);
}

extern "C" __global__ void simple_bias_grad_dual_fp16(
    const __half* stm_gradient,
    unsigned long long,
    const __half* nstm_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    float inverse_gradient_scale,
    unsigned int items
) {
    const unsigned int output = blockIdx.y * blockDim.x + threadIdx.x;
    if (output >= ft_dimension) {
        return;
    }
    const unsigned int start = blockIdx.x * items;
    const unsigned int end = min(start + items, batch);
    float sum = 0.0F;
    for (unsigned int position = start; position < end; ++position) {
        const unsigned long long index =
            static_cast<unsigned long long>(position) * ft_dimension + output;
        sum += __half2float(stm_gradient[index]) * inverse_gradient_scale
            + __half2float(nstm_gradient[index]) * inverse_gradient_scale;
    }
    atomicAdd(bias_gradient + output, sum);
}

template <unsigned Count, typename Load, typename Accumulate>
__device__ __forceinline__ void gather_fp16_group(
    const unsigned* positions, unsigned begin, Load load, Accumulate accumulate
) {
    unsigned indices[Count];
    decltype(load(0U)) values[Count];
    // Issue independent loads before consuming them so memory latency can overlap.
#pragma unroll
    for (unsigned i = 0; i < Count; ++i) indices[i] = positions[begin + i];
#pragma unroll
    for (unsigned i = 0; i < Count; ++i) values[i] = load(indices[i]);
#pragma unroll
    for (unsigned i = 0; i < Count; ++i) accumulate(i, values[i]);
}

// Sums the f16 gradients of `Columns` adjacent columns `row .. row + Columns` of one feature.
// Each column keeps its own four interleaved partial sums, so the result per cell does not depend
// on `Columns`; `Columns == 2` reads both halves with one 4-byte load.
template <bool Add, unsigned int Columns>
__device__ __forceinline__ void gather_feature_gradient_fp16_columns(
    const __half* output_gradient,
    const unsigned int* positions,
    unsigned int start,
    unsigned int end,
    float* weight_gradient,
    unsigned int feature,
    unsigned int row,
    unsigned int ft_output,
    float inverse_gradient_scale
) {
    float sums[4][Columns] = {};
    const __half* column = output_gradient + row;
    auto load = [&](unsigned int position) {
        const __half* source = column + static_cast<unsigned long long>(position) * ft_output;
        if constexpr (Columns == 2) {
            return *reinterpret_cast<const unsigned int*>(source);
        } else {
            return *source;
        }
    };
    auto accumulate = [&](unsigned int i, auto value) {
        const unsigned int slot = i % 4;
        if constexpr (Columns == 2) {
            sums[slot][0] += __half2float(__ushort_as_half(static_cast<unsigned short>(value)));
            sums[slot][1] += __half2float(__ushort_as_half(static_cast<unsigned short>(value >> 16)));
        } else {
            sums[slot][0] += __half2float(value);
        }
    };
    unsigned int i = start;
    // Both group sizes preserve the four interleaved sums. The final 0–3 entries go to slot zero.
#pragma unroll 1
    for (; end - i >= 12; i += 12) gather_fp16_group<12>(positions, i, load, accumulate);
#pragma unroll 1
    for (; end - i >= 4; i += 4) gather_fp16_group<4>(positions, i, load, accumulate);
    for (; i < end; ++i) accumulate(0, load(positions[i]));
#pragma unroll
    for (unsigned int column = 0; column < Columns; ++column) {
        const float sum = (sums[0][column] + sums[1][column]) + (sums[2][column] + sums[3][column]);
        const unsigned long long output_index =
            static_cast<unsigned long long>(feature) * ft_output + row + column;
        const float scaled = sum * inverse_gradient_scale;
        if (Add) {
            if (sum != 0.0F) {
                atomicAdd(weight_gradient + output_index, scaled);
            }
        } else {
            weight_gradient[output_index] = scaled;
        }
    }
}

// Each thread covers `ft_output / (gridDim.y * blockDim.x)` adjacent columns: 2 when the grid
// spans the columns with half as many threads (the native launch, 64 x 2 blocks over
// `ft_output / 128` slices), otherwise 1. Narrow slices keep the in-flight gradient rows in L2.
template <bool Add>
__device__ __forceinline__ void native_gather_and_sum_per_feature_fp16(
    const __half* output_gradient,
    const unsigned int* positions,
    const unsigned int* offsets,
    float* weight_gradient,
    const unsigned int* active_rows,
    unsigned int n_features,
    unsigned int ft_output,
    float inverse_gradient_scale
) {
    const bool pairs = ft_output / (gridDim.y * blockDim.x) == 2U;
    const unsigned int feature = blockIdx.x * blockDim.y + threadIdx.y;
    const unsigned int row = (blockIdx.y * blockDim.x + threadIdx.x) * (pairs ? 2U : 1U);
    if (feature >= n_features || row >= ft_output) {
        return;
    }
    if (active_rows != nullptr && active_rows[feature] == 0U) {
        return;
    }
    const unsigned int start = offsets[feature];
    const unsigned int end = offsets[feature + 1];
    if (pairs) {
        gather_feature_gradient_fp16_columns<Add, 2>(
            output_gradient, positions, start, end, weight_gradient, feature, row, ft_output,
            inverse_gradient_scale
        );
    } else {
        gather_feature_gradient_fp16_columns<Add, 1>(
            output_gradient, positions, start, end, weight_gradient, feature, row, ft_output,
            inverse_gradient_scale
        );
    }
}

extern "C" __global__ void gather_and_sum_per_feature_overwrite_fp16(
    const __half* output_gradient,
    unsigned long long,
    const unsigned int* positions,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    unsigned int n_features,
    unsigned int ft_output,
    float inverse_gradient_scale
) {
    native_gather_and_sum_per_feature_fp16<false>(
        output_gradient, positions, offsets, weight_gradient, nullptr, n_features, ft_output,
        inverse_gradient_scale
    );
}

extern "C" __global__ void gather_and_sum_per_feature_overwrite_fp16_active(
    const __half* output_gradient,
    unsigned long long,
    const unsigned int* positions,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    const unsigned int* active_rows,
    unsigned long long,
    unsigned int n_features,
    unsigned int ft_output,
    float inverse_gradient_scale
) {
    native_gather_and_sum_per_feature_fp16<false>(
        output_gradient, positions, offsets, weight_gradient, active_rows, n_features, ft_output,
        inverse_gradient_scale
    );
}

extern "C" __global__ void gather_and_sum_per_feature_add_fp16(
    const __half* output_gradient,
    unsigned long long,
    const unsigned int* positions,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    unsigned int n_features,
    unsigned int ft_output,
    float inverse_gradient_scale
) {
    native_gather_and_sum_per_feature_fp16<true>(
        output_gradient, positions, offsets, weight_gradient, nullptr, n_features, ft_output,
        inverse_gradient_scale
    );
}

template <bool HalfState, bool Mirror, bool Observe = false>
__device__ __forceinline__ void native_radam_step_fp16(
    float* weights,
    void* momentum_storage,
    void* velocity_storage,
    float* gradient,
    __half* mirror,
    float learning_rate,
    float step_size,
    int use_variance_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    float momentum_scale,
    float velocity_scale,
    unsigned int n,
    const unsigned int* sample_indices = nullptr,
    unsigned int sample_count = 0,
    float* observations = nullptr, unsigned int qat = 0
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float* record = nullptr;
    if (Observe) {
        unsigned int lo = 0, hi = sample_count;
        while (lo < hi) {
            const unsigned int mid = lo + (hi - lo) / 2;
            if (sample_indices[mid] < i) lo = mid + 1;
            else hi = mid;
        }
        if (lo < sample_count && sample_indices[lo] == i) {
            record = observations + lo * 13;
            record[0] = HalfState ? __half2float(static_cast<__half*>(momentum_storage)[i])
                                 : static_cast<float*>(momentum_storage)[i];
            record[3] = HalfState ? __half2float(static_cast<__half*>(velocity_storage)[i])
                                 : static_cast<float*>(velocity_storage)[i];
            record[6] = weights[i];
            record[8] = gradient[i];
        }
    }
    const float g = gradient[i];
    const float rate = learning_rate * step_size;
    float p = weights[i] * (1.0F - decay * rate);
    float momentum;
    float velocity;
    if (HalfState) {
        __half* momentum_half = static_cast<__half*>(momentum_storage);
        __half* velocity_half = static_cast<__half*>(velocity_storage);
        const float previous_momentum = __half2float(momentum_half[i]) / momentum_scale;
        const float previous_velocity = __half2float(velocity_half[i]) / velocity_scale;
        momentum = beta1 * previous_momentum + (1.0F - beta1) * g;
        velocity = beta2 * previous_velocity + (1.0F - beta2) * g * g;
        float stored_momentum = momentum * momentum_scale;
        stored_momentum = stored_momentum > 65504.0F
            ? 65504.0F : (stored_momentum < -65504.0F ? -65504.0F : stored_momentum);
        float stored_velocity = velocity * velocity_scale;
        // Comparison-based clamping preserves NaN like the cuda-oxide if-else lowering.
        stored_velocity = stored_velocity > 65504.0F ? 65504.0F : stored_velocity;
        momentum_half[i] = __float2half_rn(stored_momentum);
        velocity_half[i] = __float2half_rn(stored_velocity);
    } else {
        float* momentum_float = static_cast<float*>(momentum_storage);
        float* velocity_float = static_cast<float*>(velocity_storage);
        momentum = beta1 * momentum_float[i] + (1.0F - beta1) * g;
        velocity = beta2 * velocity_float[i] + (1.0F - beta2) * g * g;
        momentum_float[i] = momentum;
        velocity_float[i] = velocity;
    }
    float value = momentum;
    if (use_variance_denom != 0) {
        value /= sqrtf(velocity) + epsilon;
    }
    p -= rate * value;
    p = p < min_weight ? min_weight : (p > max_weight ? max_weight : p);
    weights[i] = p;
    if (Observe && record != nullptr) {
        record[1] = momentum * momentum_scale;
        record[2] = HalfState ? __half2float(static_cast<__half*>(momentum_storage)[i]) : momentum;
        record[4] = velocity * velocity_scale;
        record[5] = HalfState ? __half2float(static_cast<__half*>(velocity_storage)[i]) : velocity;
        record[7] = p;
    }
    if (Mirror) {
        mirror[i] = __float2half_rn(ft_qat_mirror(p, qat, i));
    }
}

extern "C" __global__ void precision_radam_step(
    float* weights, unsigned long long,
    void* momentum, unsigned long long,
    void* velocity, unsigned long long,
    float* gradient, unsigned long long,
    __half* mirror, unsigned long long,
    const unsigned int* indices, unsigned long long,
    float* observations, unsigned long long,
    float learning_rate, float step_size, int denom, float decay, float beta1, float beta2,
    float epsilon, float min_weight, float max_weight, float m_scale, float v_scale,
    unsigned int n, unsigned int samples, int half_state, int write_mirror,
    unsigned int qat
) {
    if (half_state) {
        if (write_mirror) {
            native_radam_step_fp16<true, true, true>(weights, momentum, velocity, gradient, mirror,
                learning_rate, step_size, denom, decay, beta1, beta2, epsilon, min_weight, max_weight,
                m_scale, v_scale, n, indices, samples, observations, qat);
        } else {
            native_radam_step_fp16<true, false, true>(weights, momentum, velocity, gradient, mirror,
                learning_rate, step_size, denom, decay, beta1, beta2, epsilon, min_weight, max_weight,
                m_scale, v_scale, n, indices, samples, observations, qat);
        }
    } else {
        if (write_mirror) {
            native_radam_step_fp16<false, true, true>(weights, momentum, velocity, gradient, mirror,
                learning_rate, step_size, denom, decay, beta1, beta2, epsilon, min_weight, max_weight,
                1.0F, 1.0F, n, indices, samples, observations, qat);
        } else {
            native_radam_step_fp16<false, false, true>(weights, momentum, velocity, gradient, mirror,
                learning_rate, step_size, denom, decay, beta1, beta2, epsilon, min_weight, max_weight,
                1.0F, 1.0F, n, indices, samples, observations, qat);
        }
    }
}

extern "C" __global__ void precision_snapshot(
    const float* weights, unsigned long long,
    const __half* mirror, unsigned long long,
    const unsigned int* indices, unsigned long long,
    float* observations, unsigned long long,
    unsigned int samples, unsigned int base_elements, int has_mirror, int after
) {
    const unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= samples) return;
    const unsigned int i = indices[k];
    observations[k * 13 + (after ? 9 : 12)] = weights[i];
    if (has_mirror && i < base_elements) {
        observations[k * 13 + (after ? 11 : 10)] = __half2float(mirror[i]);
    }
}

extern "C" __global__ void radam_step_fp16_mirror(
    float* weights,
    unsigned long long,
    float* momentum,
    unsigned long long,
    float* velocity,
    unsigned long long,
    float* gradient,
    unsigned long long,
    __half* mirror,
    unsigned long long,
    float learning_rate,
    float step_size,
    int use_variance_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    unsigned int n,
    unsigned int qat
) {
    native_radam_step_fp16<false, true>(
        weights, momentum, velocity, gradient, mirror, learning_rate, step_size,
        use_variance_denom, decay, beta1, beta2, epsilon, min_weight, max_weight,
        1.0F, 1.0F, n, nullptr, 0, nullptr, qat
    );
}

extern "C" __global__ void radam_step_f16state(
    float* weights,
    unsigned long long,
    __half* momentum,
    unsigned long long,
    __half* velocity,
    unsigned long long,
    float* gradient,
    unsigned long long,
    float learning_rate,
    float step_size,
    int use_variance_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    float momentum_scale,
    float velocity_scale,
    unsigned int n
) {
    native_radam_step_fp16<true, false>(
        weights, momentum, velocity, gradient, nullptr, learning_rate, step_size,
        use_variance_denom, decay, beta1, beta2, epsilon, min_weight, max_weight,
        momentum_scale, velocity_scale, n
    );
}

extern "C" __global__ void radam_step_f16state_mirror(
    float* weights,
    unsigned long long,
    __half* momentum,
    unsigned long long,
    __half* velocity,
    unsigned long long,
    float* gradient,
    unsigned long long,
    __half* mirror,
    unsigned long long,
    float learning_rate,
    float step_size,
    int use_variance_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    float momentum_scale,
    float velocity_scale,
    unsigned int n,
    unsigned int qat
) {
    native_radam_step_fp16<true, true>(
        weights, momentum, velocity, gradient, mirror, learning_rate, step_size,
        use_variance_denom, decay, beta1, beta2, epsilon, min_weight, max_weight,
        momentum_scale, velocity_scale, n, nullptr, 0, nullptr, qat
    );
}

extern "C" __global__ void ranger_lookahead_lerp_fp16_mirror(
    float* weights,
    unsigned long long,
    float* slow_weights,
    unsigned long long,
    __half* mirror,
    unsigned long long,
    float alpha,
    unsigned int n,
    unsigned int qat
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = alpha * weights[i] + (1.0F - alpha) * slow_weights[i];
        weights[i] = value;
        slow_weights[i] = value;
        mirror[i] = __float2half_rn(ft_qat_mirror(value, qat, i));
    }
}

__device__ __forceinline__ void ft_optimizer_store4(float* destination, const float* values) {
    *reinterpret_cast<float4*>(destination) = make_float4(values[0], values[1], values[2], values[3]);
}

__device__ __forceinline__ void ft_optimizer_store4(__half* destination, const float* values) {
    const unsigned int h0 = __half_as_ushort(__float2half_rn(values[0]));
    const unsigned int h1 = __half_as_ushort(__float2half_rn(values[1]));
    const unsigned int h2 = __half_as_ushort(__float2half_rn(values[2]));
    const unsigned int h3 = __half_as_ushort(__float2half_rn(values[3]));
    *reinterpret_cast<uint2*>(destination) = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
}

// Must match the host FT_FUSED_BLOCK_THREADS so the launch respects this register bound.
#define FT_FUSED_BLOCK_THREADS 64

// A window of k steps whose gradients g_1..g_k are known only by their sum G. The first moment
// assumes G was spread evenly: m <- momentum_keep * m + momentum_gain * G, and the weights move
// by rate * (step_momentum * m + step_gradient * G), the sum of the k first moments. G * G stands
// for the sum of squares, which holds on average for independent zero-mean gradients.
struct FtUpdateWindow {
    float momentum_keep;
    float momentum_gain;
    float velocity_keep;
    float step_momentum;
    float step_gradient;
    float rate;
    float weight_scale;
};
static_assert(sizeof(FtUpdateWindow) == 28);

// The stored moments of real row `r` are those after step `row_steps[r]`. Up to `step`, the last
// step before this update, the row had no gradient, so they only decayed.
struct FtIdleMoments {
    const unsigned int* row_steps;
    unsigned int step;
    float log2_beta1;
    float log2_beta2;
    unsigned int padding;
};
static_assert(sizeof(FtIdleMoments) == 24);

__device__ __forceinline__ float ft_idle_decay(unsigned int steps, float log2_beta) {
    return steps == 0U ? 1.0F : exp2f(static_cast<float>(steps) * log2_beta);
}

// One pass over FT master weights in `[element_begin, element_end)`: optional norm-loss
// scaling, the RAdam step, optional Ranger lookahead and an optional forward copy. Each element
// repeats the arithmetic of `norm_loss_apply`, `radam_step` / `native_radam_step_fp16`,
// `ranger_lookahead_lerp` and `ft_fold_virtual*` in that order, so the result matches running
// those kernels back to back. `norms` holds the per-column L2 norms of the weights before this
// step. A factorizer comb reads virtual rows from `output_weights`, so the caller must finish the
// virtual-row range before launching the real-row range with a comb output.
//
// Each thread updates four adjacent columns of a row with vector accesses. The grid stride
// in elements is gridDim.x * blockDim.x * 4, a multiple of `ft_out`, so lane l stays on
// column `column + l`. Each lane keeps its own float partial sum and issues one double atomic
// to `column_sum_squared[column + l]` (zeroed by the caller) when the sum is nonzero, so the
// next step's norms need no separate pass over the weights. The accumulator is `double` because
// each column receives one atomic per contributing lane; `float` atomics in that order lose
// about an order of magnitude more precision than `norm_loss_reduce`.
//
// With the active-row mask, rows below `active_row_count` whose `active_rows` entry is zero take
// a zero gradient without reading `gradient`, and their gradient storage is left untouched: the
// masked backward gather skips them, so they hold stale values. Rows at or above
// `active_row_count` (factorizer virtual rows) always read the gradient.
//
// The updated weights go to `output_weights`, which is `weights` or a separate buffer. Factorizer
// partners are read from it too, so that they are the updated virtual rows.
//
// flags: bit 0 = FP16 moment storage, bit 1 = norm-loss, bit 2 = lookahead,
// bit 3 = active-row mask, bits 4..5 = forward output (0 none, 1 FP16 mirror, 2 FP16 comb,
// 3 FP32 comb), bit 6 = norm accumulation, bit 7 = packed fold,
// bit 8 = FT QAT, bit 9 = Threat rows for QAT, bit 10 = scale 255, bit 11 = clamped int8 output,
// bit 12 = do not store the slow weights, which a lookahead makes equal to the new weights.
// A 16-block residency target caps register pressure to avoid local-memory spills.
// `kWindowed` treats `gradient` as the sum over a window of steps and applies `window` in
// place of the single-step norm-loss, decay and moment factors; `norms` then holds the
// per-column products of the window's norm-loss factors.
// `kIdleMoments` takes only real rows with the active-row mask. It leaves the stored moments of
// rows without a gradient as they are and decays them by the elapsed steps when it reads them.
// Below a decay of 2^-30 such a row's momentum no longer moves a weight and is not read either.
template <bool kWindowed, bool kIdleMoments = false>
__device__ __forceinline__ void ft_fused_optimizer_body(
    float* weights,
    void* momentum_storage,
    void* velocity_storage,
    const float* gradient,
    float* slow_weights,
    float* output_weights,
    const float* norms,
    double* column_sum_squared,
    const unsigned int* active_rows,
    unsigned long long active_row_count,
    unsigned int active_row_base,
    void* forward_output,
    const unsigned int* fold_rows,
    unsigned long long fold_rows_len,
    const unsigned int* extra_partners,
    unsigned long long extra_base,
    unsigned long long ft_bounds,
    unsigned int ft_out,
    unsigned int norm_width,
    unsigned int piece_inputs,
    unsigned int effect_bucket_factorize,
    unsigned long long element_begin,
    unsigned long long element_end,
    float norm_learning_rate,
    float norm_factor,
    float norm_epsilon,
    float learning_rate,
    float step_size,
    int use_variance_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    float momentum_scale,
    float velocity_scale,
    float lookahead_alpha,
    unsigned int flags,
    const FtUpdateWindow& window = {},
    const FtIdleMoments& idle_moments = {}
) {
    const bool half_state = (flags & 1U) != 0;
    const unsigned int output_mode = (flags >> 4) & 3U;
    const bool accumulate_norms = (flags & 64U) != 0;
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x * 4U;
    const unsigned long long first = element_begin
        + (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 4U;
    const unsigned int column = static_cast<unsigned int>((first - element_begin) % ft_out);
    const unsigned int norm_column = column < ft_out / 2U
        ? column : norm_width / 2U + column - ft_out / 2U;
    // The row base maps each launch's local rows to the active mask and fold partners.
    unsigned long long row = (first - element_begin) / ft_out + active_row_base;
    const unsigned long long row_stride = stride / ft_out;
    if (first >= element_end) {
        return;
    }
    float norm_scale[4];
    if ((flags & 2U) != 0) {
        #pragma unroll
        for (unsigned int lane = 0; lane < 4; ++lane) {
            if constexpr (kWindowed) {
                norm_scale[lane] = norms[norm_column + lane];
                continue;
            }
            const float correction = 2.0F * norm_factor *
                (1.0F - 1.0F / (norms[norm_column + lane] + norm_epsilon));
            norm_scale[lane] = 1.0F - norm_learning_rate * correction;
        }
    }
    float thread_sum_squared[4] = {};
    for (unsigned long long i = first; i < element_end; i += stride, row += row_stride) {
        const bool gradient_live = (flags & 8U) == 0 || row >= active_row_count
            || active_rows[row] != 0U;
        float idle_keep1 = 1.0F;
        float idle_keep2 = 1.0F;
        bool moments_live = true;
        if constexpr (kIdleMoments) {
            const unsigned int idle = idle_moments.step - idle_moments.row_steps[row];
            idle_keep1 = ft_idle_decay(idle, idle_moments.log2_beta1);
            idle_keep2 = ft_idle_decay(idle, idle_moments.log2_beta2);
            moments_live = gradient_live || idle_keep1 >= 0x1p-30F;
        }
        float w4[4], g4[4] = {}, m4[4], v4[4], slow4[4];
        ft_forward_load4(weights + i, w4);
        if (gradient_live) {
            ft_forward_load4(gradient + i, g4);
        }
        if (!moments_live) {
            #pragma unroll
            for (unsigned int lane = 0; lane < 4; ++lane) {
                m4[lane] = v4[lane] = 0.0F;
            }
        } else if (half_state) {
            ft_forward_load4(static_cast<const __half*>(momentum_storage) + i, m4);
            ft_forward_load4(static_cast<const __half*>(velocity_storage) + i, v4);
        } else {
            ft_forward_load4(static_cast<const float*>(momentum_storage) + i, m4);
            ft_forward_load4(static_cast<const float*>(velocity_storage) + i, v4);
        }
        if constexpr (kIdleMoments) {
            #pragma unroll
            for (unsigned int lane = 0; lane < 4; ++lane) {
                m4[lane] *= idle_keep1;
                v4[lane] *= idle_keep2;
            }
        }
        if ((flags & 4U) != 0) {
            ft_forward_load4(slow_weights + i, slow4);
        }
        #pragma unroll
        for (unsigned int lane = 0; lane < 4; ++lane) {
            float w = w4[lane];
            if ((flags & 2U) != 0) {
                w *= norm_scale[lane];
            }

            const float g = g4[lane];
            const float rate = kWindowed ? window.rate : learning_rate * step_size;
            float p = w * (kWindowed ? window.weight_scale : 1.0F - decay * rate);
            const float keep1 = kWindowed ? window.momentum_keep : beta1;
            const float gain1 = kWindowed ? window.momentum_gain : 1.0F - beta1;
            const float keep2 = kWindowed ? window.velocity_keep : beta2;
            float momentum;
            float velocity;
            float step_value = 0.0F;
            if (half_state) {
                const float previous_momentum = m4[lane] / momentum_scale;
                const float previous_velocity = v4[lane] / velocity_scale;
                momentum = keep1 * previous_momentum + gain1 * g;
                velocity = keep2 * previous_velocity + (1.0F - beta2) * g * g;
                if (kWindowed) {
                    step_value = window.step_momentum * previous_momentum + window.step_gradient * g;
                }
                float stored_momentum = momentum * momentum_scale;
                stored_momentum = stored_momentum > 65504.0F
                    ? 65504.0F : (stored_momentum < -65504.0F ? -65504.0F : stored_momentum);
                float stored_velocity = velocity * velocity_scale;
                stored_velocity = stored_velocity > 65504.0F ? 65504.0F : stored_velocity;
                m4[lane] = stored_momentum;
                v4[lane] = stored_velocity;
            } else {
                momentum = keep1 * m4[lane] + gain1 * g;
                velocity = keep2 * v4[lane] + (1.0F - beta2) * g * g;
                if (kWindowed) {
                    step_value = window.step_momentum * m4[lane] + window.step_gradient * g;
                }
                m4[lane] = momentum;
                v4[lane] = velocity;
            }
            float value = kWindowed ? step_value : momentum;
            if (use_variance_denom != 0) {
                value /= sqrtf(velocity) + epsilon;
            }
            p -= rate * value;
            p = p < min_weight ? min_weight : (p > max_weight ? max_weight : p);

            if ((flags & 4U) != 0) {
                p = lookahead_alpha * p + (1.0F - lookahead_alpha) * slow4[lane];
                slow4[lane] = p;
            }
            w4[lane] = p;
            thread_sum_squared[lane] += p * p;
        }
        ft_optimizer_store4(output_weights + i, w4);
        if (kIdleMoments && !gradient_live) {
            // The stored moments stay valid for the step in `row_steps`.
        } else if (half_state) {
            ft_optimizer_store4(static_cast<__half*>(momentum_storage) + i, m4);
            ft_optimizer_store4(static_cast<__half*>(velocity_storage) + i, v4);
        } else {
            ft_optimizer_store4(static_cast<float*>(momentum_storage) + i, m4);
            ft_optimizer_store4(static_cast<float*>(velocity_storage) + i, v4);
        }
        if ((flags & 4U) != 0 && (flags & 4096U) == 0) {
            ft_optimizer_store4(slow_weights + i, slow4);
        }
        // Packed launches pass a row-to-partner map and a virtual block offset.
        const unsigned long long partner = output_mode >= 2U && piece_inputs != 0
            ? ((flags & 128U) != 0
                ? ft_bounds + static_cast<unsigned long long>(fold_rows[row]) * ft_out + column
                : ft_fold_partner_index(row, column, fold_rows, fold_rows_len,
                    static_cast<unsigned int>(ft_bounds), static_cast<unsigned int>(ft_bounds >> 32),
                    ft_out, piece_inputs, effect_bucket_factorize))
            : ~0ULL;
        float partner4[4] = {};
        if (partner != ~0ULL) {
            ft_forward_load4(output_weights + partner, partner4);
            if (extra_base != 0) {
                // Piece rows share one king factor, Threat rows share three square factors.
                // Pin and hand rows can lack the entire group.
                const unsigned count = active_row_base == 0 ? 1U : 3U;
                const auto* groups = extra_partners + (row - active_row_base) * count;
                if (groups[0] != ~0U) {
                    for (unsigned j = 0; j < count; ++j) {
                        const auto offset = static_cast<unsigned long long>(groups[j]) * ft_out;
                        float extra4[4];
                        ft_forward_load4(output_weights + extra_base + offset + column, extra4);
                        #pragma unroll
                        for (unsigned lane = 0; lane < 4; ++lane) {
                            partner4[lane] = __fadd_rn(partner4[lane], extra4[lane]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned int lane = 0; lane < 4; ++lane) {
            if (partner != ~0ULL) {
                w4[lane] = __fadd_rn(w4[lane], partner4[lane]);
            }
        }
        if ((flags & 2048U) != 0) {
            *reinterpret_cast<char4*>(static_cast<signed char*>(forward_output) + i) =
                make_char4(ft_i8_clamp(w4[0]), ft_i8_clamp(w4[1]), ft_i8_clamp(w4[2]), ft_i8_clamp(w4[3]));
            continue;
        }
        if ((flags & 256U) != 0) {
            #pragma unroll
            for (unsigned int lane = 0; lane < 4; ++lane) {
                w4[lane] = ft_qat_value(w4[lane], (flags & 512U) != 0, (flags & 1024U) != 0);
            }
        }
        if (output_mode == 1U || output_mode == 2U) {
            ft_optimizer_store4(static_cast<__half*>(forward_output) + i, w4);
        } else if (output_mode == 3U) {
            ft_optimizer_store4(static_cast<float*>(forward_output) + i, w4);
        }
    }
    #pragma unroll
    for (unsigned int lane = 0; lane < 4; ++lane) {
        if (accumulate_norms && thread_sum_squared[lane] != 0.0F) {
            atomicAdd(column_sum_squared + norm_column + lane,
                static_cast<double>(thread_sum_squared[lane]));
        }
    }
}

// Parameters of the FT optimizer entry points up to `flags`; bare lengths belong to the pointer
// before them.
#define FT_FUSED_STEP_PARAMETERS \
    float* weights, unsigned long long, void* momentum_storage, unsigned long long, \
    void* velocity_storage, unsigned long long, const float* gradient, unsigned long long, \
    float* slow_weights, unsigned long long, float* output_weights, unsigned long long, \
    const float* norms, unsigned long long, double* column_sum_squared, unsigned long long, \
    const unsigned int* active_rows, unsigned long long active_row_count, \
    unsigned int active_row_base, void* forward_output, unsigned long long, \
    const unsigned int* fold_rows, unsigned long long fold_rows_len, \
    const unsigned int* extra_partners, unsigned long long, unsigned long long extra_base, \
    unsigned long long ft_bounds, unsigned int ft_out, unsigned int norm_width, \
    unsigned int piece_inputs, unsigned int effect_bucket_factorize, \
    unsigned long long element_begin, unsigned long long element_end, float norm_learning_rate, \
    float norm_factor, float norm_epsilon, float learning_rate, float step_size, \
    int use_variance_denom, float decay, float beta1, float beta2, float epsilon, \
    float min_weight, float max_weight, float momentum_scale, float velocity_scale, \
    float lookahead_alpha, unsigned int flags
#define FT_FUSED_STEP_ARGUMENTS \
    weights, momentum_storage, velocity_storage, gradient, slow_weights, output_weights, norms, \
    column_sum_squared, active_rows, active_row_count, active_row_base, forward_output, \
    fold_rows, fold_rows_len, extra_partners, extra_base, ft_bounds, ft_out, norm_width, \
    piece_inputs, effect_bucket_factorize, element_begin, element_end, norm_learning_rate, \
    norm_factor, norm_epsilon, learning_rate, step_size, use_variance_denom, decay, beta1, \
    beta2, epsilon, min_weight, max_weight, momentum_scale, velocity_scale, lookahead_alpha, \
    flags

extern "C" __global__ __launch_bounds__(FT_FUSED_BLOCK_THREADS, 16) void ft_fused_optimizer_step(
    FT_FUSED_STEP_PARAMETERS
) {
    ft_fused_optimizer_body<false>(FT_FUSED_STEP_ARGUMENTS);
}

// Applies the gradients accumulated over a window of steps.
extern "C" __global__ __launch_bounds__(FT_FUSED_BLOCK_THREADS, 16) void ft_window_optimizer_step(
    FT_FUSED_STEP_PARAMETERS,
    FtUpdateWindow window
) {
    ft_fused_optimizer_body<true>(FT_FUSED_STEP_ARGUMENTS, window);
}

extern "C" __global__ __launch_bounds__(FT_FUSED_BLOCK_THREADS, 16) void ft_fused_optimizer_step_idle_moments(
    FT_FUSED_STEP_PARAMETERS,
    FtIdleMoments idle_moments
) {
    ft_fused_optimizer_body<false, true>(FT_FUSED_STEP_ARGUMENTS, {}, idle_moments);
}

extern "C" __global__ __launch_bounds__(FT_FUSED_BLOCK_THREADS, 16) void ft_window_optimizer_step_idle_moments(
    FT_FUSED_STEP_PARAMETERS,
    FtUpdateWindow window,
    FtIdleMoments idle_moments
) {
    ft_fused_optimizer_body<true, true>(FT_FUSED_STEP_ARGUMENTS, window, idle_moments);
}

// Sets `row_steps` to `step` for the rows whose moments an update stored, or for all rows. It must
// follow every launch that reads the previous steps.
extern "C" __global__ void ft_idle_moments_mark_rows(
    unsigned int* row_steps, unsigned long long rows,
    const unsigned int* active_rows, unsigned long long,
    unsigned int step, unsigned int all_rows
) {
    const unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && (all_rows != 0U || active_rows[row] != 0U)) {
        row_steps[row] = step;
    }
}

// Stores the decayed moments of `elements` cells from `element_begin`, in rows of `width` cells
// that start with row `row_base`.
template <typename T>
__device__ __forceinline__ void ft_idle_moments_store_impl(
    T* momentum, T* velocity, const FtIdleMoments& idle_moments,
    unsigned long long element_begin, unsigned long long elements,
    unsigned int width, unsigned int row_base
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) {
        return;
    }
    const unsigned int idle = idle_moments.step - idle_moments.row_steps[row_base + i / width];
    if (idle == 0U) {
        return;
    }
    T* m = momentum + element_begin + i;
    T* v = velocity + element_begin + i;
    const float keep1 = ft_idle_decay(idle, idle_moments.log2_beta1);
    const float keep2 = ft_idle_decay(idle, idle_moments.log2_beta2);
    if constexpr (sizeof(T) == 2) {
        *m = __float2half_rn(keep1 * __half2float(*m));
        *v = __float2half_rn(keep2 * __half2float(*v));
    } else {
        *m *= keep1;
        *v *= keep2;
    }
}

extern "C" __global__ void ft_idle_moments_store(
    float* momentum, unsigned long long, float* velocity, unsigned long long,
    unsigned long long element_begin, unsigned long long elements,
    unsigned int width, unsigned int row_base, FtIdleMoments idle_moments
) {
    ft_idle_moments_store_impl(
        momentum, velocity, idle_moments, element_begin, elements, width, row_base);
}

extern "C" __global__ void ft_idle_moments_store_fp16(
    __half* momentum, unsigned long long, __half* velocity, unsigned long long,
    unsigned long long element_begin, unsigned long long elements,
    unsigned int width, unsigned int row_base, FtIdleMoments idle_moments
) {
    ft_idle_moments_store_impl(
        momentum, velocity, idle_moments, element_begin, elements, width, row_base);
}

// Multiplies this step's norm-loss factor into the per-column window product.
extern "C" __global__ void ft_window_norm_product(
    const float* norms,
    unsigned long long,
    float* products,
    unsigned long long,
    float factor,
    float learning_rate,
    float epsilon,
    unsigned int columns,
    unsigned int first_step
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < columns) {
        const float correction = 2.0F * factor * (1.0F - 1.0F / (norms[i] + epsilon));
        const float scale = 1.0F - learning_rate * correction;
        products[i] = first_step != 0U ? scale : products[i] * scale;
    }
}

extern "C" __global__ void radam_step(
    float* weights,
    unsigned long long,
    float* momentum,
    unsigned long long,
    float* velocity,
    unsigned long long,
    const float* gradient,
    unsigned long long,
    float learning_rate,
    float step_size,
    int use_variance_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float g = gradient[i];
    const float rate = learning_rate * step_size;
    float p = weights[i] * (1.0F - decay * rate);
    const float m = beta1 * momentum[i] + (1.0F - beta1) * g;
    const float v = beta2 * velocity[i] + (1.0F - beta2) * g * g;
    momentum[i] = m;
    velocity[i] = v;
    const float value = use_variance_denom != 0 ? m / (sqrtf(v) + epsilon) : m;
    p -= rate * value;
    p = p < min_weight ? min_weight : (p > max_weight ? max_weight : p);
    weights[i] = p;
}

// Must match the host DenseOptimizerTensor.
struct DenseOptimizerTensor {
    float* weight;
    float* momentum;
    float* velocity;
    const float* gradient;
    float* slow;
    // Element `position` of group `g` is `weight[g * pitch + position * stride]`.
    unsigned int groups;
    unsigned int pitch;
    unsigned int stride;
    unsigned int length;
    unsigned int chunks;
    unsigned int partial_begin;
    unsigned int norm_begin;
    unsigned int element_begin;
    unsigned int elements;
    float learning_rate;
    float decay;
    float min_weight;
    float max_weight;
    unsigned int padding;
};

struct DenseOptimizerBatch {
    DenseOptimizerTensor tensors[9];
};

static_assert(sizeof(DenseOptimizerTensor) == 96);
static_assert(sizeof(DenseOptimizerBatch) == 864);

// Squared-norm partial sums of every group of every tensor. Chunk c of a group covers positions
// c, c + chunks, c + 2 * chunks, ... like `norm_loss_reduce`.
extern "C" __global__ void dense_optimizer_norm_partials(
    DenseOptimizerBatch batch,
    float* partials,
    unsigned long long
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    // Constant tensor indices keep the parameter block out of local memory.
    #pragma unroll
    for (unsigned int t = 0; t < 9; ++t) {
        const DenseOptimizerTensor& tensor = batch.tensors[t];
        if (index - tensor.partial_begin >= tensor.groups * tensor.chunks) {
            continue;
        }
        const unsigned int local = index - tensor.partial_begin;
        const float* values = tensor.weight + (local / tensor.chunks) * tensor.pitch;
        float sum_squared = 0.0F;
        for (unsigned int position = local % tensor.chunks; position < tensor.length;
             position += tensor.chunks) {
            const float value = values[position * tensor.stride];
            sum_squared += value * value;
        }
        partials[index] = sum_squared;
        return;
    }
}

// Adds the partial sums in chunk order, so the norms do not depend on thread scheduling.
extern "C" __global__ void dense_optimizer_norm_finalize(
    DenseOptimizerBatch batch,
    const float* partials,
    unsigned long long,
    float* norms,
    unsigned long long
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    #pragma unroll
    for (unsigned int t = 0; t < 9; ++t) {
        const DenseOptimizerTensor& tensor = batch.tensors[t];
        if (index - tensor.norm_begin >= tensor.groups) {
            continue;
        }
        const float* parts = partials + tensor.partial_begin
            + (index - tensor.norm_begin) * tensor.chunks;
        float sum_squared = 0.0F;
        for (unsigned int chunk = 0; chunk < tensor.chunks; ++chunk) {
            sum_squared += parts[chunk];
        }
        norms[index] = sqrtf(sum_squared);
        return;
    }
}

// `norm_loss_apply`, `radam_step` and `ranger_lookahead_lerp` for one element, in that order.
// flags: bit 0 = norm-loss, bit 1 = lookahead.
extern "C" __global__ void dense_optimizer_step(
    DenseOptimizerBatch batch,
    const float* norms,
    unsigned long long,
    float norm_factor,
    float norm_learning_rate,
    float norm_epsilon,
    float step_size,
    int use_variance_denom,
    float beta1,
    float beta2,
    float epsilon,
    float lookahead_alpha,
    unsigned int flags
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    #pragma unroll
    for (unsigned int t = 0; t < 9; ++t) {
        const DenseOptimizerTensor& tensor = batch.tensors[t];
        const unsigned int i = index - tensor.element_begin;
        if (i >= tensor.elements) {
            continue;
        }
        float w = tensor.weight[i];
        if ((flags & 1U) != 0) {
            const unsigned int group = tensor.pitch == 1U ? i % tensor.groups : i / tensor.length;
            const float correction = 2.0F * norm_factor *
                (1.0F - 1.0F / (norms[tensor.norm_begin + group] + norm_epsilon));
            w *= 1.0F - norm_learning_rate * correction;
        }
        const float g = tensor.gradient[i];
        const float rate = tensor.learning_rate * step_size;
        float p = w * (1.0F - tensor.decay * rate);
        const float m = beta1 * tensor.momentum[i] + (1.0F - beta1) * g;
        const float v = beta2 * tensor.velocity[i] + (1.0F - beta2) * g * g;
        tensor.momentum[i] = m;
        tensor.velocity[i] = v;
        const float value = use_variance_denom != 0 ? m / (sqrtf(v) + epsilon) : m;
        p -= rate * value;
        p = p < tensor.min_weight ? tensor.min_weight : (p > tensor.max_weight ? tensor.max_weight : p);
        if ((flags & 2U) != 0) {
            p = lookahead_alpha * p + (1.0F - lookahead_alpha) * tensor.slow[i];
            tensor.slow[i] = p;
        }
        tensor.weight[i] = p;
        return;
    }
}

extern "C" __global__ void crelu_fwd(
    const float* input,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = input[i];
        output[i] = x < 0.0F ? 0.0F : (x > 1.0F ? 1.0F : x);
    }
}

extern "C" __global__ void crelu_grad(
    const float* input,
    unsigned long long,
    const float* output_gradient,
    unsigned long long,
    float* input_gradient,
    unsigned long long,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = input[i];
        input_gradient[i] = x > 0.0F && x < 1.0F ? output_gradient[i] : 0.0F;
    }
}

extern "C" __global__ void screlu_fwd(
    const float* input,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = input[i];
        const float clipped = x < 0.0F ? 0.0F : (x > 1.0F ? 1.0F : x);
        output[i] = clipped * clipped;
    }
}

extern "C" __global__ void screlu_grad(
    const float* input,
    unsigned long long,
    const float* output_gradient,
    unsigned long long,
    float* input_gradient,
    unsigned long long,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = input[i];
        const float clipped = x < 0.0F ? 0.0F : (x > 1.0F ? 1.0F : x);
        const float derivative = clipped > 0.0F && clipped < 1.0F ? 2.0F * clipped : 0.0F;
        input_gradient[i] = output_gradient[i] * derivative;
    }
}

extern "C" __global__ void bias_add_per_row(
    const float* bias,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int columns
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch * columns) {
        output[i] += bias[i % columns];
    }
}

extern "C" __global__ void simple_ft_post_fused_crelu(
    float* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* combined,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    unsigned int destination_offset
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ft_columns) {
        return;
    }
    const unsigned int row = i / ft_columns;
    const unsigned int column = i % ft_columns;
    const float value = ft_output[i] + bias[column];
    ft_output[i] = value;
    combined[row * (2 * ft_columns) + destination_offset + column] =
        value <= 0.0F ? 0.0F : (value >= 1.0F ? 1.0F : value);
}

extern "C" __global__ void simple_ft_post_fused_screlu(
    float* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* combined,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    unsigned int destination_offset
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ft_columns) {
        return;
    }
    const unsigned int row = i / ft_columns;
    const unsigned int column = i % ft_columns;
    const float value = ft_output[i] + bias[column];
    ft_output[i] = value;
    const float clipped = value < 0.0F ? 0.0F : (value > 1.0F ? 1.0F : value);
    combined[row * (2 * ft_columns) + destination_offset + column] = clipped * clipped;
}

extern "C" __global__ void simple_bwd_ft_act_crelu_fused(
    const float* combined_gradient,
    unsigned long long,
    const float* ft_pre_activation,
    unsigned long long,
    float* ft_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    unsigned int source_offset
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ft_columns) {
        return;
    }
    const unsigned int row = i / ft_columns;
    const unsigned int column = i % ft_columns;
    const float x = ft_pre_activation[i];
    ft_gradient[i] = x > 0.0F && x < 1.0F
        ? combined_gradient[row * (2 * ft_columns) + source_offset + column]
        : 0.0F;
}

extern "C" __global__ void simple_bwd_ft_act_screlu_fused(
    const float* combined_gradient,
    unsigned long long,
    const float* ft_pre_activation,
    unsigned long long,
    float* ft_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    unsigned int source_offset
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ft_columns) {
        return;
    }
    const unsigned int row = i / ft_columns;
    const unsigned int column = i % ft_columns;
    const float x = ft_pre_activation[i];
    const float clipped = x < 0.0F ? 0.0F : (x > 1.0F ? 1.0F : x);
    const float derivative = clipped > 0.0F && clipped < 1.0F ? 2.0F * clipped : 0.0F;
    ft_gradient[i] =
        combined_gradient[row * (2 * ft_columns) + source_offset + column] * derivative;
}

extern "C" __global__ void ft_post_perspective_fwd(
    const float* stm_ft_output,
    unsigned long long,
    const float* nstm_ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* combined,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    float scale
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ft_columns) {
        return;
    }
    const unsigned int row = i / ft_columns;
    const unsigned int column = i % ft_columns;
    const unsigned int half = ft_columns / 2;
    const unsigned int pair = column < half ? column : column - half;
    const float* ft_output = column < half ? stm_ft_output : nstm_ft_output;
    const unsigned int base = row * ft_columns;
    const float xa = ft_output[base + pair] + bias[pair];
    const float xb = ft_output[base + half + pair] + bias[half + pair];
    const float ya = xa < 0.0F ? 0.0F : (xa > 1.0F ? 1.0F : xa);
    const float yb = xb < 0.0F ? 0.0F : (xb > 1.0F ? 1.0F : xb);
    combined[i] = ya * yb * scale;
}

template <bool Quantize, bool Qa255 = false>
__device__ __forceinline__ void ft_post_perspective_fwd_sorted_impl(
    const float* stm_ft_output,
    const float* nstm_ft_output,
    const float* bias,
    const int* inverse_permutation,
    float* combined,
    unsigned int batch,
    unsigned int ft_columns,
    float scale,
    signed char* levels = nullptr
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ft_columns) {
        return;
    }
    const unsigned int row = i / ft_columns;
    const unsigned int column = i % ft_columns;
    const unsigned int half = ft_columns / 2;
    const unsigned int pair = column < half ? column : column - half;
    const float* ft_output = column < half ? stm_ft_output : nstm_ft_output;
    const unsigned int base = row * ft_columns;
    const float xa = ft_output[base + pair] + bias[pair];
    const float xb = ft_output[base + half + pair] + bias[half + pair];
    const float ya = xa < 0.0F ? 0.0F : (xa > 1.0F ? 1.0F : xa);
    const float yb = xb < 0.0F ? 0.0F : (xb > 1.0F ? 1.0F : xb);
    const unsigned long long dst = static_cast<unsigned long long>(inverse_permutation[row]) * ft_columns + column;
    if constexpr (Quantize) {
        const float level = Qa255 ? static_cast<float>(ft_pairwise_qa255_level(ya, yb))
                                  : activation_level(ya * yb * scale);
        levels[dst] = static_cast<signed char>(level);
        combined[dst] = level / 127.0F;
    } else {
        combined[dst] = ya * yb * scale;
    }
}

extern "C" __global__ void ft_post_perspective_fwd_sorted(
    const float* stm_ft_output,
    unsigned long long,
    const float* nstm_ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const int* inverse_permutation,
    unsigned long long,
    float* combined,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    float scale
) {
    ft_post_perspective_fwd_sorted_impl<false>(stm_ft_output, nstm_ft_output, bias, inverse_permutation, combined, batch, ft_columns, scale);
}

extern "C" __global__ void ft_post_perspective_fwd_qat_sorted(
    const float* stm_ft_output,
    unsigned long long,
    const float* nstm_ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const int* inverse_permutation,
    unsigned long long,
    float* combined,
    unsigned long long,
    signed char* levels, unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    float scale
) {
    ft_post_perspective_fwd_sorted_impl<true>(stm_ft_output, nstm_ft_output, bias, inverse_permutation, combined, batch, ft_columns, scale, levels);
}

extern "C" __global__ void ft_post_perspective_fwd_qat_qa255_sorted(
    const float* stm_ft_output,
    unsigned long long,
    const float* nstm_ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const int* inverse_permutation,
    unsigned long long,
    float* combined,
    unsigned long long,
    signed char* levels, unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    float scale
) {
    ft_post_perspective_fwd_sorted_impl<true, true>(stm_ft_output, nstm_ft_output, bias, inverse_permutation, combined, batch, ft_columns, scale, levels);
}

extern "C" __global__ void ft_post_perspective_grad(
    const float* combined_gradient,
    unsigned long long,
    const float* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* ft_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    unsigned int combined_offset,
    unsigned int combined_stride,
    float scale
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int half = ft_columns / 2;
    if (i >= batch * half) {
        return;
    }
    const unsigned int row = i / half;
    const unsigned int pair = i % half;
    const float output_gradient =
        combined_gradient[row * combined_stride + combined_offset + pair];
    const unsigned int base = row * ft_columns;
    const float xa = ft_output[base + pair] + bias[pair];
    const float xb = ft_output[base + half + pair] + bias[half + pair];
    const float ya = xa < 0.0F ? 0.0F : (xa > 1.0F ? 1.0F : xa);
    const float yb = xb < 0.0F ? 0.0F : (xb > 1.0F ? 1.0F : xb);
    const float gradient_a = xa > 0.0F && xa < 1.0F
        ? output_gradient * yb * scale
        : 0.0F;
    const float gradient_b = xb > 0.0F && xb < 1.0F
        ? output_gradient * ya * scale
        : 0.0F;
    ft_gradient[base + pair] = gradient_a;
    ft_gradient[base + half + pair] = gradient_b;
    atomicAdd(bias_gradient + pair, gradient_a);
    atomicAdd(bias_gradient + half + pair, gradient_b);
}

extern "C" __global__ void simple_bias_grad_dual(
    const float* stm_gradient,
    unsigned long long,
    const float* nstm_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_columns,
    unsigned int items
) {
    const unsigned int output = blockIdx.y * blockDim.x + threadIdx.x;
    if (output >= ft_columns) {
        return;
    }
    const unsigned int start = blockIdx.x * items;
    const unsigned int end = min(start + items, batch);
    float sum = 0.0F;
    for (unsigned int row = start; row < end; ++row) {
        const unsigned int i = row * ft_columns + output;
        sum += stm_gradient[i] + nstm_gradient[i];
    }
    atomicAdd(bias_gradient + output, sum);
}

extern "C" __global__ void dense_bias_grad_tiled(
    const float* output_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int output_columns
) {
    __shared__ float partial[256];
    const unsigned int tid = threadIdx.x;
    const unsigned int output = tid % output_columns;
    const unsigned int reducer = tid / output_columns;
    const unsigned int rows_per_iteration = blockDim.x / output_columns;
    const unsigned int stride = gridDim.x * rows_per_iteration;
    unsigned int row = blockIdx.x * rows_per_iteration + reducer;
    float sum = 0.0F;
    while (row < batch) {
        sum += output_gradient[row * output_columns + output];
        row += stride;
    }
    partial[tid] = sum;
    __syncthreads();
    for (unsigned int offset = rows_per_iteration / 2; offset >= 1; offset /= 2) {
        if (reducer < offset) {
            partial[tid] += partial[tid + offset * output_columns];
        }
        __syncthreads();
    }
    if (reducer == 0) {
        atomicAdd(bias_gradient + output, partial[tid]);
    }
}

// Calls `visit(position, i)` for every active slot `i` of the position this warp owns, 32 slots at a
// time up to the position's own count.
template <typename Visit>
__device__ __forceinline__ void visit_active_slots(
    const int* nonzero_counts, unsigned int batch, unsigned int max_active, Visit visit
) {
    const unsigned int position = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
    if (position >= batch) {
        return;
    }
    const int count = min(nonzero_counts[position], static_cast<int>(max_active));
    for (int slot = threadIdx.x % warpSize; slot < count; slot += warpSize) {
        visit(position, position * max_active + slot);
    }
}

// Every store writes the same value, so threads that reach a row together need no atomic.
__device__ __forceinline__ void mark_feature_row(unsigned int* active_rows, unsigned int feature) {
    if (active_rows[feature] == 0) {
        active_rows[feature] = 1;
    }
}

extern "C" __global__ void build_feature_counts(
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    unsigned int* counts,
    unsigned long long,
    unsigned int batch,
    unsigned int max_active,
    unsigned int columns
) {
    visit_active_slots(nonzero_counts, batch, max_active, [&](unsigned int, unsigned int i) {
        const int feature = indices[i];
        if (feature >= 0 && static_cast<unsigned int>(feature) < columns) {
            atomicAdd(counts + feature, 1U);
        }
    });
}

// `build_feature_counts` that also sets `active_rows` for the counted features.
extern "C" __global__ void count_and_mark_features(
    const int* indices, unsigned long long, const int* nonzero_counts, unsigned long long,
    unsigned int* counts, unsigned long long, unsigned int* active_rows, unsigned long long,
    unsigned int batch, unsigned int max_active, unsigned int columns
) {
    visit_active_slots(nonzero_counts, batch, max_active, [&](unsigned int, unsigned int i) {
        const int feature = indices[i];
        if (feature >= 0 && static_cast<unsigned int>(feature) < columns) {
            if (atomicAdd(counts + feature, 1U) == 0) {
                active_rows[feature] = 1;
            }
        }
    });
}

// Sets `active_rows[feature] = 1` for every feature either perspective uses in the batch. The
// caller zeroes `active_rows` first.
extern "C" __global__ void mark_active_feature_rows(
    const int* stm_indices,
    unsigned long long,
    const int* nstm_indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    unsigned int* active_rows,
    unsigned long long,
    unsigned int batch,
    unsigned int max_active,
    unsigned int columns
) {
    visit_active_slots(nonzero_counts, batch, max_active, [&](unsigned int, unsigned int i) {
        for (const int feature : {stm_indices[i], nstm_indices[i]}) {
            if (feature >= 0 && static_cast<unsigned int>(feature) < columns) {
                mark_feature_row(active_rows, feature);
            }
        }
    });
}

extern "C" __global__ void prefix_sum_block_local(
    const unsigned int* counts,
    unsigned long long,
    unsigned int* offsets,
    unsigned long long,
    unsigned int* block_sums,
    unsigned long long,
    unsigned int n
) {
    __shared__ unsigned int partial[1024];
    const unsigned int tid = threadIdx.x;
    const unsigned int index = blockIdx.x * blockDim.x + tid;
    partial[tid] = index < n ? counts[index] : 0U;
    __syncthreads();
    for (unsigned int step = 1; step < blockDim.x; step <<= 1) {
        const unsigned int add = tid >= step ? partial[tid - step] : 0U;
        __syncthreads();
        partial[tid] += add;
        __syncthreads();
    }
    if (index < n) {
        offsets[index] = tid == 0 ? 0U : partial[tid - 1];
    }
    if (tid == blockDim.x - 1) {
        block_sums[blockIdx.x] = partial[tid];
    }
}

extern "C" __global__ void exclusive_prefix_sum_small(
    const unsigned int* counts,
    unsigned long long,
    unsigned int* offsets,
    unsigned long long,
    unsigned int n
) {
    __shared__ unsigned int partial[1024];
    const unsigned int tid = threadIdx.x;
    const unsigned int chunk = (n + blockDim.x - 1) / blockDim.x;
    const unsigned int start = tid * chunk;
    const unsigned int end = min(start + chunk, n);
    unsigned int local_sum = 0;
    for (unsigned int i = start; i < end; ++i) {
        local_sum += counts[i];
    }
    partial[tid] = local_sum;
    __syncthreads();
    for (unsigned int step = 1; step < blockDim.x; step <<= 1) {
        const unsigned int add = tid >= step ? partial[tid - step] : 0U;
        __syncthreads();
        partial[tid] += add;
        __syncthreads();
    }
    unsigned int sum = tid == 0 ? 0U : partial[tid - 1];
    __syncthreads();
    for (unsigned int i = start; i < end; ++i) {
        offsets[i] = sum;
        sum += counts[i];
    }
    if (tid == blockDim.x - 1) {
        offsets[n] = sum;
    }
}

extern "C" __global__ void prefix_sum_add_block_offset(
    unsigned int* offsets,
    unsigned long long,
    const unsigned int* block_offsets,
    unsigned long long,
    unsigned int n,
    unsigned int num_blocks
) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        offsets[index] += block_offsets[blockIdx.x];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        offsets[n] = block_offsets[num_blocks];
    }
}

// Fills the inverse index with the batch row of each reference, or with its entry in `slots`.
__device__ __forceinline__ void native_scatter_positions(
    const int* indices,
    const int* nonzero_counts,
    const unsigned int* offsets,
    unsigned int* write_counters,
    unsigned int* positions,
    unsigned int batch,
    unsigned int max_active,
    unsigned int columns,
    const unsigned int* slots
) {
    visit_active_slots(nonzero_counts, batch, max_active, [&](unsigned int row, unsigned int i) {
        const int feature = indices[i];
        if (feature >= 0 && static_cast<unsigned int>(feature) < columns) {
            const unsigned int rank = atomicAdd(write_counters + feature, 1U);
            positions[offsets[feature] + rank] = slots == nullptr ? row : slots[row];
        }
    });
}

extern "C" __global__ void scatter_positions(
    const int* indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long,
    unsigned int* write_counters,
    unsigned long long,
    unsigned int* positions,
    unsigned long long,
    unsigned int batch,
    unsigned int max_active,
    unsigned int columns
) {
    native_scatter_positions(
        indices, nonzero_counts, offsets, write_counters, positions, batch, max_active, columns,
        nullptr);
}

extern "C" __global__ void scatter_slots(
    const int* indices, unsigned long long,
    const int* nonzero_counts, unsigned long long,
    const unsigned int* offsets, unsigned long long,
    unsigned int* write_counters, unsigned long long,
    unsigned int* positions, unsigned long long,
    const unsigned int* slots, unsigned long long,
    unsigned int batch,
    unsigned int max_active,
    unsigned int columns
) {
    native_scatter_positions(
        indices, nonzero_counts, offsets, write_counters, positions, batch, max_active, columns,
        slots);
}

__device__ void gather_feature_gradient(
    const float* output_gradient,
    const unsigned int* positions,
    const unsigned int* offsets,
    float* weight_gradient,
    const unsigned int* active_rows,
    unsigned int feature_count,
    unsigned int ft_columns,
    bool add
) {
    const unsigned int feature = blockIdx.x * blockDim.y + threadIdx.y;
    const unsigned int output = blockIdx.y * blockDim.x + threadIdx.x;
    if (feature >= feature_count || output >= ft_columns) {
        return;
    }
    if (active_rows != nullptr && active_rows[feature] == 0U) {
        return;
    }
    const unsigned int start = offsets[feature];
    const unsigned int end = offsets[feature + 1];
    float sums[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    unsigned int i = start;
    const unsigned int unroll_end = end >= start + 3 ? end - 3 : start;
    while (i < unroll_end) {
        sums[0] += output_gradient[positions[i] * ft_columns + output];
        sums[1] += output_gradient[positions[i + 1] * ft_columns + output];
        sums[2] += output_gradient[positions[i + 2] * ft_columns + output];
        sums[3] += output_gradient[positions[i + 3] * ft_columns + output];
        i += 4;
    }
    while (i < end) {
        sums[0] += output_gradient[positions[i] * ft_columns + output];
        ++i;
    }
    const float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    float* destination = weight_gradient + feature * ft_columns + output;
    if (add) {
        if (sum != 0.0F) {
            atomicAdd(destination, sum);
        }
    } else {
        *destination = sum;
    }
}

extern "C" __global__ void gather_and_sum_per_feature_overwrite(
    const float* output_gradient,
    unsigned long long,
    const unsigned int* positions,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    unsigned int feature_count,
    unsigned int ft_columns
) {
    gather_feature_gradient(
        output_gradient, positions, offsets, weight_gradient, nullptr, feature_count, ft_columns,
        false
    );
}

// Overwrite gather that leaves rows with `active_rows[feature] == 0` untouched. Only valid when
// every later reader of those rows treats them as zero (see `ft_fused_optimizer_step`).
extern "C" __global__ void gather_and_sum_per_feature_overwrite_active(
    const float* output_gradient,
    unsigned long long,
    const unsigned int* positions,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    const unsigned int* active_rows,
    unsigned long long,
    unsigned int feature_count,
    unsigned int ft_columns
) {
    gather_feature_gradient(
        output_gradient, positions, offsets, weight_gradient, active_rows, feature_count,
        ft_columns, false
    );
}

extern "C" __global__ void gather_and_sum_per_feature_add(
    const float* output_gradient,
    unsigned long long,
    const unsigned int* positions,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    unsigned int feature_count,
    unsigned int ft_columns
) {
    gather_feature_gradient(
        output_gradient, positions, offsets, weight_gradient, nullptr, feature_count, ft_columns,
        true
    );
}

extern "C" __global__ void ranger_lookahead_lerp(
    float* weights,
    unsigned long long,
    float* slow_weights,
    unsigned long long,
    float alpha,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = alpha * weights[i] + (1.0F - alpha) * slow_weights[i];
        weights[i] = value;
        slow_weights[i] = value;
    }
}

extern "C" __global__ void count_buckets(
    const int* bucket_idx,
    unsigned long long,
    unsigned int* counts,
    unsigned long long,
    unsigned int batch,
    unsigned int num_buckets
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) {
        return;
    }
    const int bucket = bucket_idx[i];
    const unsigned int bin = bucket >= 0 && static_cast<unsigned int>(bucket) < num_buckets
        ? static_cast<unsigned int>(bucket)
        : num_buckets;
    atomicAdd(counts + bin, 1U);
}

extern "C" __global__ void exclusive_scan_aligned(
    const unsigned int* counts,
    unsigned long long,
    unsigned int* offsets,
    unsigned long long,
    unsigned int n,
    unsigned int align
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    unsigned int accumulator = 0;
    for (unsigned int i = 0; i < n; ++i) {
        const unsigned int remainder = accumulator % align;
        if (remainder != 0) {
            accumulator += align - remainder;
        }
        offsets[i] = accumulator;
        accumulator += counts[i];
    }
}

extern "C" __global__ void scatter_bucket_perm(
    const int* bucket_idx,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long,
    unsigned int* write_counters,
    unsigned long long,
    int* permutation,
    unsigned long long,
    int* sorted_bucket,
    unsigned long long,
    unsigned int batch,
    unsigned int num_buckets
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) {
        return;
    }
    const int bucket = bucket_idx[i];
    const unsigned int bin = bucket >= 0 && static_cast<unsigned int>(bucket) < num_buckets
        ? static_cast<unsigned int>(bucket)
        : num_buckets;
    const unsigned int rank = atomicAdd(write_counters + bin, 1U);
    const unsigned int destination = offsets[bin] + rank;
    permutation[destination] = static_cast<int>(i);
    sorted_bucket[destination] = bucket;
}

extern "C" __global__ void scatter_bucket_perm_inverse(
    const int* bucket_idx,
    unsigned long long,
    const unsigned int* offsets,
    unsigned long long offsets_len,
    unsigned int* write_counters,
    unsigned long long,
    int* permutation,
    unsigned long long,
    int* sorted_bucket,
    unsigned long long,
    int* inverse_permutation,
    unsigned long long,
    unsigned int batch
) {
    const unsigned int num_buckets = static_cast<unsigned int>(offsets_len) - 1;
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) {
        return;
    }
    const int bucket = bucket_idx[i];
    const unsigned int bin = bucket >= 0 && static_cast<unsigned int>(bucket) < num_buckets
        ? static_cast<unsigned int>(bucket)
        : num_buckets;
    const unsigned int rank = atomicAdd(write_counters + bin, 1U);
    const unsigned int destination = offsets[bin] + rank;
    permutation[destination] = static_cast<int>(i);
    sorted_bucket[destination] = bucket;
    inverse_permutation[i] = static_cast<int>(destination);
}

extern "C" __global__ void permute_rows_f32(
    const float* input,
    unsigned long long,
    const int* permutation,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int dimension
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / dimension);
    const unsigned int column = static_cast<unsigned int>(i % dimension);
    const int source_row = permutation[row];
    output[i] = source_row >= 0 && static_cast<unsigned int>(source_row) < batch
        ? input[static_cast<unsigned long long>(source_row) * dimension + column]
        : 0.0F;
}

extern "C" __global__ void inverse_permute_rows_f32(
    const float* input,
    unsigned long long,
    const int* permutation,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int dimension
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / dimension);
    const unsigned int column = static_cast<unsigned int>(i % dimension);
    const int destination_row = permutation[row];
    if (destination_row >= 0 && static_cast<unsigned int>(destination_row) < batch) {
        output[static_cast<unsigned long long>(destination_row) * dimension + column] = input[i];
    }
}

extern "C" __global__ void abs_pow2_scale_fwd(
    const float* input,
    unsigned long long,
    float* output,
    unsigned long long,
    float scale,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        output[i] = input[i] * input[i] * scale;
    }
}

extern "C" __global__ void abs_pow2_scale_grad(
    const float* input,
    unsigned long long,
    const float* output_gradient,
    unsigned long long,
    float* input_gradient,
    unsigned long long,
    float scale,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        input_gradient[i] = 2.0F * input[i] * scale * output_gradient[i];
    }
}

extern "C" __global__ void concat_l1sqr_main_fwd(
    const float* lhs,
    unsigned long long,
    const float* rhs,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int lhs_dimension,
    unsigned int rhs_dimension
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned int output_dimension = lhs_dimension + rhs_dimension;
    const unsigned long long total = static_cast<unsigned long long>(batch) * output_dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / output_dimension);
    const unsigned int column = static_cast<unsigned int>(i % output_dimension);
    output[i] = column < lhs_dimension
        ? lhs[static_cast<unsigned long long>(row) * lhs_dimension + column]
        : rhs[static_cast<unsigned long long>(row) * rhs_dimension + column - lhs_dimension];
}

extern "C" __global__ void concat_l1sqr_main_grad(
    const float* output_gradient,
    unsigned long long,
    float* lhs_gradient,
    unsigned long long,
    float* rhs_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int dimension
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / dimension);
    const unsigned int column = static_cast<unsigned int>(i % dimension);
    const unsigned long long base = static_cast<unsigned long long>(row) * 2U * dimension;
    lhs_gradient[i] = output_gradient[base + column];
    rhs_gradient[i] = output_gradient[base + dimension + column];
}

extern "C" __global__ void bias_add_per_bucket_row(
    const float* bias,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * output_dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / output_dimension);
    const unsigned int column = static_cast<unsigned int>(i % output_dimension);
    const int bucket = bucket_idx[row];
    if (bucket >= 0 && static_cast<unsigned int>(bucket) < num_buckets) {
        output[i] += bias[static_cast<unsigned long long>(bucket) * output_dimension + column];
    }
}

extern "C" __global__ void elementwise_add(
    const float* lhs,
    unsigned long long,
    const float* rhs,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int n
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        output[i] = lhs[i] + rhs[i];
    }
}

extern "C" __global__ void l1_compose_buckets(
    const float* w, unsigned long long, const float* b, unsigned long long,
    const float* shared_w, unsigned long long, const float* shared_b, unsigned long long,
    float* effective_w, unsigned long long, float* effective_b, unsigned long long,
    unsigned int inputs, unsigned int outputs, unsigned int buckets
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < outputs * buckets * inputs) {
        effective_w[i] = w[i] + shared_w[(i % inputs) * outputs + i / inputs % outputs];
    }
    if (i < outputs * buckets) effective_b[i] = b[i] + shared_b[i % outputs];
}

extern "C" __global__ void l1_reduce_bucket_grads(
    const float* dw, unsigned long long, const float* db, unsigned long long,
    float* shared_dw, unsigned long long, float* shared_db, unsigned long long,
    unsigned int inputs, unsigned int outputs, unsigned int buckets
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outputs * inputs) return;
    const unsigned int offset = (i % outputs) * inputs + i / outputs;
    float weight = 0.0f, bias = 0.0f;
    for (unsigned int g = 0; g < buckets; ++g) {
        weight += dw[g * outputs * inputs + offset];
        if (i < outputs) bias += db[g * outputs + i];
    }
    shared_dw[i] = weight;
    if (i < outputs) shared_db[i] = bias;
}

extern "C" __global__ void stack_shared_delta_fold(
    const float* bucketed,
    unsigned long long,
    const float* shared,
    unsigned long long,
    float* folded,
    unsigned long long,
    unsigned int num_buckets,
    unsigned int group_len
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total =
        static_cast<unsigned long long>(num_buckets) * group_len;
    if (i < total) {
        folded[i] = bucketed[i] + shared[i % group_len];
    }
}

extern "C" __global__ void stack_shared_delta_reduce_grad(
    const float* bucketed_gradient,
    unsigned long long,
    float* shared_gradient,
    unsigned long long,
    unsigned int num_buckets,
    unsigned int group_len
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= group_len) {
        return;
    }
    float sum = 0.0F;
    for (unsigned int bucket = 0; bucket < num_buckets; ++bucket) {
        sum += bucketed_gradient[static_cast<unsigned long long>(bucket) * group_len + i];
    }
    shared_gradient[i] = sum;
}

extern "C" __global__ void slice_extract_2d(
    const float* source,
    unsigned long long,
    float* destination,
    unsigned long long,
    unsigned int batch,
    unsigned int source_stride,
    unsigned int source_offset,
    unsigned int output_dimension
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * output_dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / output_dimension);
    const unsigned int column = static_cast<unsigned int>(i % output_dimension);
    destination[i] = source[static_cast<unsigned long long>(row) * source_stride + source_offset + column];
}

extern "C" __global__ void slice_scatter_2d(
    const float* source,
    unsigned long long,
    float* destination,
    unsigned long long,
    unsigned int batch,
    unsigned int input_dimension,
    unsigned int destination_stride,
    unsigned int destination_offset
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * input_dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / input_dimension);
    const unsigned int column = static_cast<unsigned int>(i % input_dimension);
    destination[static_cast<unsigned long long>(row) * destination_stride + destination_offset + column] =
        source[i];
}

extern "C" __global__ void psqt_diff_sparse_fwd_inplace(
    const float* weights,
    unsigned long long,
    const int* stm_indices,
    unsigned long long,
    const int* nstm_indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    float* network_output,
    unsigned long long,
    unsigned int batch,
    unsigned int max_active,
    unsigned int num_buckets,
    unsigned int feature_count
) {
    const unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch) {
        return;
    }
    const int bucket = bucket_idx[row];
    if (bucket < 0 || static_cast<unsigned int>(bucket) >= num_buckets) {
        return;
    }
    float stm_sum = 0.0F;
    float nstm_sum = 0.0F;
    const unsigned long long base = static_cast<unsigned long long>(row) * max_active;
    for (int active = 0; active < nonzero_counts[row]; ++active) {
        const int stm = stm_indices[base + static_cast<unsigned int>(active)];
        const int nstm = nstm_indices[base + static_cast<unsigned int>(active)];
        if (stm >= 0 && static_cast<unsigned int>(stm) < feature_count) {
            stm_sum += weights[static_cast<unsigned long long>(stm) * num_buckets + bucket];
        }
        if (nstm >= 0 && static_cast<unsigned int>(nstm) < feature_count) {
            nstm_sum += weights[static_cast<unsigned long long>(nstm) * num_buckets + bucket];
        }
    }
    network_output[row] += 0.5F * (stm_sum - nstm_sum);
}

extern "C" __global__ void psqt_diff_sparse_bwd(
    const float* network_gradient,
    unsigned long long,
    const int* stm_indices,
    unsigned long long,
    const int* nstm_indices,
    unsigned long long,
    const int* nonzero_counts,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int max_active,
    unsigned int num_buckets,
    unsigned int feature_count
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * max_active;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / max_active);
    const unsigned int active = static_cast<unsigned int>(i % max_active);
    if (active >= static_cast<unsigned int>(nonzero_counts[row])) {
        return;
    }
    const int bucket = bucket_idx[row];
    if (bucket < 0 || static_cast<unsigned int>(bucket) >= num_buckets) {
        return;
    }
    const float gradient = 0.5F * network_gradient[row];
    const int stm = stm_indices[i];
    const int nstm = nstm_indices[i];
    if (stm >= 0 && static_cast<unsigned int>(stm) < feature_count) {
        atomicAdd(weight_gradient + static_cast<unsigned long long>(stm) * num_buckets + bucket, gradient);
    }
    if (nstm >= 0 && static_cast<unsigned int>(nstm) < feature_count) {
        atomicAdd(weight_gradient + static_cast<unsigned long long>(nstm) * num_buckets + bucket, -gradient);
    }
}

// Clamped activations of columns `column` and `half + column`, and whether the clamp passes gradient.
struct FtActivationPair {
    float a;
    float b;
    bool pass_a;
    bool pass_b;
};

// Byte activations hold `clamp(x, 0, 1)` in units of 1/255 with the bias included; the clamp then
// passes gradient strictly between its end levels.
template <typename Activation>
__device__ __forceinline__ FtActivationPair load_ft_activation_pair(
    const Activation* output, const float* bias, unsigned int column, unsigned int half
) {
    if constexpr (sizeof(Activation) == 1) {
        const unsigned int a = output[column];
        const unsigned int b = output[half + column];
        return {static_cast<float>(a) * (1.0F / 255.0F), static_cast<float>(b) * (1.0F / 255.0F),
                a > 0U && a < 255U, b > 0U && b < 255U};
    } else {
        float a;
        float b;
        if constexpr (sizeof(Activation) == sizeof(float)) {
            a = output[column] + bias[column];
            b = output[half + column] + bias[half + column];
        } else {
            a = __half2float(output[column]) + bias[column];
            b = __half2float(output[half + column]) + bias[half + column];
        }
        return {native_clamp_unit(a), native_clamp_unit(b), a > 0.0F && a < 1.0F, b > 0.0F && b < 1.0F};
    }
}

template <typename Activation, typename Gradient>
__device__ __forceinline__ void native_ft_post_perspective_grad_fused(
    const float* combined_gradient_a,
    const float* combined_gradient_b,
    const Activation* ft_output,
    const float* bias,
    Gradient* ft_gradient,
    float* bias_gradient,
    unsigned long long* clamp_counter,
    unsigned int batch,
    unsigned int ft_dimension,
    unsigned int combined_offset,
    unsigned int combined_stride,
    float scale,
    float gradient_scale
) {
    const unsigned long long pair =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned int half = ft_dimension / 2;
    const unsigned long long total = static_cast<unsigned long long>(batch) * half;
    if (pair >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(pair / half);
    const unsigned int column = static_cast<unsigned int>(pair % half);
    const unsigned long long combined_index =
        static_cast<unsigned long long>(row) * combined_stride + combined_offset + column;
    const float dy = combined_gradient_a[combined_index] + combined_gradient_b[combined_index];
    const unsigned long long base = static_cast<unsigned long long>(row) * ft_dimension;
    const FtActivationPair y = load_ft_activation_pair(ft_output + base, bias, column, half);
    const float grad_a = y.pass_a ? dy * y.b * scale : 0.0F;
    const float grad_b = y.pass_b ? dy * y.a * scale : 0.0F;
    if constexpr (sizeof(Gradient) == sizeof(float)) {
        ft_gradient[base + column] = grad_a;
        ft_gradient[base + half + column] = grad_b;
    } else {
        const float scaled_a = grad_a * gradient_scale;
        const float scaled_b = grad_b * gradient_scale;
        const float clamped_a = native_clamp_half(scaled_a, clamp_counter);
        const float clamped_b = native_clamp_half(scaled_b, clamp_counter);
        ft_gradient[base + column] = __float2half_rn(clamped_a);
        ft_gradient[base + half + column] = __float2half_rn(clamped_b);
    }
    atomicAdd(bias_gradient + column, grad_a);
    atomicAdd(bias_gradient + half + column, grad_b);
}

extern "C" __global__ void ft_post_perspective_grad_fused(
    const float* combined_gradient_a,
    unsigned long long,
    const float* combined_gradient_b,
    unsigned long long,
    const float* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* ft_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    unsigned int combined_offset,
    unsigned int combined_stride,
    float scale
) {
    native_ft_post_perspective_grad_fused(
        combined_gradient_a, combined_gradient_b, ft_output, bias, ft_gradient,
        bias_gradient, nullptr, batch, ft_dimension, combined_offset, combined_stride, scale, 1.0F
    );
}

extern "C" __global__ void ft_post_perspective_grad_fused_fp16(
    const float* combined_gradient_a,
    unsigned long long,
    const float* combined_gradient_b,
    unsigned long long,
    const __half* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    __half* ft_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned long long* clamp_counter,
    unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    unsigned int combined_offset,
    unsigned int combined_stride,
    float scale,
    float gradient_scale
) {
    native_ft_post_perspective_grad_fused(
        combined_gradient_a, combined_gradient_b, ft_output, bias, ft_gradient,
        bias_gradient, clamp_counter, batch, ft_dimension, combined_offset, combined_stride, scale,
        gradient_scale
    );
}

extern "C" __global__ void ft_post_perspective_grad_fused_u8(
    const float* combined_gradient_a, unsigned long long,
    const float* combined_gradient_b, unsigned long long,
    const unsigned char* ft_output, unsigned long long,
    __half* ft_gradient, unsigned long long,
    float* bias_gradient, unsigned long long,
    unsigned long long* clamp_counter, unsigned long long,
    unsigned int batch,
    unsigned int ft_dimension,
    unsigned int combined_offset,
    unsigned int combined_stride,
    float scale,
    float gradient_scale
) {
    native_ft_post_perspective_grad_fused(
        combined_gradient_a, combined_gradient_b, ft_output, nullptr, ft_gradient,
        bias_gradient, clamp_counter, batch, ft_dimension, combined_offset, combined_stride, scale,
        gradient_scale
    );
}

// FT activation backward with the L1 input gradient recomputed in place instead of read from
// materialized `dcombined` buffers. For FT column `c = combined_offset + column`:
//   dy = sum_o dl1_sorted[j][o] * l1_w[bucket][o][c]  +  sum_o dl1_sorted[j][o] * shared_w[c][o]
// Each sum runs over `o` in ascending order with one fmaf per term starting from 0, the same
// chain as `dense_mm_bwd_input_bucket_tiled_sorted_scatter` and `dense_mm_bwd_input_tiled_wide`,
// so the result is bit-identical to those kernels followed by the per-element ft_post kernel.
// Thread `x` owns one column and walks `rows_per_block` bucket-sorted rows, so its 2 * l1_out
// weights stay in registers while the bucket is unchanged. `dl1_sorted[j]` is row
// `permutation[j]` of the L1 output gradient; padding rows (`permutation[j] < 0`) are skipped and
// rows of an out-of-range bucket get no bucket term, as in the scatter kernel.
constexpr unsigned int kFtPostL1MaxRows = 64;

constexpr unsigned int kFtPostL1Columns = 128;
constexpr unsigned int kFtPostL1Warps = kFtPostL1Columns / 32;
constexpr unsigned int kFtPostL1OutputGroup = 8;

// `Shared = false` requires all shared weights to be zero: their sum is then +0 for finite
// gradients, so leaving it out keeps the bits of `dy`.
// `Norm` also stores, per row and column tile, the sum of squares of the written gradients in
// `norm_parts[row * norm_stride + norm_offset + blockIdx.x]`. It needs `ft_dimension / 2` to be
// a multiple of 32, so that every thread of a warp reaches the shuffles, and the last block to
// keep at least `rows_per_block` threads. `General` allows that block to be partly empty (the
// warps past the last column have left, so their entries of `norm_tile` are not read) and skips
// the norm when `norm_parts` is null.
// More than 32 outputs multiply by the sum of the bucket and shared weights, as the kernels that
// read `l1_compose_buckets` do; keeping two weights per output takes nearly twice the registers.
// `Kept` computes only the rows with a nonzero `kept_factors` entry, writes each to its row in
// `kept_slots` and weights its share of the bias gradient by the factor.
// `padded` rounds the output count up to a whole group with zero gradients, so that the product
// needs one branch per group instead of a predicate per output.
template <unsigned int MaxOutputs, bool Shared = true, bool Norm = false, bool General = false,
          bool Kept = false, typename Activation, typename Gradient>
__device__ __forceinline__ void native_ft_post_grad_from_l1(
    const float* l1_output_gradient_sorted,
    const int* permutation,
    const int* bucket_sorted,
    const float* l1_weights,
    const float* shared_weights,
    const Activation* ft_output,
    const float* bias,
    Gradient* ft_gradient,
    float* bias_gradient,
    unsigned long long* clamp_counter,
    unsigned int padded_batch,
    unsigned int ft_dimension,
    unsigned int l1_outputs,
    unsigned int num_buckets,
    unsigned int combined_offset,
    unsigned int rows_per_block,
    float scale,
    float gradient_scale,
    float* norm_parts = nullptr,
    unsigned int norm_stride = 0,
    unsigned int norm_offset = 0,
    bool padded = false,
    const float* kept_factors = nullptr,
    const unsigned int* kept_slots = nullptr
) {
    // The block's rows, buckets and L1 output gradients are staged in shared memory so the row
    // loop below only waits on the FT activation loads.
    __shared__ float gradient_tile[kFtPostL1MaxRows][MaxOutputs];
    __shared__ int row_tile[kFtPostL1MaxRows];
    __shared__ int bucket_tile[kFtPostL1MaxRows];
    __shared__ float factor_tile[Kept ? kFtPostL1MaxRows : 1];
    __shared__ unsigned int slot_tile[Kept ? kFtPostL1MaxRows : 1];
    const unsigned int first = blockIdx.y * rows_per_block;
    const unsigned int rows = first < padded_batch ? min(rows_per_block, padded_batch - first) : 0U;
    for (unsigned int i = threadIdx.x; i < rows * l1_outputs; i += blockDim.x) {
        const unsigned int local_row = i / l1_outputs;
        gradient_tile[local_row][i % l1_outputs] =
            l1_output_gradient_sorted[static_cast<unsigned long long>(first) * l1_outputs + i];
    }
    if (padded) {
        const unsigned int padding =
            (kFtPostL1OutputGroup - l1_outputs % kFtPostL1OutputGroup) % kFtPostL1OutputGroup;
        for (unsigned int i = threadIdx.x; i < rows * padding; i += blockDim.x) {
            gradient_tile[i / padding][l1_outputs + i % padding] = 0.0F;
        }
    }
    for (unsigned int i = threadIdx.x; i < rows; i += blockDim.x) {
        row_tile[i] = permutation[first + i];
        if constexpr (Kept) {
            const int row = permutation[first + i];
            const float factor = row >= 0 ? kept_factors[row] : 0.0F;
            if (factor != 0.0F) {
                factor_tile[i] = factor;
                slot_tile[i] = kept_slots[row];
            } else {
                row_tile[i] = -1;
            }
        }
        const int bucket = bucket_sorted[first + i];
        bucket_tile[i] = bucket >= 0 && static_cast<unsigned int>(bucket) < num_buckets ? bucket : -1;
    }
    __syncthreads();
    const unsigned int column = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int half = ft_dimension / 2;
    if (column >= half) {
        return;
    }
    const unsigned int combined_column = combined_offset + column;
    constexpr bool AddShared = Shared && MaxOutputs > 32;
    constexpr bool KeepShared = Shared && !AddShared;
    float shared_w[MaxOutputs];
    float bucket_w[MaxOutputs];
#pragma unroll
    for (unsigned int o = 0; o < MaxOutputs; ++o) {
        bucket_w[o] = 0.0F;
        shared_w[o] = KeepShared && o < l1_outputs
            ? shared_weights[static_cast<unsigned long long>(combined_column) * l1_outputs + o]
            : 0.0F;
    }
    __shared__ float norm_tile[Norm ? kFtPostL1MaxRows : 1][kFtPostL1Warps];
    // A row without a bucket (-1) still needs the shared weights.
    int loaded_bucket = AddShared ? -2 : -1;
    float sum_a = 0.0F;
    float sum_b = 0.0F;
    for (unsigned int local_row = 0; local_row < rows; ++local_row) {
        const int row = row_tile[local_row];
        if (row < 0) {
            continue;
        }
        const int bucket = bucket_tile[local_row];
        if ((AddShared || bucket >= 0) && bucket != loaded_bucket) {
#pragma unroll
            for (unsigned int o = 0; o < MaxOutputs; ++o) {
                bucket_w[o] = bucket >= 0 && o < l1_outputs
                    ? l1_weights[(static_cast<unsigned long long>(bucket) * l1_outputs + o) *
                                     ft_dimension +
                                 combined_column]
                    : 0.0F;
                if (AddShared && o < l1_outputs) {
                    bucket_w[o] += shared_weights[
                        static_cast<unsigned long long>(combined_column) * l1_outputs + o];
                }
            }
            loaded_bucket = bucket;
        }
        float from_bucket = 0.0F;
        float from_shared = 0.0F;
#pragma unroll
        for (unsigned int start = 0; start < MaxOutputs; start += kFtPostL1OutputGroup) {
            if (!padded || start < l1_outputs) {
#pragma unroll
                for (unsigned int o = start; o < start + kFtPostL1OutputGroup; ++o) {
                    if (padded || o < l1_outputs) {
                        const float g = gradient_tile[local_row][o];
                        from_bucket = fmaf(g, bucket_w[o], from_bucket);
                        if constexpr (KeepShared) {
                            from_shared = fmaf(g, shared_w[o], from_shared);
                        }
                    }
                }
            }
        }
        if (!AddShared && bucket < 0) {
            from_bucket = 0.0F;
        }
        const float dy = from_bucket + from_shared;
        const unsigned long long base = static_cast<unsigned long long>(row) * ft_dimension;
        const FtActivationPair y = load_ft_activation_pair(ft_output + base, bias, column, half);
        const float grad_a = y.pass_a ? dy * y.b * scale : 0.0F;
        const float grad_b = y.pass_b ? dy * y.a * scale : 0.0F;
        Gradient* target = ft_gradient + base;
        if constexpr (Kept) {
            target = ft_gradient + static_cast<unsigned long long>(slot_tile[local_row]) * ft_dimension;
        }
        if constexpr (sizeof(Gradient) == sizeof(float)) {
            target[column] = grad_a;
            target[half + column] = grad_b;
        } else {
            const float clamped_a = native_clamp_half(grad_a * gradient_scale, clamp_counter);
            const float clamped_b = native_clamp_half(grad_b * gradient_scale, clamp_counter);
            const __half stored_a = __float2half_rn(clamped_a);
            const __half stored_b = __float2half_rn(clamped_b);
            target[column] = stored_a;
            target[half + column] = stored_b;
            if (Norm && (!General || norm_parts != nullptr)) {
                const float a = __half2float(stored_a);
                const float b = __half2float(stored_b);
                float square = a * a + b * b;
#pragma unroll
                for (int distance = 16; distance > 0; distance /= 2) {
                    square += __shfl_down_sync(0xffffffffU, square, distance);
                }
                if (threadIdx.x % 32 == 0) {
                    norm_tile[local_row][threadIdx.x / 32] = square;
                }
            }
        }
        sum_a += Kept ? grad_a * factor_tile[local_row] : grad_a;
        sum_b += Kept ? grad_b * factor_tile[local_row] : grad_b;
    }
    atomicAdd(bias_gradient + column, sum_a);
    atomicAdd(bias_gradient + half + column, sum_b);
    if (Norm && (!General || norm_parts != nullptr)) {
        __syncthreads();
        if (threadIdx.x < rows && row_tile[threadIdx.x] >= 0) {
            float square = 0.0F;
#pragma unroll
            for (unsigned int warp = 0; warp < kFtPostL1Warps; ++warp) {
                if (!General || blockIdx.x * kFtPostL1Columns + warp * 32U < half) {
                    square += norm_tile[threadIdx.x][warp];
                }
            }
            norm_parts[static_cast<unsigned long long>(row_tile[threadIdx.x]) * norm_stride +
                       norm_offset + blockIdx.x] = square;
        }
    }
}

extern "C" __global__ void ft_post_grad_from_l1(
    const float* l1_output_gradient_sorted,
    unsigned long long,
    const int* permutation,
    unsigned long long,
    const int* bucket_sorted,
    unsigned long long,
    const float* l1_weights,
    unsigned long long,
    const float* shared_weights,
    unsigned long long,
    const float* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    float* ft_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int padded_batch,
    unsigned int ft_dimension,
    unsigned int l1_outputs,
    unsigned int num_buckets,
    unsigned int combined_offset,
    unsigned int rows_per_block,
    float scale
) {
    native_ft_post_grad_from_l1<32>(
        l1_output_gradient_sorted, permutation, bucket_sorted, l1_weights, shared_weights,
        ft_output, bias, ft_gradient, bias_gradient, nullptr, padded_batch, ft_dimension,
        l1_outputs, num_buckets, combined_offset, rows_per_block, scale, 1.0F
    );
}

extern "C" __global__ void ft_post_grad_from_l1_fp16(
    const float* l1_output_gradient_sorted,
    unsigned long long,
    const int* permutation,
    unsigned long long,
    const int* bucket_sorted,
    unsigned long long,
    const float* l1_weights,
    unsigned long long,
    const float* shared_weights,
    unsigned long long,
    const __half* ft_output,
    unsigned long long,
    const float* bias,
    unsigned long long,
    __half* ft_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned long long* clamp_counter,
    unsigned long long,
    unsigned int padded_batch,
    unsigned int ft_dimension,
    unsigned int l1_outputs,
    unsigned int num_buckets,
    unsigned int combined_offset,
    unsigned int rows_per_block,
    float scale,
    float gradient_scale
) {
    native_ft_post_grad_from_l1<32>(
        l1_output_gradient_sorted, permutation, bucket_sorted, l1_weights, shared_weights,
        ft_output, bias, ft_gradient, bias_gradient, clamp_counter, padded_batch, ft_dimension,
        l1_outputs, num_buckets, combined_offset, rows_per_block, scale, gradient_scale
    );
}

// Kernel parameter; must match `FtPostGradL1Args` of the trainer.
struct FtPostGradL1Args {
    const float* l1_output_gradient_sorted;
    const int* permutation;
    const int* bucket_sorted;
    const float* l1_weights;
    const float* shared_weights;
    const void* ft_output;
    const float* bias;
    void* ft_gradient;
    float* bias_gradient;
    unsigned long long* clamp_counter;
    // Null unless the squared norms are wanted.
    float* norm_parts;
    // Read only by the `_kept` kernels.
    const float* kept_factors;
    const unsigned int* kept_slots;
    unsigned int padded_batch;
    unsigned int ft_dimension;
    unsigned int l1_outputs;
    unsigned int num_buckets;
    unsigned int combined_offset;
    unsigned int rows_per_block;
    float scale;
    float gradient_scale;
    unsigned int norm_stride;
    unsigned int norm_offset;
};
static_assert(sizeof(FtPostGradL1Args) == 144);

template <unsigned int MaxOutputs, bool Shared, bool Kept, typename Value, typename Activation>
__device__ __forceinline__ void ft_post_grad_from_l1_outputs(
    const FtPostGradL1Args& a, unsigned int l1_outputs, bool padded
) {
    native_ft_post_grad_from_l1<MaxOutputs, Shared, !Kept && sizeof(Value) == 2, true, Kept>(
        a.l1_output_gradient_sorted, a.permutation, a.bucket_sorted, a.l1_weights,
        a.shared_weights, static_cast<const Activation*>(a.ft_output), a.bias,
        static_cast<Value*>(a.ft_gradient), a.bias_gradient, a.clamp_counter, a.padded_batch,
        a.ft_dimension, l1_outputs, a.num_buckets, a.combined_offset, a.rows_per_block, a.scale,
        a.gradient_scale, a.norm_parts, a.norm_stride, a.norm_offset, padded,
        a.kept_factors, a.kept_slots
    );
}

// Takes up to `MaxOutputs` L1 outputs. The full count gets its own copy of the loops, with the
// count known to the compiler.
template <unsigned int MaxOutputs, bool Shared, typename Value, typename Activation = Value,
          bool Kept = false>
__device__ __forceinline__ void ft_post_grad_from_l1_max(const FtPostGradL1Args& a) {
    if (a.l1_outputs == MaxOutputs) {
        ft_post_grad_from_l1_outputs<MaxOutputs, Shared, Kept, Value, Activation>(a, MaxOutputs, false);
    } else {
        ft_post_grad_from_l1_outputs<MaxOutputs, Shared, Kept, Value, Activation>(a, a.l1_outputs, (MaxOutputs > 32));
    }
}

extern "C" __global__ void ft_post_grad_from_l1_max48(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<48, true, float>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max64(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<64, true, float>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max16_fp16(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<16, true, __half>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max32_fp16(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<32, true, __half>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max48_fp16(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<48, true, __half>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max64_fp16(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<64, true, __half>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max16_fp16_bucket_only(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<16, false, __half>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max32_fp16_bucket_only(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<32, false, __half>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max48_fp16_bucket_only(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<48, false, __half>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max64_fp16_bucket_only(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<64, false, __half>(args);
}

// Byte activations exist only on steps where the shared weights are folded into the buckets and
// zeroed, so these leave the shared weights out.
extern "C" __global__ void ft_post_grad_from_l1_max16_u8(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<16, false, __half, unsigned char>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max32_u8(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<32, false, __half, unsigned char>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max48_u8(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<48, false, __half, unsigned char>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max64_u8(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<64, false, __half, unsigned char>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max16_fp16_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<16, true, __half, __half, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max32_fp16_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<32, true, __half, __half, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max48_fp16_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<48, true, __half, __half, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max64_fp16_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<64, true, __half, __half, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max16_fp16_bucket_only_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<16, false, __half, __half, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max32_fp16_bucket_only_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<32, false, __half, __half, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max48_fp16_bucket_only_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<48, false, __half, __half, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max64_fp16_bucket_only_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<64, false, __half, __half, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max16_u8_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<16, false, __half, unsigned char, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max32_u8_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<32, false, __half, unsigned char, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max48_u8_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<48, false, __half, unsigned char, true>(args);
}

extern "C" __global__ void ft_post_grad_from_l1_max64_u8_kept(const FtPostGradL1Args args) {
    ft_post_grad_from_l1_max<64, false, __half, unsigned char, true>(args);
}

// The entry points for exactly 16 outputs. Those with a norm need `ft_dimension / 2`
// to be a multiple of `kFtPostL1Columns`.
extern "C" __global__ void ft_post_grad_from_l1_16(
    const float* l1_output_gradient_sorted, unsigned long long,
    const int* permutation, unsigned long long,
    const int* bucket_sorted, unsigned long long,
    const float* l1_weights, unsigned long long,
    const float* shared_weights, unsigned long long,
    const float* ft_output, unsigned long long,
    const float* bias, unsigned long long,
    float* ft_gradient, unsigned long long,
    float* bias_gradient, unsigned long long,
    unsigned int padded_batch,
    unsigned int ft_dimension,
    unsigned int,
    unsigned int num_buckets,
    unsigned int combined_offset,
    unsigned int rows_per_block,
    float scale
) {
    native_ft_post_grad_from_l1<16>(
        l1_output_gradient_sorted, permutation, bucket_sorted, l1_weights, shared_weights,
        ft_output, bias, ft_gradient, bias_gradient, nullptr, padded_batch, ft_dimension,
        16, num_buckets, combined_offset, rows_per_block, scale, 1.0F
    );
}

extern "C" __global__ void ft_post_grad_from_l1_16_fp16(
    const float* l1_output_gradient_sorted, unsigned long long,
    const int* permutation, unsigned long long,
    const int* bucket_sorted, unsigned long long,
    const float* l1_weights, unsigned long long,
    const float* shared_weights, unsigned long long,
    const __half* ft_output, unsigned long long,
    const float* bias, unsigned long long,
    __half* ft_gradient, unsigned long long,
    float* bias_gradient, unsigned long long,
    unsigned long long* clamp_counter, unsigned long long,
    unsigned int padded_batch,
    unsigned int ft_dimension,
    unsigned int,
    unsigned int num_buckets,
    unsigned int combined_offset,
    unsigned int rows_per_block,
    float scale,
    float gradient_scale
) {
    native_ft_post_grad_from_l1<16>(
        l1_output_gradient_sorted, permutation, bucket_sorted, l1_weights, shared_weights,
        ft_output, bias, ft_gradient, bias_gradient, clamp_counter, padded_batch, ft_dimension,
        16, num_buckets, combined_offset, rows_per_block, scale, gradient_scale
    );
}

extern "C" __global__ void ft_post_grad_from_l1_16_fp16_bucket_only(
    const float* l1_output_gradient_sorted, unsigned long long,
    const int* permutation, unsigned long long,
    const int* bucket_sorted, unsigned long long,
    const float* l1_weights, unsigned long long,
    const float* shared_weights, unsigned long long,
    const __half* ft_output, unsigned long long,
    const float* bias, unsigned long long,
    __half* ft_gradient, unsigned long long,
    float* bias_gradient, unsigned long long,
    unsigned long long* clamp_counter, unsigned long long,
    float* norm_parts, unsigned long long,
    unsigned int padded_batch,
    unsigned int ft_dimension,
    unsigned int num_buckets,
    unsigned int combined_offset,
    unsigned int rows_per_block,
    float scale,
    float gradient_scale,
    unsigned int norm_stride,
    unsigned int norm_offset
) {
    native_ft_post_grad_from_l1<16, false, false>(
        l1_output_gradient_sorted, permutation, bucket_sorted, l1_weights, shared_weights,
        ft_output, bias, ft_gradient, bias_gradient, clamp_counter, padded_batch, ft_dimension,
        16, num_buckets, combined_offset, rows_per_block, scale, gradient_scale, norm_parts,
        norm_stride, norm_offset
    );
}

extern "C" __global__ void ft_post_grad_from_l1_16_fp16_norm(
    const float* l1_output_gradient_sorted, unsigned long long,
    const int* permutation, unsigned long long,
    const int* bucket_sorted, unsigned long long,
    const float* l1_weights, unsigned long long,
    const float* shared_weights, unsigned long long,
    const __half* ft_output, unsigned long long,
    const float* bias, unsigned long long,
    __half* ft_gradient, unsigned long long,
    float* bias_gradient, unsigned long long,
    unsigned long long* clamp_counter, unsigned long long,
    float* norm_parts, unsigned long long,
    unsigned int padded_batch,
    unsigned int ft_dimension,
    unsigned int num_buckets,
    unsigned int combined_offset,
    unsigned int rows_per_block,
    float scale,
    float gradient_scale,
    unsigned int norm_stride,
    unsigned int norm_offset
) {
    native_ft_post_grad_from_l1<16, true, true>(
        l1_output_gradient_sorted, permutation, bucket_sorted, l1_weights, shared_weights,
        ft_output, bias, ft_gradient, bias_gradient, clamp_counter, padded_batch, ft_dimension,
        16, num_buckets, combined_offset, rows_per_block, scale, gradient_scale, norm_parts,
        norm_stride, norm_offset
    );
}

extern "C" __global__ void ft_post_grad_from_l1_16_fp16_bucket_only_norm(
    const float* l1_output_gradient_sorted, unsigned long long,
    const int* permutation, unsigned long long,
    const int* bucket_sorted, unsigned long long,
    const float* l1_weights, unsigned long long,
    const float* shared_weights, unsigned long long,
    const __half* ft_output, unsigned long long,
    const float* bias, unsigned long long,
    __half* ft_gradient, unsigned long long,
    float* bias_gradient, unsigned long long,
    unsigned long long* clamp_counter, unsigned long long,
    float* norm_parts, unsigned long long,
    unsigned int padded_batch,
    unsigned int ft_dimension,
    unsigned int num_buckets,
    unsigned int combined_offset,
    unsigned int rows_per_block,
    float scale,
    float gradient_scale,
    unsigned int norm_stride,
    unsigned int norm_offset
) {
    native_ft_post_grad_from_l1<16, false, true>(
        l1_output_gradient_sorted, permutation, bucket_sorted, l1_weights, shared_weights,
        ft_output, bias, ft_gradient, bias_gradient, clamp_counter, padded_batch, ft_dimension,
        16, num_buckets, combined_offset, rows_per_block, scale, gradient_scale, norm_parts,
        norm_stride, norm_offset
    );
}

extern "C" __global__ void dense_mm_fwd_bucket(
    const float* input,
    unsigned long long,
    const float* weights,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int input_dimension,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * output_dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / output_dimension);
    const unsigned int output_index = static_cast<unsigned int>(i % output_dimension);
    const int bucket = bucket_idx[row];
    if (bucket < 0 || static_cast<unsigned int>(bucket) >= num_buckets) {
        output[i] = 0.0F;
        return;
    }
    const unsigned long long weight_base =
        (static_cast<unsigned long long>(bucket) * output_dimension + output_index) * input_dimension;
    const unsigned long long input_base = static_cast<unsigned long long>(row) * input_dimension;
    float accumulator = bias[static_cast<unsigned long long>(bucket) * output_dimension + output_index];
    for (unsigned int input_index = 0; input_index < input_dimension; ++input_index) {
        accumulator += input[input_base + input_index] * weights[weight_base + input_index];
    }
    output[i] = accumulator;
}

// Per-bucket and shared L1 layers over bucket-sorted rows, writing
// `l1_total = (bucket bias + x . w[bucket]) + ((x . shared_w) + shared bias)` to row
// `permutation[sorted_row]` of the original order. One block computes a 16-row x 16-output tile.
// Bucket segments start on 16-row boundaries, so the whole tile uses the bucket of its first row
// and the X, W and shared-W chunks are staged in shared memory once per tile. Each thread keeps
// one ascending-`k` accumulation per term. Rows of invalid buckets (their own sorted bin) take 0
// for the bucket term but still get the shared term; padding rows (`permutation < 0`) are skipped.
// `shared_w` is `[input_dimension][output_dimension]` row-major. `xs` rows are padded by 4 floats
// so the two rows a warp reads land on different banks, and the transposed `ws` rows by 1 float so
// the per-lane output index spreads the stores over banks. Launch with 256 threads per block and
// `grid.y = ceil(output_dimension / 16)`; `input_dimension % 16 == 0` keeps every float4 aligned.
extern "C" __global__ void dense_mm_fwd_l1_with_shared_sorted(
    const float* input,
    unsigned long long,
    const float* weights,
    unsigned long long,
    const float* bias,
    unsigned long long,
    const float* shared_weights,
    unsigned long long,
    const float* shared_bias,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    const int* permutation,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int batch,
    unsigned int input_dimension,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    constexpr unsigned int TILE = 16;
    constexpr unsigned int CHUNK = 64;
    __shared__ __align__(16) float xs[TILE][CHUNK + 4];
    __shared__ float ws[CHUNK][TILE + 1];
    __shared__ float shared_ws[CHUNK][TILE + 1];
    const unsigned int local_row = threadIdx.x / TILE;
    const unsigned int local_output = threadIdx.x % TILE;
    const unsigned int tile_row = blockIdx.x * TILE;
    if (tile_row >= batch) {
        return;
    }
    const unsigned int first_output = blockIdx.y * TILE;
    const unsigned int row = tile_row + local_row;
    const unsigned int output_index = first_output + local_output;
    const int bucket = bucket_idx[tile_row];
    const bool bucket_valid = bucket >= 0 && static_cast<unsigned int>(bucket) < num_buckets;
    const unsigned long long weight_row0 = bucket_valid
        ? static_cast<unsigned long long>(bucket) * output_dimension + first_output
        : 0;
    const bool active = row < batch && output_index < output_dimension;
    float accumulator = active && bucket_valid
        ? bias[static_cast<unsigned long long>(bucket) * output_dimension + output_index]
        : 0.0F;
    float shared_accumulator = 0.0F;
    const unsigned int load_index = threadIdx.x / TILE;
    const unsigned int load_column = (threadIdx.x % TILE) * 4;
    for (unsigned int base = 0; base < input_dimension; base += CHUNK) {
        const unsigned int width =
            input_dimension - base < CHUNK ? input_dimension - base : CHUNK;
        float4 x4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        float4 w4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        if (load_column < width) {
            const unsigned int x_row = tile_row + load_index;
            if (x_row < batch) {
                x4 = *reinterpret_cast<const float4*>(
                    input + static_cast<unsigned long long>(x_row) * input_dimension + base + load_column
                );
            }
            if (bucket_valid && first_output + load_index < output_dimension) {
                w4 = *reinterpret_cast<const float4*>(
                    weights + (weight_row0 + load_index) * input_dimension + base + load_column
                );
            }
        }
        *reinterpret_cast<float4*>(&xs[load_index][load_column]) = x4;
        ws[load_column + 0][load_index] = w4.x;
        ws[load_column + 1][load_index] = w4.y;
        ws[load_column + 2][load_index] = w4.z;
        ws[load_column + 3][load_index] = w4.w;
        for (unsigned int e = threadIdx.x; e < CHUNK * TILE; e += blockDim.x) {
            const unsigned int k = e / TILE;
            const unsigned int o = e % TILE;
            shared_ws[k][o] = k < width && first_output + o < output_dimension
                ? shared_weights[static_cast<unsigned long long>(base + k) * output_dimension
                                 + first_output + o]
                : 0.0F;
        }
        __syncthreads();
        for (unsigned int k = 0; k < width; ++k) {
            const float x = xs[local_row][k];
            accumulator += x * ws[k][local_output];
            shared_accumulator += x * shared_ws[k][local_output];
        }
        __syncthreads();
    }
    if (!active) {
        return;
    }
    const int destination = permutation[row];
    if (destination < 0) {
        return;
    }
    const float shared_term = shared_accumulator + shared_bias[output_index];
    output[static_cast<unsigned long long>(destination) * output_dimension + output_index] =
        accumulator + shared_term;
}

extern "C" __global__ void dense_mm_bwd_input_bucket(
    const float* output_gradient,
    unsigned long long,
    const float* weights,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    float* input_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int input_dimension,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * input_dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / input_dimension);
    const unsigned int input_index = static_cast<unsigned int>(i % input_dimension);
    const int bucket = bucket_idx[row];
    if (bucket < 0 || static_cast<unsigned int>(bucket) >= num_buckets) {
        input_gradient[i] = 0.0F;
        return;
    }
    float accumulator = 0.0F;
    for (unsigned int output_index = 0; output_index < output_dimension; ++output_index) {
        const unsigned long long weight_index =
            (static_cast<unsigned long long>(bucket) * output_dimension + output_index) *
                input_dimension +
            input_index;
        accumulator +=
            output_gradient[static_cast<unsigned long long>(row) * output_dimension + output_index] *
            weights[weight_index];
    }
    input_gradient[i] = accumulator;
}

extern "C" __global__ void dense_mm_bwd_input_tiled(
    const float* output_gradient,
    unsigned long long,
    const float* weights,
    unsigned long long,
    float* input_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int input_dimension,
    unsigned int output_dimension
) {
    const unsigned int input_tiles = input_dimension / 16U;
    const unsigned int batch_tile = blockIdx.x / input_tiles;
    const unsigned int input_tile = blockIdx.x % input_tiles;
    const unsigned int row = batch_tile * 16U + (threadIdx.x >> 4);
    const unsigned int input_index = input_tile * 16U + (threadIdx.x & 15U);
    if (row >= batch || input_index >= input_dimension) {
        return;
    }
    float accumulator = 0.0F;
    for (unsigned int output_index = 0; output_index < output_dimension; ++output_index) {
        accumulator +=
            output_gradient[static_cast<unsigned long long>(row) * output_dimension + output_index] *
            weights[static_cast<unsigned long long>(input_index) * output_dimension + output_index];
    }
    input_gradient[static_cast<unsigned long long>(row) * input_dimension + input_index] = accumulator;
}

// `dense_mm_bwd_input_tiled` with a 16-row x 64-input tile per block; each thread owns 4 inputs
// spaced 16 apart. The tile's output-gradient rows and weight rows pass through shared memory in
// 16-wide slices of the reduction axis, so global reads are contiguous row segments and each
// staged gradient value feeds 4 outputs. Every output accumulates `output_index` in ascending
// order like the narrow kernel, so both write identical values. `input_dimension` must be a
// multiple of 64 and the grid `(batch / 16) * (input_dimension / 64)` blocks.
extern "C" __global__ void dense_mm_bwd_input_tiled_wide(
    const float* output_gradient,
    unsigned long long,
    const float* weights,
    unsigned long long,
    float* input_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int input_dimension,
    unsigned int output_dimension
) {
    __shared__ float gradient_tile[16][17];
    __shared__ float weight_tile[64][17];
    const unsigned int input_tiles = input_dimension / 64U;
    const unsigned int batch_tile = blockIdx.x / input_tiles;
    const unsigned int input_tile = blockIdx.x % input_tiles;
    const unsigned int local_row = threadIdx.x >> 4;
    const unsigned int local_column = threadIdx.x & 15U;
    const unsigned int row = batch_tile * 16U + local_row;
    float accumulators[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (unsigned int base = 0; base < output_dimension; base += 16U) {
        const unsigned int output_index = base + local_column;
        const bool in_range = output_index < output_dimension;
        gradient_tile[local_row][local_column] =
            row < batch && in_range
                ? output_gradient[static_cast<unsigned long long>(row) * output_dimension + output_index]
                : 0.0F;
#pragma unroll
        for (unsigned int part = 0; part < 4U; ++part) {
            const unsigned int weight_row = input_tile * 64U + part * 16U + local_row;
            weight_tile[part * 16U + local_row][local_column] =
                weight_row < input_dimension && in_range
                    ? weights[static_cast<unsigned long long>(weight_row) * output_dimension + output_index]
                    : 0.0F;
        }
        __syncthreads();
        const unsigned int count = min(16U, output_dimension - base);
        for (unsigned int j = 0; j < count; ++j) {
            const float gradient = gradient_tile[local_row][j];
#pragma unroll
            for (unsigned int part = 0; part < 4U; ++part) {
                accumulators[part] += gradient * weight_tile[part * 16U + local_column][j];
            }
        }
        __syncthreads();
    }
    if (row < batch) {
#pragma unroll
        for (unsigned int part = 0; part < 4U; ++part) {
            const unsigned int input_index = input_tile * 64U + part * 16U + local_column;
            if (input_index < input_dimension) {
                input_gradient[static_cast<unsigned long long>(row) * input_dimension + input_index] =
                    accumulators[part];
            }
        }
    }
}

extern "C" __global__ void dense_mm_bwd_input_bucket_tiled_sorted_scatter(
    const float* output_gradient,
    unsigned long long,
    const float* weights,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    const int* permutation,
    unsigned long long,
    float* input_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int input_dimension,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    const unsigned int sorted_row = blockIdx.y * 16U + (threadIdx.x >> 4);
    const unsigned int input_index = blockIdx.x * 16U + (threadIdx.x & 15U);
    if (sorted_row >= batch || input_index >= input_dimension) {
        return;
    }
    const int destination_row = permutation[sorted_row];
    if (destination_row < 0) {
        return;
    }
    const int bucket = bucket_idx[blockIdx.y * 16U];
    if (bucket < 0 || static_cast<unsigned int>(bucket) >= num_buckets) {
        input_gradient[static_cast<unsigned long long>(destination_row) * input_dimension + input_index] =
            0.0F;
        return;
    }
    float accumulator = 0.0F;
    for (unsigned int output_index = 0; output_index < output_dimension; ++output_index) {
        accumulator +=
            output_gradient[static_cast<unsigned long long>(sorted_row) * output_dimension + output_index] *
            weights[(static_cast<unsigned long long>(bucket) * output_dimension + output_index) *
                        input_dimension +
                    input_index];
    }
    input_gradient[static_cast<unsigned long long>(destination_row) * input_dimension + input_index] =
        accumulator;
}

extern "C" __global__ void dense_mm_bwd_weight_bucket_tiled_l1_sorted(
    const float* input,
    unsigned long long,
    const float* output_gradient,
    unsigned long long,
    const unsigned int* bucket_offsets,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    unsigned int padded_batch,
    unsigned int input_dimension,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    const unsigned int input_tiles = input_dimension / 16U;
    const unsigned int input_tile = blockIdx.x % input_tiles;
    const unsigned int output_tile = blockIdx.x / input_tiles;
    const unsigned int input_index = input_tile * 16U + (threadIdx.x >> 4);
    const unsigned int output_index = output_tile * 16U + (threadIdx.x & 15U);
    const unsigned int bucket = blockIdx.z;
    if (bucket >= num_buckets || input_index >= input_dimension || output_index >= output_dimension) {
        return;
    }
    const unsigned int bucket_start = bucket_offsets[bucket];
    const unsigned int bucket_end = min(bucket_offsets[bucket + 1U], padded_batch);
    const unsigned int bucket_tiles = (bucket_end - bucket_start) / 16U;
    const unsigned int tiles_per_split =
        (bucket_tiles + gridDim.y - 1U) / gridDim.y;
    const unsigned int first_tile = blockIdx.y * tiles_per_split;
    const unsigned int last_tile = min(first_tile + tiles_per_split, bucket_tiles);
    float accumulator = 0.0F;
    for (unsigned int tile = first_tile; tile < last_tile; ++tile) {
        const unsigned int first_row = bucket_start + tile * 16U;
        for (unsigned int lane = 0; lane < 16U; ++lane) {
            const unsigned int row = first_row + lane;
            accumulator +=
                input[static_cast<unsigned long long>(row) * input_dimension + input_index] *
                output_gradient[static_cast<unsigned long long>(row) * output_dimension + output_index];
        }
    }
    const unsigned long long index =
        (static_cast<unsigned long long>(bucket) * output_dimension + output_index) * input_dimension +
        input_index;
    atomicAdd(weight_gradient + index, accumulator);
}

struct BucketGradientChunk {
    unsigned int bucket;
    unsigned int first;
    unsigned int end;
};

// Rounding offsets down and adding the bucket index reserves enough chunks
// for every segment, including those that cross a chunk boundary.
static __device__ __forceinline__ BucketGradientChunk bucket_gradient_chunk(
    const unsigned int* offsets,
    const unsigned int* counts,
    unsigned int chunk,
    unsigned int row_shift,
    unsigned int num_buckets
) {
    unsigned int bucket = 0;
    unsigned int limit = num_buckets;
    while (bucket + 1U < limit) {
        const unsigned int mid = bucket + (limit - bucket) / 2U;
        const unsigned int mid_chunk = (offsets[mid] >> row_shift) + mid;
        if (mid_chunk <= chunk) {
            bucket = mid;
        } else {
            limit = mid;
        }
    }

    const unsigned int start = offsets[bucket];
    const unsigned int first_chunk = (start >> row_shift) + bucket;
    const unsigned int first_row = start + ((chunk - first_chunk) << row_shift);
    const unsigned int end_row = min(start + counts[bucket], first_row + (1U << row_shift));
    return {bucket, first_row, end_row};
}

// L1 weight gradient from the integer activations `level / 127`:
//   weight_gradient[g][o][i] += sum over rows of bucket g of gradient[row][o] * level[row][i] / 127
// Rows are bucket-sorted. A block reads one chunk of a bucket for `4 * blockDim.x` input columns;
// each thread keeps the 4 x 16 sums of its columns in registers. `blockIdx.y` is the chunk and
// `blockIdx.z` a tile of 16 outputs. `Single` fixes `outputs` to 16, which is one tile.
template <bool Single>
__device__ __forceinline__ void native_l1_weight_grad_from_levels(
    const signed char* levels,
    const float* output_gradient,
    const unsigned int* bucket_offsets,
    const unsigned int* bucket_counts,
    float* weight_gradient,
    unsigned int row_shift,
    unsigned int input_dimension,
    unsigned int num_buckets,
    unsigned int outputs
) {
    constexpr unsigned int TILE = 64;
    constexpr unsigned int OUTPUTS = 16;
    __shared__ float4 gradient_tile[TILE][OUTPUTS / 4];
    const auto chunk =
        bucket_gradient_chunk(bucket_offsets, bucket_counts, blockIdx.y, row_shift, num_buckets);
    if (chunk.first >= chunk.end) {
        return;
    }
    const unsigned int column = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    float sums[OUTPUTS][4];
#pragma unroll
    for (unsigned int o = 0; o < OUTPUTS; ++o) {
#pragma unroll
        for (unsigned int c = 0; c < 4; ++c) {
            sums[o][c] = 0.0F;
        }
    }
    const unsigned int first_output = Single ? 0U : blockIdx.z * OUTPUTS;
    for (unsigned int first = chunk.first; first < chunk.end; first += TILE) {
        const unsigned int rows = min(TILE, chunk.end - first);
        if constexpr (Single) {
            const auto* gradient = reinterpret_cast<const float4*>(output_gradient);
            for (unsigned int k = threadIdx.x; k < rows * (OUTPUTS / 4); k += blockDim.x) {
                gradient_tile[k / (OUTPUTS / 4)][k % (OUTPUTS / 4)] =
                    gradient[static_cast<unsigned long long>(first) * (OUTPUTS / 4) + k];
            }
        } else {
            // Rows need not be aligned to four values, and the last tile can be partly empty.
            auto* tile = reinterpret_cast<float*>(gradient_tile);
            for (unsigned int k = threadIdx.x; k < rows * OUTPUTS; k += blockDim.x) {
                const unsigned int o = first_output + k % OUTPUTS;
                tile[k] = o < outputs
                    ? output_gradient[static_cast<unsigned long long>(first + k / OUTPUTS) * outputs + o]
                    : 0.0F;
            }
        }
        __syncthreads();
        if (column < input_dimension) {
            const signed char* source =
                levels + static_cast<unsigned long long>(first) * input_dimension + column;
            for (unsigned int row = 0; row < rows; ++row, source += input_dimension) {
                const char4 packed = *reinterpret_cast<const char4*>(source);
                const float level[4] = {
                    static_cast<float>(packed.x), static_cast<float>(packed.y),
                    static_cast<float>(packed.z), static_cast<float>(packed.w)
                };
#pragma unroll
                for (unsigned int q = 0; q < OUTPUTS / 4; ++q) {
                    const float4 g = gradient_tile[row][q];
#pragma unroll
                    for (unsigned int c = 0; c < 4; ++c) {
                        sums[4 * q][c] = fmaf(g.x, level[c], sums[4 * q][c]);
                        sums[4 * q + 1][c] = fmaf(g.y, level[c], sums[4 * q + 1][c]);
                        sums[4 * q + 2][c] = fmaf(g.z, level[c], sums[4 * q + 2][c]);
                        sums[4 * q + 3][c] = fmaf(g.w, level[c], sums[4 * q + 3][c]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (column >= input_dimension) {
        return;
    }
#pragma unroll
    for (unsigned int o = 0; o < OUTPUTS; ++o) {
        if (!Single && first_output + o >= outputs) {
            break;
        }
        float* destination = weight_gradient +
            static_cast<unsigned long long>(chunk.bucket * (Single ? OUTPUTS : outputs) +
                                            first_output + o) * input_dimension + column;
#pragma unroll
        for (unsigned int c = 0; c < 4; ++c) {
            atomicAdd(destination + c, sums[o][c] / 127.0F);
        }
    }
}

extern "C" __global__ void l1_weight_grad_from_levels(
    const signed char* levels, unsigned long long,
    const float* output_gradient, unsigned long long,
    const unsigned int* bucket_offsets, unsigned long long,
    const unsigned int* bucket_counts, unsigned long long,
    float* weight_gradient, unsigned long long,
    unsigned int row_shift,
    unsigned int input_dimension,
    unsigned int num_buckets
) {
    native_l1_weight_grad_from_levels<true>(levels, output_gradient, bucket_offsets, bucket_counts,
        weight_gradient, row_shift, input_dimension, num_buckets, 16);
}

extern "C" __global__ void l1_weight_grad_from_levels_tiled(
    const signed char* levels, unsigned long long,
    const float* output_gradient, unsigned long long,
    const unsigned int* bucket_offsets, unsigned long long,
    const unsigned int* bucket_counts, unsigned long long,
    float* weight_gradient, unsigned long long,
    unsigned int row_shift,
    unsigned int input_dimension,
    unsigned int num_buckets,
    unsigned int outputs
) {
    native_l1_weight_grad_from_levels<false>(levels, output_gradient, bucket_offsets, bucket_counts,
        weight_gradient, row_shift, input_dimension, num_buckets, outputs);
}

extern "C" __global__ void dense_mm_bwd_weight_bucket_grid_l2(
    const float* input,
    unsigned long long,
    const float* output_gradient,
    unsigned long long,
    const int* permutation,
    unsigned long long,
    const unsigned int* bucket_offsets,
    unsigned long long,
    const unsigned int* bucket_counts,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    unsigned int row_shift,
    unsigned int input_dimension,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    const unsigned int cell = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int cells_per_bucket = input_dimension * output_dimension;
    if (cell >= cells_per_bucket) {
        return;
    }
    const auto chunk =
        bucket_gradient_chunk(bucket_offsets, bucket_counts, blockIdx.y, row_shift, num_buckets);
    if (chunk.first >= chunk.end) {
        return;
    }

    const unsigned int input_index = cell % input_dimension;
    const unsigned int output_index = cell / input_dimension;
    float accumulator = 0.0F;
    for (unsigned int sorted_row = chunk.first; sorted_row < chunk.end; ++sorted_row) {
        const auto row = static_cast<unsigned long long>(permutation[sorted_row]);
        accumulator += input[row * input_dimension + input_index] *
                       output_gradient[row * output_dimension + output_index];
    }

    atomicAdd(weight_gradient + static_cast<unsigned long long>(chunk.bucket) * cells_per_bucket + cell,
              accumulator);
}

extern "C" __global__ void dense_mm_bwd_weight_bucket_grid_l3(
    const float* input,
    unsigned long long,
    const float* output_gradient,
    unsigned long long,
    const int* permutation,
    unsigned long long,
    const unsigned int* bucket_offsets,
    unsigned long long,
    const unsigned int* bucket_counts,
    unsigned long long,
    float* weight_gradient,
    unsigned long long,
    unsigned int row_shift,
    unsigned int input_dimension,
    unsigned int num_buckets
) {
    __shared__ float partial[256];
    const auto chunk =
        bucket_gradient_chunk(bucket_offsets, bucket_counts, blockIdx.x, row_shift, num_buckets);
    if (chunk.first >= chunk.end) {
        return;
    }

    const unsigned int input_index = threadIdx.x % input_dimension;
    const unsigned int lane = threadIdx.x / input_dimension;
    const unsigned int lanes = blockDim.x / input_dimension;
    float accumulator = 0.0F;
    for (unsigned int sorted_row = chunk.first + lane; sorted_row < chunk.end; sorted_row += lanes) {
        const auto row = static_cast<unsigned long long>(permutation[sorted_row]);
        accumulator += input[row * input_dimension + input_index] * output_gradient[row];
    }

    partial[threadIdx.x] = accumulator;
    __syncthreads();
    for (unsigned int offset = lanes / 2; offset > 0; offset /= 2) {
        if (lane < offset) {
            partial[threadIdx.x] += partial[threadIdx.x + offset * input_dimension];
        }
        __syncthreads();
    }

    if (lane == 0) {
        atomicAdd(weight_gradient + static_cast<unsigned long long>(chunk.bucket) * input_dimension +
                      input_index,
                  partial[threadIdx.x]);
    }
}

// 各 (row, output) 要素を1 thread が担当し bias_gradient[output] へ直接 global atomicAdd
// する。shared-memory 縮約は行わない。結果は縮約実装と fp32 の加算順の範囲で一致し、
// native⇔cuda-oxide の数値 parity test が許容誤差内で固定する。
extern "C" __global__ void bias_grad_l1_shared(
    const float* output_gradient,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int output_dimension
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * output_dimension;
    if (i < total) {
        atomicAdd(bias_gradient + i % output_dimension, output_gradient[i]);
    }
}

// 1 thread = 1 output 列。`output_index = threadIdx.x` と `output_index >= output_dimension`
// の early return により、`blockDim.x >= output_dimension` を満たさないと
// `[blockDim.x, output_dimension)` の列が処理されず脱落する。caller は block を
// `output_dimension` 以上で launch する契約 (host 側 launch 前に assert)。
extern "C" __global__ void bias_grad_bucket_shared_sorted(
    const float* output_gradient,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int padded_batch,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    const unsigned int output_index = threadIdx.x;
    const unsigned int first_row = blockIdx.x * 16U;
    if (output_index >= output_dimension || first_row >= padded_batch) {
        return;
    }
    const int bucket = bucket_idx[first_row];
    if (bucket < 0 || static_cast<unsigned int>(bucket) >= num_buckets) {
        return;
    }
    float accumulator = 0.0F;
    const unsigned int last_row = min(first_row + 16U, padded_batch);
    for (unsigned int row = first_row; row < last_row; ++row) {
        accumulator +=
            output_gradient[static_cast<unsigned long long>(row) * output_dimension + output_index];
    }
    atomicAdd(bias_gradient + static_cast<unsigned long long>(bucket) * output_dimension + output_index,
              accumulator);
}

extern "C" __global__ void bias_grad_bucket(
    const float* output_gradient,
    unsigned long long,
    const int* bucket_idx,
    unsigned long long,
    float* bias_gradient,
    unsigned long long,
    unsigned int batch,
    unsigned int output_dimension,
    unsigned int num_buckets
) {
    const unsigned long long i =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned long long total = static_cast<unsigned long long>(batch) * output_dimension;
    if (i >= total) {
        return;
    }
    const unsigned int row = static_cast<unsigned int>(i / output_dimension);
    const unsigned int output_index = static_cast<unsigned int>(i % output_dimension);
    const int bucket = bucket_idx[row];
    if (bucket >= 0 && static_cast<unsigned int>(bucket) < num_buckets) {
        atomicAdd(bias_gradient + static_cast<unsigned long long>(bucket) * output_dimension + output_index,
                  output_gradient[i]);
    }
}

extern "C" __global__ void clear_padding_rows_f32(
    const int* permutation,
    unsigned long long,
    float* output,
    unsigned long long,
    unsigned int dimension
) {
    const unsigned int row = blockIdx.x;
    if (permutation[row] >= 0) {
        return;
    }
    for (unsigned int col = threadIdx.x; col < dimension; col += blockDim.x) {
        output[static_cast<unsigned long long>(row) * dimension + col] = 0.0F;
    }
}

__host__ __device__ constexpr unsigned long long partial_ft_row_offset(
    unsigned row, unsigned width) {
    return static_cast<unsigned long long>(row) * width;
}

static_assert(partial_ft_row_offset(138510, 32768) == 4538695680ULL);

// Effect bucket count and factorizer mode of the piece rows, as `ft_piece_virtual_row` takes them.
__device__ __forceinline__ unsigned partial_ft_piece_fold_mode(
    const unsigned* shape, unsigned long long shape_len) {
    return shape_len > 10 ? shape[10] : 0;
}

extern "C" __global__ void partial_ft_fold(
    const float* weight, unsigned long long, const unsigned* pairs, unsigned long long pair_len,
    const unsigned* shape, unsigned long long shape_len, float* comb, unsigned long long n,
    unsigned int qat
) {
    unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    unsigned rows = shape[0], width = shape[3];
    unsigned long long base_n = partial_ft_row_offset(shape[1], rows);
    unsigned long long real_n = base_n + partial_ft_row_offset(shape[2], width);
    float value = weight[k];
    if (shape[6]) {
        unsigned long long partner;
        if (k < base_n) {
            const unsigned fold_mode = partial_ft_piece_fold_mode(shape, shape_len);
            partner = real_n + ft_piece_virtual_row(k / rows, shape[5], fold_mode) * rows + k % rows;
        } else {
            partner = ft_threat_partner_index((k - base_n) / width, (k - base_n) % width, width,
                real_n + partial_ft_row_offset(shape[5], rows), pairs, pair_len);
        }
        value += weight[partner];
    }
    if (qat) value = ft_qat_value(value, k >= base_n, qat == 2);
    if (shape[7]) value = __half2float(__float2half_rn(value));
    comb[k] = value;
}

extern "C" __global__ void partial_ft_fold_to_fp16(
    const float* weight, unsigned long long, const unsigned* pairs, unsigned long long pair_len,
    const unsigned* shape, unsigned long long shape_len, __half* comb, unsigned long long,
    unsigned int qat
) {
    const unsigned feature = blockIdx.x;
    const unsigned rows = shape[0], base = shape[1], width = shape[3], piece = shape[5];
    const bool threat = feature >= base;
    const unsigned row_width = threat ? width : rows;
    const auto base_n = partial_ft_row_offset(base, rows);
    const auto real_n = base_n + partial_ft_row_offset(shape[2], width);
    const auto start = threat ? base_n + partial_ft_row_offset(feature - base, width)
                              : partial_ft_row_offset(feature, rows);
    const bool factorized = shape[6] != 0;
    __shared__ unsigned long long virtual_start;
    if (factorized) {
        if (threadIdx.x == 0) {
            if (!threat) {
                const unsigned fold_mode = partial_ft_piece_fold_mode(shape, shape_len);
                virtual_start = real_n + ft_piece_virtual_row(feature, piece, fold_mode) * rows;
            } else {
                virtual_start = ft_threat_partner_index(feature - base, 0, width,
                    real_n + partial_ft_row_offset(piece, rows), pairs, pair_len);
            }
        }
        __syncthreads();
    }
    for (unsigned col = threadIdx.x; col < row_width; col += blockDim.x) {
        float value = weight[start + col];
        if (factorized) value = __fadd_rn(value, weight[virtual_start + col]);
        if (qat == 3) reinterpret_cast<signed char*>(comb)[start + col] = ft_i8_clamp(value);
        else comb[start + col] = __float2half_rn(qat ? ft_qat_value(value, threat, qat == 2) : value);
    }
}

// Threat square factors: each real Threat row also folds three shared rows (from square,
// to square, relative offset) listed in `square_partners[3 * row]`, relative to
// `square_base`. The shared rows are summed after the pair row, and the sum is added to the
// real weight, in the same order as the host export and `clamp_threat_ft_weights_squares`.
extern "C" __global__ void partial_ft_fold_squares(
    const float* weight, unsigned long long, const unsigned* pairs, unsigned long long pair_len,
    const unsigned* shape, unsigned long long, float* comb, unsigned long long n,
    const unsigned* square_partners, unsigned long long, unsigned long long square_base,
    unsigned int qat
) {
    unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    unsigned rows = shape[0], width = shape[3];
    unsigned long long base_n = partial_ft_row_offset(shape[1], rows);
    unsigned long long real_n = base_n + partial_ft_row_offset(shape[2], width);
    float value = weight[k];
    if (k < base_n) {
        value = __fadd_rn(value, weight[real_n + ft_piece_virtual_row(k / rows, shape[5], 0) * rows + k % rows]);
    } else {
        const unsigned feature = static_cast<unsigned>((k - base_n) / width);
        const unsigned column = static_cast<unsigned>((k - base_n) % width);
        const auto pair_index = ft_threat_partner_index(feature, column, width,
            real_n + partial_ft_row_offset(shape[5], rows), pairs, pair_len);
        value = __fadd_rn(value, threat_square_shared(
            weight, pair_index, square_partners, square_base, feature, width, column));
    }
    if (qat) value = ft_qat_value(value, k >= base_n, qat == 2);
    if (shape[7]) value = __half2float(__float2half_rn(value));
    comb[k] = value;
}

extern "C" __global__ void partial_ft_fold_squares_to_fp16(
    const float* weight, unsigned long long, const unsigned* pairs, unsigned long long pair_len,
    const unsigned* shape, unsigned long long, __half* comb, unsigned long long,
    const unsigned* square_partners, unsigned long long, unsigned long long square_base,
    unsigned int qat
) {
    const unsigned feature = blockIdx.x;
    const unsigned rows = shape[0], base = shape[1], width = shape[3], piece = shape[5];
    const bool threat = feature >= base;
    const unsigned row_width = threat ? width : rows;
    const auto base_n = partial_ft_row_offset(base, rows);
    const auto real_n = base_n + partial_ft_row_offset(shape[2], width);
    const auto start = threat ? base_n + partial_ft_row_offset(feature - base, width)
                              : partial_ft_row_offset(feature, rows);
    __shared__ unsigned long long virtual_start;
    if (threadIdx.x == 0) {
        virtual_start = threat
            ? ft_threat_partner_index(feature - base, 0, width,
                  real_n + partial_ft_row_offset(piece, rows), pairs, pair_len)
            : real_n + ft_piece_virtual_row(feature, piece, 0) * rows;
    }
    __syncthreads();
    for (unsigned col = threadIdx.x; col < row_width; col += blockDim.x) {
        const float shared = threat
            ? threat_square_shared(weight, virtual_start + col, square_partners, square_base,
                  feature - base, width, col)
            : weight[virtual_start + col];
        const float value = __fadd_rn(weight[start + col], shared);
        if (qat == 3) reinterpret_cast<signed char*>(comb)[start + col] = ft_i8_clamp(value);
        else comb[start + col] = __float2half_rn(qat ? ft_qat_value(value, threat, qat == 2) : value);
    }
}

extern "C" __global__ void partial_ft_fold_king_regions(
    const float* weight, unsigned long long, void* comb, unsigned long long,
    const unsigned* partners, unsigned long long real_rows,
    unsigned long long real_end, unsigned long long region_base,
    unsigned rows, unsigned piece_inputs, unsigned qat, unsigned half
) {
    const auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= partial_ft_row_offset(real_rows, rows)) return;
    const unsigned feature = i / rows;
    const unsigned group = partners[feature];
    if (group == ~0U) return;
    const unsigned col = i % rows;
    const auto global = real_end + partial_ft_row_offset(feature % piece_inputs, rows) + col;
    const auto region = region_base + partial_ft_row_offset(group, rows) + col;
    float value = __fadd_rn(weight[i], __fadd_rn(weight[global], weight[region]));
    if (qat == 3) {
        static_cast<signed char*>(comb)[i] = ft_i8_clamp(value);
        return;
    }
    if (qat) value = ft_qat_value(value, false, qat == 2);
    if (half) static_cast<__half*>(comb)[i] = __float2half_rn(value);
    else static_cast<float*>(comb)[i] = value;
}

__device__ __forceinline__ void ft_forward_accumulate8(const __half* source, float* sums) {
    const uint4 packed = *reinterpret_cast<const uint4*>(source);
    const unsigned int pairs[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
        sums[2 * j] += __half2float(__ushort_as_half(static_cast<unsigned short>(pairs[j])));
        sums[2 * j + 1] += __half2float(__ushort_as_half(static_cast<unsigned short>(pairs[j] >> 16)));
    }
}

__device__ __forceinline__ void ft_forward_store8(__half* destination, const float* sums) {
    unsigned int pairs[4];
#pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
        const unsigned int lo = __half_as_ushort(__float2half_rn(sums[2 * j]));
        const unsigned int hi = __half_as_ushort(__float2half_rn(sums[2 * j + 1]));
        pairs[j] = lo | (hi << 16);
    }
    *reinterpret_cast<uint4*>(destination) = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// Adds eight weight levels to four words of two 16-bit lanes, each level biased by 128. At most
// 257 terms fit without a carry between lanes.
__device__ __forceinline__ void ft_i8_accumulate8(const signed char* source, unsigned* packed) {
    const auto bytes = *reinterpret_cast<const uint2*>(source);
    const unsigned words[] = {bytes.x ^ 0x80808080U, bytes.y ^ 0x80808080U};
    #pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        packed[2*j] += words[j] & 0x00ff00ffU;
        // (words[j] >> 8) & 0x00ff00ff in one instruction.
        packed[2*j+1] += __byte_perm(words[j], 0U, 0x4341);
    }
}

// Column `j` of the sums above, where `bias` is 128 times the number of terms.
__device__ __forceinline__ int ft_i8_sum(const unsigned* packed, unsigned bias, unsigned j) {
    const unsigned pair = packed[(j / 4) * 2 + j % 2];
    return static_cast<int>((pair >> ((j & 2) * 8)) & 0xffffU) - static_cast<int>(bias);
}

// Stores eight activation levels, bias included.
__device__ __forceinline__ void ft_i8_store_levels8(
    unsigned char* destination, const unsigned* packed, unsigned bias, const float* ft_bias) {
    unsigned words[2] = {};
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        words[j / 4] |= ft_activation_level_qa255(ft_i8_sum(packed, bias, j), ft_bias[j]) << (8 * (j % 4));
    }
    *reinterpret_cast<uint2*>(destination) = make_uint2(words[0], words[1]);
}

// Byte outputs include `ft_bias` and are clamped; the other outputs leave both to the reader.
template <unsigned Lanes, bool ColumnTile = false, typename Weight, typename Output>
__device__ __forceinline__ void native_partial_ft_forward_columns(
    const Weight* weight, const int* indices, const int* nnz, bool has_piece_limits, Output* out,
    const unsigned* shape, unsigned batch, const int* order, unsigned order_base,
    const float* ft_bias = nullptr
) {
    const unsigned rows = shape[0], base = shape[1], threats = shape[2], width = shape[3];
    const unsigned stride = rows / Lanes;
    unsigned position, col;
    if constexpr (ColumnTile) {
        if (!ft_column_tile<Lanes>(batch, rows, position, col)) return;
    } else if (partial_ft_row_offset(gridDim.x, blockDim.x) > ~0U) {
        const auto index = partial_ft_row_offset(blockIdx.x, blockDim.x) + threadIdx.x;
        if (index >= partial_ft_row_offset(batch, stride)) return;
        position = index / stride;
        col = (index % stride) * Lanes;
    } else {
        const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
        position = index / stride;
        if (position >= batch) return;
        col = (index % stride) * Lanes;
    }
    const unsigned b = order_base == ~0U ? position
        : static_cast<unsigned>(order[static_cast<unsigned long long>(order_base) + position]) - order_base;
    const int* features = indices + partial_ft_row_offset(b, shape[4]);
    const bool second_half = col >= rows / 2;
    const unsigned half_col = second_half ? col - rows / 2 : col;
    const bool uses_threat = half_col < width / 2;
    // Compact uploads append the STM and NSTM limits after the shared count plane.
    const int count = !uses_threat && has_piece_limits
        ? nnz[static_cast<unsigned long long>(batch) + order_base + b] : nnz[b];
    const auto threat_start = partial_ft_row_offset(base, rows) + half_col
        + (second_half ? width / 2 : 0);
    float sums[Lanes] = {};
    unsigned packed[4] = {}, bias = 0;
    for (int n = 0; n < count; ++n) {
        const unsigned f = static_cast<unsigned>(features[n]);
        unsigned long long offset;
        if (f < base) {
            offset = partial_ft_row_offset(f, rows) + col;
        } else if (f < base + threats && uses_threat) {
            offset = threat_start + partial_ft_row_offset(f - base, width);
        } else {
            continue;
        }
        if constexpr (sizeof(Weight) == 1) {
            ft_i8_accumulate8(weight + offset, packed);
            bias += 128;
        } else if constexpr (Lanes == 8) {
            ft_forward_accumulate8(weight + offset, sums);
        } else if constexpr (Lanes == 4) {
            float values[4];
            ft_forward_load4(weight + offset, values);
            #pragma unroll
            for (unsigned lane = 0; lane < 4; ++lane) sums[lane] += values[lane];
        } else {
            float value;
            if constexpr (sizeof(Weight) == sizeof(__half)) value = __half2float(weight[offset]);
            else value = weight[offset];
            sums[0] += value;
        }
    }
    auto destination = out + partial_ft_row_offset(b, rows) + col;
    if constexpr (sizeof(Output) == 1) {
        ft_i8_store_levels8(destination, packed, bias, ft_bias + col);
    } else {
        if constexpr (sizeof(Weight) == 1) {
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                sums[j] = __fdiv_rn(static_cast<float>(ft_i8_sum(packed, bias, j)), 255.0F);
            }
        }
        if constexpr (Lanes == 8) {
            ft_forward_store8(destination, sums);
        } else {
            #pragma unroll
            for (unsigned lane = 0; lane < Lanes; ++lane) {
                ft_forward_store(destination + lane, sums[lane]);
            }
        }
    }
}

template <bool Wide = false, bool ColumnTile = false, typename Weight, typename Output>
__device__ __forceinline__ void native_partial_ft_forward(
    const Weight* weight, const int* indices, const int* nnz, Output* out,
    const unsigned* shape, unsigned long long batch_order, const int* order,
    const float* ft_bias = nullptr
) {
    constexpr unsigned piece_limits_bit = 1U << 31;
    const unsigned batch_flags = static_cast<unsigned>(batch_order);
    const unsigned batch = batch_flags & ~piece_limits_bit;
    const unsigned order_base = static_cast<unsigned>(batch_order >> 32);
    const bool has_piece_limits = (batch_flags & piece_limits_bit) != 0 && order_base != ~0U;
    if constexpr (Wide)
        native_partial_ft_forward_columns<8, ColumnTile>(weight, indices, nnz, has_piece_limits, out, shape, batch, order, order_base, ft_bias);
    else if (shape[0] % 8 == 0 && shape[3] % 8 == 0)
        native_partial_ft_forward_columns<4>(weight, indices, nnz, has_piece_limits, out, shape, batch, order, order_base);
    else
        native_partial_ft_forward_columns<1>(weight, indices, nnz, has_piece_limits, out, shape, batch, order, order_base);
}

extern "C" __global__ void partial_ft_forward(
    const float* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, float* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long) {
    native_partial_ft_forward(weight, indices, nnz, out, shape, batch_order, order);
}
extern "C" __global__ void partial_ft_forward_fp16_out(
    const float* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, __half* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long) {
    native_partial_ft_forward(weight, indices, nnz, out, shape, batch_order, order);
}
extern "C" __global__ void partial_ft_forward_fp16_weights(
    const __half* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, float* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long) {
    native_partial_ft_forward(weight, indices, nnz, out, shape, batch_order, order);
}
extern "C" __global__ void partial_ft_forward_fp16_weights_out(
    const __half* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, __half* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long) {
    native_partial_ft_forward(weight, indices, nnz, out, shape, batch_order, order);
}

// The host aligns both half-widths to eight columns so no uint4 crosses a split.
extern "C" __global__ void partial_ft_forward_fp16_weights_out_wide(
    const __half* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, __half* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long) {
    native_partial_ft_forward<true>(weight, indices, nnz, out, shape, batch_order, order);
}

extern "C" __global__ void partial_ft_forward_column_tile(
    const __half* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, __half* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long) {
    native_partial_ft_forward<true, true>(weight, indices, nnz, out, shape, batch_order, order);
}

extern "C" __global__ void partial_ft_forward_column_tile_i8(
    const signed char* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, __half* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long) {
    native_partial_ft_forward<true, true>(weight, indices, nnz, out, shape, batch_order, order);
}

// Stores the clamped activation, bias included, as bytes in units of 1/255.
extern "C" __global__ void partial_ft_forward_column_tile_i8_u8(
    const signed char* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, unsigned char* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long, const float* bias, unsigned long long) {
    native_partial_ft_forward<true, true>(weight, indices, nnz, out, shape, batch_order, order, bias);
}

// `partial_ft_forward_column_tile_i8` and the matching `ft_post_perspective_fwd_*_sorted` in one
// pass over a perspective, with the same bits in `out`, `levels` and `combined`. The post step
// multiplies columns `c` and `rows / 2 + c`, so each thread sums eight columns of both halves.
// FP16 outputs are rounded before the bias is added because the backward pass reads them back.
// Byte outputs hold the clamped levels, bias included.
template <typename Output>
__device__ __forceinline__ void native_partial_ft_forward_post(
    const signed char* weight, const int* indices, const int* nnz, Output* out,
    const unsigned* shape, unsigned long long batch_order, const int* order, const float* ft_bias,
    const int* inverse_permutation, float* combined, signed char* levels,
    unsigned combined_offset, unsigned write_combined) {
    constexpr unsigned piece_limits_bit = 1U << 31;
    const unsigned batch_flags = static_cast<unsigned>(batch_order);
    const unsigned batch = batch_flags & ~piece_limits_bit;
    const unsigned order_base = static_cast<unsigned>(batch_order >> 32);
    const unsigned rows = shape[0], base = shape[1], threats = shape[2], width = shape[3];
    const unsigned half = rows / 2;
    unsigned position, col;
    if (!ft_column_tile<8>(batch, half, position, col)) return;
    const unsigned b =
        static_cast<unsigned>(order[static_cast<unsigned long long>(order_base) + position]) - order_base;
    const int* features = indices + partial_ft_row_offset(b, shape[4]);
    const bool uses_threat = col < width / 2;
    // Compact uploads append the STM and NSTM limits after the shared count plane.
    const int count = !uses_threat && (batch_flags & piece_limits_bit) != 0
        ? nnz[static_cast<unsigned long long>(batch) + order_base + b] : nnz[b];
    const signed char* threat_weight = weight + partial_ft_row_offset(base, rows) + col;
    unsigned packed_a[4] = {}, packed_b[4] = {}, bias = 0;
    // Equal widths make the piece and Threat rows one matrix. Padding and virtual rows are
    // still skipped because each counted row adds 128 to the bias.
    if (width == rows) {
#pragma unroll 2
        for (int n = 0; n < count; ++n) {
            const unsigned f = static_cast<unsigned>(features[n]);
            if (f >= base + threats) continue;
            const auto* source = weight + partial_ft_row_offset(f, rows) + col;
            ft_i8_accumulate8(source, packed_a);
            ft_i8_accumulate8(source + half, packed_b);
            bias += 128;
        }
    } else {
        for (int n = 0; n < count; ++n) {
            const unsigned f = static_cast<unsigned>(features[n]);
            const signed char* source;
            unsigned distance;
            if (f < base) {
                source = weight + partial_ft_row_offset(f, rows) + col;
                distance = half;
            } else if (f < base + threats && uses_threat) {
                source = threat_weight + partial_ft_row_offset(f - base, width);
                distance = width / 2;
            } else {
                continue;
            }
            ft_i8_accumulate8(source, packed_a);
            ft_i8_accumulate8(source + distance, packed_b);
            bias += 128;
        }
    }
    unsigned level_words[2] = {};
    unsigned words_a[2] = {}, words_b[2] = {};
    float sums_a[8], sums_b[8], values[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const int sum_a = ft_i8_sum(packed_a, bias, j);
        const int sum_b = ft_i8_sum(packed_b, bias, j);
        unsigned level;
        if constexpr (sizeof(Output) == 1) {
            const unsigned a = ft_activation_level_qa255(sum_a, ft_bias[col + j]);
            const unsigned b = ft_activation_level_qa255(sum_b, ft_bias[half + col + j]);
            words_a[j / 4] |= a << (8 * (j % 4));
            words_b[j / 4] |= b << (8 * (j % 4));
            level = (a * b) >> 9;
        } else {
            sums_a[j] = __fdiv_rn(static_cast<float>(sum_a), 255.0F);
            sums_b[j] = __fdiv_rn(static_cast<float>(sum_b), 255.0F);
            level = static_cast<unsigned>(ft_pairwise_qa255_level(
                __half2float(__float2half_rn(sums_a[j])) + ft_bias[col + j],
                __half2float(__float2half_rn(sums_b[j])) + ft_bias[half + col + j]));
        }
        level_words[j / 4] |= level << (8 * (j % 4));
        values[j] = static_cast<float>(level) / 127.0F;
    }
    Output* destination = out + partial_ft_row_offset(b, rows) + col;
    if constexpr (sizeof(Output) == 1) {
        *reinterpret_cast<uint2*>(destination) = make_uint2(words_a[0], words_a[1]);
        *reinterpret_cast<uint2*>(destination + half) = make_uint2(words_b[0], words_b[1]);
    } else {
        ft_forward_store8(destination, sums_a);
        ft_forward_store8(destination + half, sums_b);
    }
    const auto sorted = partial_ft_row_offset(static_cast<unsigned>(inverse_permutation[b]), rows)
        + combined_offset + col;
    *reinterpret_cast<uint2*>(levels + sorted) = make_uint2(level_words[0], level_words[1]);
    if (write_combined) {
        auto* target = reinterpret_cast<float4*>(combined + sorted);
        target[0] = make_float4(values[0], values[1], values[2], values[3]);
        target[1] = make_float4(values[4], values[5], values[6], values[7]);
    }
}

extern "C" __global__ void partial_ft_forward_post_column_tile_i8(
    const signed char* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, __half* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long, const float* ft_bias, unsigned long long,
    const int* inverse_permutation, unsigned long long, float* combined, unsigned long long,
    signed char* levels, unsigned long long, unsigned combined_offset, unsigned write_combined) {
    native_partial_ft_forward_post(
        weight, indices, nnz, out, shape, batch_order, order, ft_bias, inverse_permutation,
        combined, levels, combined_offset, write_combined);
}

extern "C" __global__ void partial_ft_forward_post_column_tile_i8_u8(
    const signed char* weight, unsigned long long, const int* indices, unsigned long long,
    const int* nnz, unsigned long long, unsigned char* out, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned long long batch_order,
    const int* order, unsigned long long, const float* ft_bias, unsigned long long,
    const int* inverse_permutation, unsigned long long, float* combined, unsigned long long,
    signed char* levels, unsigned long long, unsigned combined_offset, unsigned write_combined) {
    native_partial_ft_forward_post(
        weight, indices, nnz, out, shape, batch_order, order, ft_bias, inverse_permutation,
        combined, levels, combined_offset, write_combined);
}

__device__ __forceinline__ void partial_ft_gather_impl(
    const float* gradient, const unsigned* positions, const unsigned* offsets,
    float* result, const unsigned* shape, unsigned add, float scale, const unsigned* active_rows) {
    unsigned rows = shape[0], base = shape[1], threats = shape[2], width = shape[3];
    unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long base_n = partial_ft_row_offset(base, rows);
    if (k >= base_n + partial_ft_row_offset(threats, width)) return;
    unsigned f, col;
    if (k < base_n) { f = k / rows; col = k % rows; } else {
        f = base + (k - base_n) / width;
        unsigned c = (k - base_n) % width;
        col = c < width / 2 ? c : rows / 2 + c - width / 2;
    }
    const unsigned begin = offsets[f], end = offsets[f + 1];
    if (active_rows && begin == end && (add || active_rows[f] == 0)) return;
    float sum = 0.0F;
    for (unsigned p = begin; p < end; ++p)
        sum += gradient[partial_ft_row_offset(positions[p], rows) + col] * scale;
    if (add) result[k] += sum; else result[k] = sum;
}

extern "C" __global__ void partial_ft_gather(
    const float* gradient, unsigned long long, const unsigned* positions, unsigned long long,
    const unsigned* offsets, unsigned long long, float* result, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned add, float scale) {
    partial_ft_gather_impl(gradient, positions, offsets, result, shape, add, scale, nullptr);
}

extern "C" __global__ void partial_ft_gather_active(
    const float* gradient, unsigned long long, const unsigned* positions, unsigned long long,
    const unsigned* offsets, unsigned long long, float* result, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned add, float scale,
    const unsigned* active_rows, unsigned long long) {
    partial_ft_gather_impl(gradient, positions, offsets, result, shape, add, scale, active_rows);
}
extern "C" __global__ void partial_ft_gather_fp16(
    const __half* gradient, unsigned long long, const unsigned* positions, unsigned long long,
    const unsigned* offsets, unsigned long long, float* result, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned add, float scale) {
    unsigned rows = shape[0], base = shape[1], threats = shape[2], width = shape[3];
    unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long base_n = partial_ft_row_offset(base, rows);
    if (k >= base_n + partial_ft_row_offset(threats, width)) return;
    unsigned f, col;
    if (k < base_n) { f = k / rows; col = k % rows; } else {
        f = base + (k - base_n) / width;
        unsigned c = (k - base_n) % width;
        col = c < width / 2 ? c : rows / 2 + c - width / 2;
    }
    float sum = 0.0F;
    for (unsigned p = offsets[f]; p < offsets[f + 1]; ++p)
        sum += __half2float(gradient[partial_ft_row_offset(positions[p], rows) + col]) * scale;
    if (add) result[k] += sum; else result[k] = sum;
}
__device__ __forceinline__ void partial_ft_accumulate_pair(float2& sum, unsigned packed, float scale) {
    sum.x = __fmaf_rn(__half2float(__ushort_as_half(static_cast<unsigned short>(packed))), scale, sum.x);
    sum.y = __fmaf_rn(__half2float(__ushort_as_half(static_cast<unsigned short>(packed >> 16))), scale, sum.y);
}

struct FtGradientPair {
    unsigned packed;
    float factor;
};

template <bool Sampled>
__device__ __forceinline__ FtGradientPair load_ft_pair(
    const __half* column, unsigned position, unsigned rows, const float* factors
) {
    const auto packed = *reinterpret_cast<const unsigned*>(column + partial_ft_row_offset(position, rows));
    return {packed, Sampled ? factors[position] : 1.f};
}

template <bool Prefetch, bool Sampled = false>
__device__ __forceinline__ float2 partial_ft_gather_fp16_pair_sum(
    const __half* column, const unsigned* positions, unsigned p, unsigned end,
    unsigned rows, float scale, float2 sum = {}, const float* factors = nullptr
) {
    auto load = [&](unsigned position) {
        return load_ft_pair<Sampled>(column, position, rows, factors);
    };
    auto accumulate = [&](unsigned, FtGradientPair value) {
        partial_ft_accumulate_pair(sum, value.packed, scale * value.factor);
    };
    if constexpr (Prefetch) {
#pragma unroll 1
        for (; end - p >= 12; p += 12) gather_fp16_group<12>(positions, p, load, accumulate);
#pragma unroll 1
        for (; end - p >= 4; p += 4) gather_fp16_group<4>(positions, p, load, accumulate);
    }
    for (; p < end; ++p) accumulate(0, load(positions[p]));
    return sum;
}

// Sum of both perspectives for one column pair. Overlaps their loads while preserving each
// perspective's FMA order, so the result equals adding two separate perspective sums.
template <bool Sampled, unsigned Depth = 12>
__device__ __forceinline__ float2 gather_ft_perspectives(
    const __half* stm, const unsigned* sp, unsigned i, unsigned end,
    const __half* nstm, const unsigned* np, unsigned j, unsigned ne,
    unsigned rows, float scale, const float* factors
) {
    float2 sum = {}, other = {};
    const bool has_nstm = j != ne;
#pragma unroll 1
    for (; end - i >= Depth && ne - j >= Depth; i += Depth, j += Depth) {
        FtGradientPair x[Depth], y[Depth];
#pragma unroll
        for (unsigned k = 0; k < Depth; ++k) {
            x[k] = load_ft_pair<Sampled>(stm, sp[i + k], rows, factors);
            y[k] = load_ft_pair<Sampled>(nstm, np[j + k], rows, factors);
        }
#pragma unroll
        for (unsigned k = 0; k < Depth; ++k) {
            partial_ft_accumulate_pair(sum, x[k].packed, scale * x[k].factor);
            partial_ft_accumulate_pair(other, y[k].packed, scale * y[k].factor);
        }
    }
    sum = partial_ft_gather_fp16_pair_sum<true, Sampled>(stm, sp, i, end, rows, scale, sum, factors);
    if (has_nstm) {
        other = partial_ft_gather_fp16_pair_sum<true, Sampled>(nstm, np, j, ne, rows, scale, other, factors);
        sum.x = __fadd_rn(sum.x, other.x);
        sum.y = __fadd_rn(sum.y, other.y);
    }
    return sum;
}

// Whether the gradient of row `f` already holds a sum of this window of accumulated steps. The
// gather overwrites the other rows, whose old values belong to an earlier window.
__device__ __forceinline__ bool ft_window_adds(const unsigned* window_rows, unsigned f) {
    return window_rows[f] != 0;
}

template <bool Active, bool Interleaved = false, bool Sampled = false>
__device__ __forceinline__ void partial_ft_gather_fp16_pairs_impl(
    const __half* gradient, const unsigned* positions, const unsigned* offsets,
    float* result, const unsigned* shape, unsigned add, float scale, const unsigned* active_rows,
    const __half* nstm = nullptr, const unsigned* np = nullptr, const unsigned* no = nullptr,
    const float* factors = nullptr, const unsigned* window_rows = nullptr) {
    const unsigned rows = shape[0], base = shape[1], width = shape[3];
    const unsigned tile_width = 2 * blockDim.x;
    const unsigned piece_tiles = (rows + tile_width - 1) / tile_width;
    const bool threat = blockIdx.x >= base * piece_tiles;
    const unsigned row_width = threat ? width : rows;
    const unsigned tiles = threat ? (width + tile_width - 1) / tile_width : piece_tiles;
    const unsigned block = threat ? blockIdx.x - base * piece_tiles : blockIdx.x;
    const unsigned f = (threat ? base : 0) + block / tiles;
    const unsigned begin = offsets[f], end = offsets[f + 1];
    // STM must zero NSTM-only rows before the add pass.
    if constexpr (Active && !Interleaved) {
        if (begin == end && (add || active_rows[f] == 0)) return;
    }
    const unsigned c = (block % tiles) * tile_width + 2 * threadIdx.x;
    if (c >= row_width) return;
    const unsigned col = threat && c >= width / 2 ? rows / 2 + c - width / 2 : c;
    const auto start = threat ? partial_ft_row_offset(base, rows) + partial_ft_row_offset(f - base, width)
                              : partial_ft_row_offset(f, rows);
    float* target = result + start + c;
    float2 sum = {};
    if constexpr (Interleaved) {
        const unsigned nb = no[f], ne = no[f + 1];
        if (window_rows) add = ft_window_adds(window_rows, f);
        if (begin == end && nb == ne && (add || !active_rows[f])) return;
        sum = gather_ft_perspectives<Sampled>(
            gradient + col, positions, begin, end, nstm + col, np, nb, ne, rows, scale, factors);
        if (add) {
            sum.x = __fadd_rn(target[0], sum.x);
            sum.y = __fadd_rn(target[1], sum.y);
        }
    } else {
        sum = partial_ft_gather_fp16_pair_sum<Active>(gradient + col, positions, begin, end, rows, scale);
        if (add) {
            sum.x = target[0] + sum.x;
            sum.y = target[1] + sum.y;
        }
    }
    *reinterpret_cast<float2*>(target) = sum;
}

extern "C" __global__ void partial_ft_gather_fp16_pairs_active_interleaved(
    const __half* stm, unsigned long long, const unsigned* sp, unsigned long long,
    const unsigned* so, unsigned long long, const __half* nstm, unsigned long long,
    const unsigned* np, unsigned long long, const unsigned* no, unsigned long long,
    float* result, unsigned long long, const unsigned* shape, unsigned long long,
    float scale, const unsigned* active_rows, unsigned long long) {
    partial_ft_gather_fp16_pairs_impl<true, true>(
        stm, sp, so, result, shape, 0, scale, active_rows, nstm, np, no);
}

extern "C" __global__ void ft_sampled_gather_interleaved(
    const __half* stm, unsigned long long, const unsigned* sp, unsigned long long,
    const unsigned* so, unsigned long long, const __half* nstm, unsigned long long,
    const unsigned* np, unsigned long long, const unsigned* no, unsigned long long,
    float* result, unsigned long long, const unsigned* shape, unsigned long long,
    float scale, const unsigned* active_rows, unsigned long long, const float* factors, unsigned long long) {
    partial_ft_gather_fp16_pairs_impl<true, true, true>(
        stm, sp, so, result, shape, 0, scale, active_rows, nstm, np, no, factors);
}

// Adds to the gradients of the rows marked in `window_rows` and replaces those of the others.
extern "C" __global__ void ft_sampled_gather_interleaved_window(
    const __half* stm, unsigned long long, const unsigned* sp, unsigned long long,
    const unsigned* so, unsigned long long, const __half* nstm, unsigned long long,
    const unsigned* np, unsigned long long, const unsigned* no, unsigned long long,
    float* result, unsigned long long, const unsigned* shape, unsigned long long,
    float scale, const unsigned* active_rows, unsigned long long, const float* factors, unsigned long long,
    const unsigned* window_rows, unsigned long long) {
    partial_ft_gather_fp16_pairs_impl<true, true, true>(
        stm, sp, so, result, shape, 0, scale, active_rows, nstm, np, no, factors, window_rows);
}

// Sum of one perspective for four adjacent columns, which share the position and factor
// lookups. Adds the positions in the order of `gather_ft_perspectives`, so the bits match.
__device__ __forceinline__ float4 ft_gather_four(
    const __half* input, const unsigned* positions, unsigned begin, unsigned end,
    unsigned rows, float scale, const float* factors) {
    float2 low = {}, high = {};
    auto load = [&](unsigned p) {
        return *reinterpret_cast<const uint2*>(input + partial_ft_row_offset(p, rows));
    };
    auto accumulate = [&](uint2 pair, float factor) {
        partial_ft_accumulate_pair(low, pair.x, scale * factor);
        partial_ft_accumulate_pair(high, pair.y, scale * factor);
    };
    constexpr unsigned kDepth = 8;
#pragma unroll 1
    for (; end - begin >= kDepth; begin += kDepth) {
        uint2 values[kDepth];
        float weights[kDepth];
#pragma unroll
        for (unsigned k = 0; k < kDepth; ++k) {
            const unsigned p = positions[begin + k];
            values[k] = load(p);
            weights[k] = factors[p];
        }
#pragma unroll
        for (unsigned k = 0; k < kDepth; ++k) accumulate(values[k], weights[k]);
    }
    for (; begin < end; ++begin) {
        const unsigned p = positions[begin];
        accumulate(load(p), factors[p]);
    }
    return make_float4(low.x, low.y, high.x, high.y);
}

// Both perspectives in one launch, sweeping every feature of a column slab before the next slab.
// The grid's y dimension walks the slabs and a block holds `blockDim.y` features. With `window` it
// adds to the rows marked in `window_rows`. `factors` is read only if `sampled`.
// Each result cell is read and written at most once per launch, so those accesses use the streaming
// cache hint.
extern "C" __global__ void ft_gather_interleaved_tile(
    const __half* stm, unsigned long long, const unsigned* sp, unsigned long long,
    const unsigned* so, unsigned long long, const __half* nstm, unsigned long long,
    const unsigned* np, unsigned long long, const unsigned* no, unsigned long long,
    float* result, unsigned long long, const unsigned* active, unsigned long long,
    const float* factors, unsigned long long, const unsigned* window_rows, unsigned long long,
    unsigned first, unsigned features, unsigned rows, unsigned width, float scale,
    unsigned sampled, unsigned window
) {
    const unsigned feature = blockIdx.x * blockDim.y + threadIdx.y;
    const unsigned c = 2 * (blockIdx.y * blockDim.x + threadIdx.x);
    if (feature >= features || c >= width) return;
    const unsigned f = first + feature;
    const unsigned i = so[f], end = so[f + 1], j = no[f], ne = no[f + 1];
    const bool add = window && ft_window_adds(window_rows, f);
    if (i == end && j == ne && (add || !active[f])) return;
    // Only the piece launch starts at row zero. Keep the guard for partial blocks
    // and callers that size the grid for column pairs.
    if (first == 0 && width == rows && rows % 4 == 0 && sampled) {
        if (c >= width / 2) return;
        const unsigned column = 2 * c;
        auto sum4 = ft_gather_four(stm + column, sp, i, end, rows, scale, factors);
        auto add4 = [](float4 a, float4 b) {
            return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                               __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        };
        if (j != ne) sum4 = add4(sum4, ft_gather_four(nstm + column, np, j, ne, rows, scale, factors));
        auto* dst = reinterpret_cast<float4*>(result + partial_ft_row_offset(f, rows) + column);
        if (add) sum4 = add4(__ldcs(dst), sum4);
        __stcs(dst, sum4);
        return;
    }
    auto* target = reinterpret_cast<float2*>(
        result + partial_ft_row_offset(first, rows) + partial_ft_row_offset(feature, width) + c);
    // The old sum is requested before the gradient loads.
    const float2 previous = add ? __ldcs(target) : float2{};
    const unsigned col = c >= width / 2 ? c + (rows - width) / 2 : c;
    float2 sum = sampled
        ? gather_ft_perspectives<true, 8>(stm + col, sp, i, end, nstm + col, np, j, ne, rows, scale, factors)
        : gather_ft_perspectives<false>(stm + col, sp, i, end, nstm + col, np, j, ne, rows, scale, nullptr);
    if (add) {
        sum.x = __fadd_rn(previous.x, sum.x);
        sum.y = __fadd_rn(previous.y, sum.y);
    }
    __stcs(target, sum);
}

// Marks in `target` every row marked in `source`.
extern "C" __global__ void ft_window_merge_rows(
    unsigned* target, unsigned long long, const unsigned* source, unsigned long long, unsigned rows
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows && source[i] != 0) target[i] = 1;
}

extern "C" __global__ void partial_ft_gather_fp16_pairs(
    const __half* gradient, unsigned long long, const unsigned* positions, unsigned long long,
    const unsigned* offsets, unsigned long long, float* result, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned add, float scale
) {
    partial_ft_gather_fp16_pairs_impl<false>(gradient, positions, offsets, result, shape, add, scale, nullptr);
}

extern "C" __global__ void partial_ft_gather_fp16_pairs_active_row(
    const __half* gradient, unsigned long long, const unsigned* positions, unsigned long long,
    const unsigned* offsets, unsigned long long, float* result, unsigned long long,
    const unsigned* shape, unsigned long long, unsigned add, float scale,
    const unsigned* active_rows, unsigned long long
) {
    partial_ft_gather_fp16_pairs_impl<true>(gradient, positions, offsets, result, shape, add, scale, active_rows);
}

extern "C" __global__ void partial_ft_gather_fp16_pairs_active_tile(
    const __half* gradient, unsigned long long, const unsigned* positions, unsigned long long,
    const unsigned* offsets, unsigned long long, float* result, unsigned long long,
    const unsigned* active_rows, unsigned long long, unsigned feature_base, unsigned features,
    unsigned rows, unsigned width, unsigned add, float scale
) {
    const unsigned feature = blockIdx.x * blockDim.y + threadIdx.y;
    const unsigned c = 2 * (blockIdx.y * blockDim.x + threadIdx.x);
    if (feature >= features || c >= width) return;
    const unsigned f = feature_base + feature;
    const unsigned begin = offsets[f], end = offsets[f + 1];
    // STM must zero NSTM-only rows before the add pass.
    if (begin == end && (add || active_rows[f] == 0)) return;

    const unsigned col = c >= width / 2 ? c + (rows - width) / 2 : c;
    float2 sum = partial_ft_gather_fp16_pair_sum<true>(gradient + col, positions, begin, end, rows, scale);
    float* target = result + partial_ft_row_offset(feature_base, rows)
                           + partial_ft_row_offset(feature, width) + c;
    if (add) {
        const float2 stm = *reinterpret_cast<const float2*>(target);
        sum.x = stm.x + sum.x;
        sum.y = stm.y + sum.y;
    }
    *reinterpret_cast<float2*>(target) = sum;
}
extern "C" __global__ void ft_expand_indices(
    const int* packed_stm, unsigned long long, const int* packed_nstm, unsigned long long,
    int* nnz, unsigned long long, int* stm, unsigned long long, int* nstm, unsigned long long,
    unsigned batch, unsigned stride, unsigned piece_limit_base
) {
    const unsigned row = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
    if (row >= batch) return;
    const unsigned stm_offset = packed_stm[row], nstm_offset = packed_nstm[row];
    const unsigned count = nnz[row];
    const unsigned lane = threadIdx.x % warpSize;
    unsigned stm_limit = 0, nstm_limit = 0;
    for (unsigned col = lane; col < count; col += warpSize) {
        const auto target = partial_ft_row_offset(row, stride) + col;
        const int s = packed_stm[static_cast<unsigned long long>(batch) + stm_offset + col];
        const int n = packed_nstm[static_cast<unsigned long long>(batch) + nstm_offset + col];
        stm[target] = s;
        nstm[target] = n;
        if (static_cast<unsigned>(s) < piece_limit_base) stm_limit = col + 1;
        if (static_cast<unsigned>(n) < piece_limit_base) nstm_limit = col + 1;
    }
    if (piece_limit_base == 0) return;
#if __CUDA_ARCH__ >= 800
    stm_limit = __reduce_max_sync(0xffffffffU, stm_limit);
    nstm_limit = __reduce_max_sync(0xffffffffU, nstm_limit);
#else
    for (int distance = 16; distance > 0; distance /= 2) {
        stm_limit = max(stm_limit, __shfl_down_sync(0xffffffffU, stm_limit, distance));
        nstm_limit = max(nstm_limit, __shfl_down_sync(0xffffffffU, nstm_limit, distance));
    }
#endif
    if (lane == 0) {
        nnz[batch + row] = stm_limit;
        nnz[2ULL * batch + row] = nstm_limit;
    }
}

__device__ __forceinline__ void partial_ft_reduce_impl(
    float* grad, const unsigned* pairs, unsigned long long pair_len,
    const unsigned* shape, const unsigned* active_rows) {
    unsigned rows = shape[0], base = shape[1], threats = shape[2], width = shape[3], piece = shape[5];
    unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long base_n = partial_ft_row_offset(base, rows);
    unsigned long long piece_n = partial_ft_row_offset(piece, rows);
    if (k >= piece_n + (pair_len - 1) * width) return;
    const float* real_grad = grad;
    float* virtual_grad = grad + base_n + partial_ft_row_offset(threats, width);
    float sum = 0.0F;
    if (k < piece_n) {
        unsigned p = k / rows, c = k % rows;
        for (unsigned f = p; f < base; f += piece) {
            if (!active_rows || active_rows[f]) sum += real_grad[partial_ft_row_offset(f, rows) + c];
        }
    } else {
        unsigned pair = (k - piece_n) / width, c = (k - piece_n) % width;
        for (unsigned f = pairs[pair]; f < pairs[pair + 1]; ++f) {
            if (!active_rows || active_rows[base + f]) {
                sum += real_grad[base_n + partial_ft_row_offset(f, width) + c];
            }
        }
    }
    virtual_grad[k] = sum;
}

extern "C" __global__ void partial_ft_reduce(
    float* grad, unsigned long long, const unsigned* pairs, unsigned long long pair_len,
    const unsigned* shape, unsigned long long) {
    partial_ft_reduce_impl(grad, pairs, pair_len, shape, nullptr);
}

extern "C" __global__ void partial_ft_reduce_active(
    float* grad, unsigned long long, const unsigned* pairs, unsigned long long pair_len,
    const unsigned* shape, unsigned long long,
    const unsigned* active_rows, unsigned long long) {
    partial_ft_reduce_impl(grad, pairs, pair_len, shape, active_rows);
}

// Gradient of each Threat square factor row: the sum over its member Threat rows
// (`members[offsets[g]..offsets[g + 1]]`, ascending) of the real-row gradient.
__device__ __forceinline__ void partial_ft_reduce_squares_impl(
    float* grad, const unsigned* shape, const unsigned* offsets, const unsigned* members,
    unsigned long long square_base, unsigned long long n, const unsigned* active_rows) {
    const unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const unsigned rows = shape[0], base = shape[1], width = shape[3];
    const unsigned long long base_n = partial_ft_row_offset(base, rows);
    const unsigned group = static_cast<unsigned>(k / width), column = static_cast<unsigned>(k % width);
    float sum = 0.0F;
    for (unsigned i = offsets[group]; i < offsets[group + 1]; ++i) {
        const unsigned f = members[i];
        if (!active_rows || active_rows[base + f]) {
            sum = __fadd_rn(sum, grad[base_n + partial_ft_row_offset(f, width) + column]);
        }
    }
    grad[square_base + k] = sum;
}

extern "C" __global__ void partial_ft_reduce_squares(
    float* grad, unsigned long long, const unsigned* shape, unsigned long long,
    const unsigned* offsets, unsigned long long, const unsigned* members, unsigned long long,
    unsigned long long square_base, unsigned long long n) {
    partial_ft_reduce_squares_impl(grad, shape, offsets, members, square_base, n, nullptr);
}

extern "C" __global__ void partial_ft_reduce_squares_active(
    float* grad, unsigned long long, const unsigned* shape, unsigned long long,
    const unsigned* offsets, unsigned long long, const unsigned* members, unsigned long long,
    unsigned long long square_base, unsigned long long n,
    const unsigned* active_rows, unsigned long long) {
    partial_ft_reduce_squares_impl(grad, shape, offsets, members, square_base, n, active_rows);
}

// partial_ft_reduce_squares_active with four adjacent columns per thread and the groups in the
// order of `square_reduction_tasks`. Requires row widths that are multiples of four. The members
// are added in the same order as the scalar path, so the bits match.
extern "C" __global__ void partial_ft_reduce_squares_scheduled(
    float* grad, unsigned long long, const unsigned* shape, unsigned long long,
    const unsigned* tasks, unsigned long long, const unsigned* members, unsigned long long,
    unsigned long long square_base, unsigned long long n,
    const unsigned* active_rows, unsigned long long) {
    const auto k = (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (k >= n) return;
    const unsigned width = shape[3];
    const unsigned* task = tasks + 3 * (k / width);
    const unsigned group = task[0], begin = task[1], end = task[2];
    const unsigned column = k % width;
    const auto start = partial_ft_row_offset(shape[1], shape[0]) + column;
    float4 sum = {};
    for (unsigned i = begin; i < end; ++i) {
        const unsigned f = members[i];
        if (!active_rows[shape[1] + f]) continue;
        const auto v = *reinterpret_cast<const float4*>(grad + start + partial_ft_row_offset(f, width));
        sum.x = __fadd_rn(sum.x, v.x);
        sum.y = __fadd_rn(sum.y, v.y);
        sum.z = __fadd_rn(sum.z, v.z);
        sum.w = __fadd_rn(sum.w, v.w);
    }
    const auto dst = square_base + partial_ft_row_offset(group, width) + column;
    *reinterpret_cast<float4*>(grad + dst) = sum;
}

extern "C" __global__ void partial_ft_reduce_king_regions(
    float* grad, unsigned long long,
    const unsigned* offsets, unsigned long long, const unsigned* members, unsigned long long,
    unsigned long long region_base, unsigned long long n, unsigned width,
    const unsigned* active_rows, unsigned long long, unsigned active_only
) {
    const auto k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const unsigned group = k / width, col = k % width;
    float sum = 0.0F;
    for (unsigned i = offsets[group]; i < offsets[group + 1]; ++i) {
        const unsigned f = members[i];
        if (!active_only || active_rows[f]) sum = __fadd_rn(sum, grad[partial_ft_row_offset(f, width) + col]);
    }
    grad[region_base + k] = sum;
}

extern "C" __global__ void partial_ft_norm(
    const float* weight, unsigned long long n, const unsigned* shape, unsigned long long shape_len,
    double* sums, unsigned long long) {
    unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned rows = shape[0];
    if (k >= partial_ft_row_offset(rows, 256)) return;
    unsigned col = k % rows, partition = k / rows;
    unsigned base = shape[1], threats = shape[2], width = shape[3];
    unsigned piece = shape[6] ? shape[5] : 0;
    unsigned long long base_n = partial_ft_row_offset(base, rows);
    unsigned long long real_n = base_n + partial_ft_row_offset(threats, width);
    unsigned long long virtual_threat_start = real_n + partial_ft_row_offset(piece, rows);
    const unsigned region_rows = shape_len > 9 ? shape[9] : 0;
    const auto region_start = n - partial_ft_row_offset(region_rows, rows);
    const auto virtual_threat_rows = (region_start - virtual_threat_start) / width;
    const auto threat_end = base + piece + threats + virtual_threat_rows;
    unsigned c = col % (rows / 2), pc = c + (col >= rows / 2 ? width / 2 : 0);
    double sum = 0.0;
    for (unsigned row = partition; row < threat_end + region_rows; row += 256) {
        unsigned long long offset;
        if (row < base) offset = partial_ft_row_offset(row, rows) + col;
        else if (row < base + piece) offset = real_n + partial_ft_row_offset(row - base, rows) + col;
        else if (row >= threat_end) offset = region_start + partial_ft_row_offset(row - threat_end, rows) + col;
        else if (c < width / 2) {
            if (row < base + piece + threats) offset = base_n + partial_ft_row_offset(row - base - piece, width) + pc;
            else offset = virtual_threat_start +
                partial_ft_row_offset(row - base - piece - threats, width) + pc;
        } else continue;
        double v = weight[offset];
        sum += v * v;
    }
    sums[k] = sum;
}
extern "C" __global__ void partial_ft_norm_finalize(
    const double* sums, unsigned long long, float* norms, unsigned long long, unsigned rows) {
    unsigned long long col = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= rows) return;
    double sum = 0.0;
    for (unsigned partition = 0; partition < 256; ++partition) sum += sums[partial_ft_row_offset(partition, rows) + col];
    norms[col] = static_cast<float>(sqrt(sum));
}
extern "C" __global__ void partial_ft_norm_apply(
    float* weight, unsigned long long n, const unsigned* shape, unsigned long long shape_len,
    const float* norms, unsigned long long, float factor, float lr) {
    unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    unsigned rows = shape[0], width = shape[3];
    unsigned long long base_n = partial_ft_row_offset(shape[1], rows);
    unsigned long long real_n = base_n + partial_ft_row_offset(shape[2], width);
    unsigned long long virtual_threat_start = real_n + partial_ft_row_offset(shape[5], rows);
    const auto region_start = n - partial_ft_row_offset(shape_len > 9 ? shape[9] : 0, rows);
    unsigned col;
    if (k < base_n) col = k % rows;
    else if (k < real_n) { unsigned c = (k - base_n) % width; col = c < width / 2 ? c : rows / 2 + c - width / 2; }
    else if (k < virtual_threat_start) col = (k - real_n) % rows;
    else if (k >= region_start) col = (k - region_start) % rows;
    else { unsigned c = (k - virtual_threat_start) % width; col = c < width / 2 ? c : rows / 2 + c - width / 2; }
    float correction = 2.0F * factor * (1.0F - 1.0F / (norms[col] + 1.0e-8F));
    weight[k] *= 1.0F - lr * correction;
}

__device__ __forceinline__ float dense_concat_clip(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

extern "C" __global__ void dense_concat_activations(
    const float* l1, size_t, const float* l2, size_t, float* output, size_t,
    unsigned batch, unsigned l1_out, unsigned l2_out, float scale
) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t width = 2 * (l1_out + l2_out);
    if (tid >= batch * width) return;
    const size_t row = tid / width;
    const size_t col = tid % width;
    const size_t offset = col < 2 * l1_out ? col : col - 2 * l1_out;
    const bool first = col < 2 * l1_out;
    const float x = first ? l1[row * l1_out + offset % l1_out]
                          : l2[row * l2_out + offset % l2_out];
    const bool square = offset < (first ? l1_out : l2_out);
    output[tid] = dense_concat_clip(square ? x * x * scale : x);
}

__device__ __forceinline__ float dense_concat_pair_grad(
    float x, float dsquare, float dclip, float scale
) {
    const float square = x * x * scale;
    const float square_grad = square > 0.0f && square < 1.0f
        ? dsquare * (2.0f * scale * x) : 0.0f;
    const float clip_grad = x > 0.0f && x < 1.0f ? dclip : 0.0f;
    return square_grad + clip_grad;
}

extern "C" __global__ void dense_concat_l2_grad(
    const float* l2, size_t, const float* dy, size_t, float* dx, size_t,
    unsigned batch, unsigned l1_out, unsigned l2_out, float scale
) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= size_t(batch) * l2_out) return;
    const size_t row = tid / l2_out;
    const size_t col = tid % l2_out;
    const size_t base = row * (2 * l1_out + 2 * l2_out) + 2 * l1_out + col;
    dx[tid] = dense_concat_pair_grad(l2[tid], dy[base], dy[base + l2_out], scale);
}

extern "C" __global__ void dense_concat_l1_grad(
    const float* l1, size_t, const float* from_l2, size_t, const float* from_l3, size_t,
    const float* dskip, size_t, float* dx, size_t,
    unsigned batch, unsigned l1_out, unsigned l3_in, float scale
) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= size_t(batch) * l1_out) return;
    const size_t row = tid / l1_out;
    const size_t col = tid % l1_out;
    const size_t a = row * 2 * l1_out + col;
    const size_t b = row * l3_in + col;
    const float skip = col == l1_out - 2 ? dskip[row]
                       : col == l1_out - 1 ? -dskip[row] : 0.0f;
    dx[tid] = dense_concat_pair_grad(
        l1[tid], from_l2[a] + from_l3[b],
        from_l2[a + l1_out] + from_l3[b + l1_out], scale
    ) + skip;
}

extern "C" __global__ void dense_concat_output(
    const float* l1, size_t, const float* l3, size_t, float* output, size_t,
    unsigned batch, unsigned l1_out
) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= batch) return;
    const size_t end = (row + 1) * l1_out;
    output[row] = l3[row] + (l1[end - 2] - l1[end - 1]);
}

// Integer activations of a raw affine output, on the [0, 127] lattice.
__device__ __forceinline__ int dense_concat_square_level(int x) {
    const long long value = (static_cast<long long>(x) * x) >> 19;
    return static_cast<int>(value > 127 ? 127 : value);
}

__device__ __forceinline__ int dense_concat_clip_level(int x) {
    const int value = x >> 6;
    return value < 0 ? 0 : (value > 127 ? 127 : value);
}

extern "C" __global__ void dense_concat_qat_activations(
    const int* l1, size_t, const int* l2, size_t, float* output, size_t,
    unsigned batch, unsigned l1_out, unsigned l2_out
) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t width = 2 * (l1_out + l2_out);
    if (tid >= batch * width) return;
    const size_t row = tid / width;
    const size_t col = tid % width;
    const size_t offset = col < 2 * l1_out ? col : col - 2 * l1_out;
    const bool first = col < 2 * l1_out;
    const int x = first ? l1[row * l1_out + offset % l1_out]
                            : l2[row * l2_out + offset % l2_out];
    const bool square = offset < (first ? l1_out : l2_out);
    output[tid] = float(square ? dense_concat_square_level(x) : dense_concat_clip_level(x)) / 127.0f;
}

extern "C" __global__ void dense_concat_qat_output(
    const int* l1, size_t, const int* l3, size_t, float* output, size_t,
    unsigned batch, unsigned l1_out
) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= batch) return;
    const size_t end = (row + 1) * l1_out;
    // overflow 検査を外した推論側の i32 演算 (2 の補数の折り返し) と同じ値にするため、
    // 符号付きの overflow (C++ では未定義) を避けて u32 で加減算する。
    const unsigned skip = unsigned(l1[end - 2]) - unsigned(l1[end - 1]);
    const int raw = int(unsigned(l3[row]) + skip);
    output[row] = qat_affine_value(raw);
}

// L2 width reserved in the shared arrays of the fused layer stack tail.
constexpr unsigned FUSED_TAIL_MAX_L2 = 64;

// Column of the L3 input held at byte `slot` of a row in the fused layer stack tail, which always
// reserves `FUSED_TAIL_MAX_L2` L2 outputs, or -1 for a slot past the actual L2 width.
template <unsigned L1_OUT>
__device__ __forceinline__ int fused_tail_l3_column(unsigned slot, unsigned l2_out) {
    constexpr unsigned L2_IN = 2 * L1_OUT;
    if (slot < L2_IN) return static_cast<int>(slot);
    const unsigned output = (slot - L2_IN) % FUSED_TAIL_MAX_L2;
    if (output >= l2_out) return -1;
    return static_cast<int>(
        slot < L2_IN + FUSED_TAIL_MAX_L2 ? L2_IN + output : L2_IN + l2_out + output);
}

__device__ __forceinline__ int packed_signed_byte(int word, unsigned byte) {
    return static_cast<signed char>(static_cast<unsigned>(word) >> (8 * byte));
}

struct WrmLossExtension {
    float pow_exp;
    float qp_asymmetry;
    float weight_boost_w1;
    float weight_boost_w2;
    const double* weight_sum;
    unsigned batch;
};

// Everything between the raw L1 output and its gradient for the dense concatenation head under
// dense QAT: both activations, L2, L3, the skip term, the loss and the way back. A block owns up
// to `1 << ROW_SHIFT` rows of one bucket, and four threads share a row. Rows are taken in bucket
// order, but every per-row buffer, including the targets, is indexed by the original row.
// `output_scale` is the sigmoid scale, or the score scale of the win-rate model, which
// `EXTENDED_LOSS` implies.
template <unsigned L1_OUT, unsigned ROW_SHIFT, bool EXTENDED_LOSS>
static __device__ __forceinline__ void layerstack_fused_tail(
    const int* l1_raw,
    const signed char* l2_weights,
    const float* l2_bias,
    const float* l3_weights,
    const float* l3_bias,
    const int* permutation,
    const unsigned* bucket_offsets,
    const unsigned* bucket_counts,
    const float* score,
    const float* wdl,
    float* net_output,
    float* output_gradient,
    double* loss_accumulator,
    float* l1_gradient,
    float* l2_weight_gradient,
    float* l2_bias_gradient,
    float* l3_weight_gradient,
    float* l3_bias_gradient,
    unsigned l2_out, unsigned num_buckets, float square_scale,
    float per_pos_norm, double lambda, float sample_std, unsigned long long sample_key,
    unsigned clamp_lambda, unsigned ignore_draws,
    unsigned win_rate_model, float output_scale, float input_scaling, float input_offset,
    float target_offset, float target_scaling,
    const WrmLossExtension& extension
) {
    constexpr unsigned ROWS = 1U << ROW_SHIFT;
    constexpr unsigned L2_IN = 2 * L1_OUT;
    constexpr unsigned L2_WORDS = L2_IN / 4;
    constexpr unsigned MAX_L2 = FUSED_TAIL_MAX_L2;
    constexpr unsigned L3_WORDS = (L2_IN + 2 * MAX_L2) / 4;
    // Each of the four threads of a row owns this many L1 outputs, packed four to a word.
    constexpr unsigned PART_L1 = L1_OUT / 4;
    constexpr unsigned PART_WORDS = PART_L1 / 4;
    static_assert(L1_OUT % 16 == 0);
    // Threads from 0 add the L3 weight gradient, threads from `L2_BIAS_TID` the L2 bias gradient,
    // and the thread `ROW_SUM_TID` the L3 bias gradient and the loss.
    constexpr unsigned L2_BIAS_TID = L3_WORDS > 64 ? L3_WORDS : 64;
    constexpr unsigned ROW_SUM_TID = L2_BIAS_TID + MAX_L2;
    static_assert(ROW_SUM_TID < 4 * ROWS);
    __shared__ int l2_tile[MAX_L2][L2_WORDS];
    __shared__ int l2_bias_level[MAX_L2];
    __shared__ int l3_tile[L3_WORDS];
    __shared__ int levels[ROWS][L3_WORDS];
    __shared__ float l2_gradient[ROWS][MAX_L2];
    __shared__ float row_gradient[ROWS];
    __shared__ double row_loss[ROWS];
    static_assert(
        sizeof(l2_tile) + sizeof(l2_bias_level) + sizeof(l3_tile) + sizeof(levels)
            + sizeof(l2_gradient) + sizeof(row_gradient) + sizeof(row_loss) <= 48 * 1024);

    const auto chunk =
        bucket_gradient_chunk(bucket_offsets, bucket_counts, blockIdx.x, ROW_SHIFT, num_buckets);
    if (chunk.first >= chunk.end) return;
    const unsigned rows = chunk.end - chunk.first;
    const unsigned tid = threadIdx.x;
    const unsigned local = tid / 4;
    const unsigned part = tid % 4;
    const bool active = local < rows;
    const unsigned row = active ? static_cast<unsigned>(permutation[chunk.first + local]) : 0;
    const unsigned l2_base = chunk.bucket * l2_out;
    const size_t l3_base = size_t(chunk.bucket) * (L2_IN + 2 * l2_out);

    for (unsigned i = tid; i < MAX_L2 * L2_WORDS; i += blockDim.x) {
        const unsigned output = i / L2_WORDS;
        const unsigned column = i % L2_WORDS * 4;
        l2_tile[output][i % L2_WORDS] = output < l2_out
            ? load_qat_bytes(l2_weights + size_t(l2_base + output) * L2_IN + column, L2_IN, L2_IN - column)
            : 0;
    }
    if (tid < MAX_L2) {
        l2_bias_level[tid] = tid < l2_out ? static_cast<int>(qat_bias_level(l2_bias[l2_base + tid])) : 0;
    }
    if (tid < L3_WORDS) {
        unsigned packed = 0;
#pragma unroll
        for (unsigned byte = 0; byte < 4; ++byte) {
            const int column = fused_tail_l3_column<L1_OUT>(4 * tid + byte, l2_out);
            if (column >= 0) {
                const int level = __float2int_rn(l3_weights[l3_base + column] * 64.0F);
                packed |= static_cast<unsigned>(level & 0xff) << (8 * byte);
            }
        }
        l3_tile[tid] = static_cast<int>(packed);
    }
    int raw1[PART_L1] = {};
    if (active) {
#pragma unroll
        for (unsigned word = 0; word < PART_WORDS; ++word) {
            unsigned square = 0;
            unsigned clip = 0;
#pragma unroll
            for (unsigned byte = 0; byte < 4; ++byte) {
                const unsigned i = 4 * word + byte;
                raw1[i] = l1_raw[size_t(row) * L1_OUT + PART_L1 * part + i];
                square |= static_cast<unsigned>(dense_concat_square_level(raw1[i])) << (8 * byte);
                clip |= static_cast<unsigned>(dense_concat_clip_level(raw1[i])) << (8 * byte);
            }
            const unsigned slot = PART_WORDS * part + word;
            levels[local][slot] = static_cast<int>(square);
            levels[local][L1_OUT / 4 + slot] = static_cast<int>(clip);
        }
    }
    __syncthreads();

    int raw2[16] = {};
    unsigned partial = 0;
    if (active) {
        int input[L2_WORDS];
#pragma unroll
        for (unsigned k = 0; k < L2_WORDS; ++k) input[k] = levels[local][k];
        int sum = 0;
#pragma unroll
        for (unsigned word = 0; word < PART_WORDS; ++word) {
            const unsigned slot = PART_WORDS * part + word;
            sum = dot_signed_bytes(input[slot], l3_tile[slot], sum);
            sum = dot_signed_bytes(input[L1_OUT / 4 + slot], l3_tile[L1_OUT / 4 + slot], sum);
        }
#pragma unroll
        for (unsigned word = 0; word < 4; ++word) {
            unsigned square = 0;
            unsigned clip = 0;
#pragma unroll
            for (unsigned byte = 0; byte < 4; ++byte) {
                const unsigned i = 4 * word + byte;
                const unsigned output = 16 * part + i;
                int value = l2_bias_level[output];
#pragma unroll
                for (unsigned k = 0; k < L2_WORDS; ++k)
                    value = dot_signed_bytes(input[k], l2_tile[output][k], value);
                raw2[i] = value;
                square |= static_cast<unsigned>(dense_concat_square_level(value)) << (8 * byte);
                clip |= static_cast<unsigned>(dense_concat_clip_level(value)) << (8 * byte);
            }
            const unsigned slot = L2_WORDS + 4 * part + word;
            levels[local][slot] = static_cast<int>(square);
            levels[local][slot + MAX_L2 / 4] = static_cast<int>(clip);
            sum = dot_signed_bytes(static_cast<int>(square), l3_tile[slot], sum);
            sum = dot_signed_bytes(static_cast<int>(clip), l3_tile[slot + MAX_L2 / 4], sum);
        }
        partial = static_cast<unsigned>(sum);
        // Unsigned arithmetic wraps like the integer inference instead of overflowing.
        if (part == 0) partial += static_cast<unsigned>(qat_bias_level(l3_bias[chunk.bucket]));
        if (part == 3) {
            partial += static_cast<unsigned>(raw1[PART_L1 - 2]) - static_cast<unsigned>(raw1[PART_L1 - 1]);
        }
    }
    partial += __shfl_xor_sync(0xffffffff, partial, 1);
    partial += __shfl_xor_sync(0xffffffff, partial, 2);

    float dy = 0.0F;
    if (active) {
        const float output = qat_affine_value(static_cast<int>(partial));
        float error;
        double extended_contribution = 0.0;
        if (EXTENDED_LOSS || win_rate_model != 0) {
            const auto loss = wrm_loss_row(
                output, score[row], wdl[row], lambda, sample_std, sample_key, clamp_lambda,
                output_scale, input_scaling, input_offset, target_offset, target_scaling,
                ignore_draws, row);
            if constexpr (EXTENDED_LOSS) {
                extended_contribution = wrm_extended_loss(
                    loss, output_scale, input_scaling, extension.pow_exp, extension.qp_asymmetry,
                    extension.weight_boost_w1, extension.weight_boost_w2, extension.weight_sum,
                    extension.batch, &dy);
            } else {
                dy = wrm_squared_error_gradient(loss, output_scale, input_scaling, per_pos_norm);
            }
            error = loss.error;
        } else {
            const auto loss = wdl_loss_row(
                output, score[row], wdl[row], per_pos_norm, lambda, sample_std, sample_key,
                clamp_lambda, output_scale, ignore_draws, row);
            dy = loss.gradient;
            error = loss.error;
        }
        if (part == 0) {
            net_output[row] = output;
            output_gradient[row] = dy;
            row_gradient[local] = dy;
            row_loss[local] = EXTENDED_LOSS
                ? extended_contribution : static_cast<double>(error) * static_cast<double>(error);
        }
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned output_index = 16 * part + i;
            const unsigned slot = L2_WORDS + output_index / 4;
            const float square = dy * (packed_signed_byte(l3_tile[slot], i % 4) / 64.0F);
            const float clip = dy * (packed_signed_byte(l3_tile[slot + MAX_L2 / 4], i % 4) / 64.0F);
            l2_gradient[local][output_index] =
                dense_concat_pair_grad(qat_affine_value(raw2[i]), square, clip, square_scale);
        }
    }
    __syncthreads();

    if (active) {
        float square[PART_L1] = {};
        float clip[PART_L1] = {};
        for (unsigned output = 0; output < l2_out; ++output) {
            const float gradient = l2_gradient[local][output];
#pragma unroll
            for (unsigned word = 0; word < PART_WORDS; ++word) {
                const unsigned slot = PART_WORDS * part + word;
                const int square_weights = l2_tile[output][slot];
                const int clip_weights = l2_tile[output][L1_OUT / 4 + slot];
#pragma unroll
                for (unsigned byte = 0; byte < 4; ++byte) {
                    const unsigned i = 4 * word + byte;
                    square[i] = fmaf(gradient, packed_signed_byte(square_weights, byte), square[i]);
                    clip[i] = fmaf(gradient, packed_signed_byte(clip_weights, byte), clip[i]);
                }
            }
        }
#pragma unroll
        for (unsigned i = 0; i < PART_L1; ++i) {
            const unsigned slot = PART_WORDS * part + i / 4;
            // Scaling the sum by a power of two gives the same float as scaling every weight.
            // `__fmul_rn` keeps these products out of a fused multiply-add with that sum.
            const float from_l3_square =
                __fmul_rn(dy, packed_signed_byte(l3_tile[slot], i % 4) / 64.0F);
            const float from_l3_clip =
                __fmul_rn(dy, packed_signed_byte(l3_tile[L1_OUT / 4 + slot], i % 4) / 64.0F);
            const float skip = part == 3 && i == PART_L1 - 2 ? dy
                : (part == 3 && i == PART_L1 - 1 ? -dy : 0.0F);
            l1_gradient[size_t(row) * L1_OUT + PART_L1 * part + i] = dense_concat_pair_grad(
                qat_affine_value(raw1[i]), square[i] / 64.0F + from_l3_square,
                clip[i] / 64.0F + from_l3_clip, square_scale) + skip;
        }
    }

    // Levels stay integers until the row sum is complete, which costs one division per cell.
    for (unsigned i = tid; i < l2_out * L2_WORDS; i += blockDim.x) {
        const unsigned output = i / L2_WORDS;
        const unsigned word = i % L2_WORDS;
        float sums[4] = {};
        for (unsigned r = 0; r < rows; ++r) {
            const float gradient = l2_gradient[r][output];
            const int packed = levels[r][word];
#pragma unroll
            for (unsigned byte = 0; byte < 4; ++byte)
                sums[byte] = fmaf(packed_signed_byte(packed, byte), gradient, sums[byte]);
        }
        float* cells = l2_weight_gradient + size_t(l2_base + output) * L2_IN + 4 * word;
#pragma unroll
        for (unsigned byte = 0; byte < 4; ++byte) atomicAdd(cells + byte, sums[byte] / 127.0F);
    }
    if (tid < L3_WORDS) {
        float sums[4] = {};
        for (unsigned r = 0; r < rows; ++r) {
            const int packed = levels[r][tid];
#pragma unroll
            for (unsigned byte = 0; byte < 4; ++byte)
                sums[byte] = fmaf(packed_signed_byte(packed, byte), row_gradient[r], sums[byte]);
        }
#pragma unroll
        for (unsigned byte = 0; byte < 4; ++byte) {
            const int column = fused_tail_l3_column<L1_OUT>(4 * tid + byte, l2_out);
            if (column >= 0) atomicAdd(l3_weight_gradient + l3_base + column, sums[byte] / 127.0F);
        }
    } else if (tid >= L2_BIAS_TID && tid < L2_BIAS_TID + l2_out) {
        float sum = 0.0F;
        for (unsigned r = 0; r < rows; ++r) sum += l2_gradient[r][tid - L2_BIAS_TID];
        atomicAdd(l2_bias_gradient + l2_base + tid - L2_BIAS_TID, sum);
    } else if (tid == ROW_SUM_TID) {
        float sum = 0.0F;
        double loss = 0.0;
        for (unsigned r = 0; r < rows; ++r) {
            sum += row_gradient[r];
            loss += row_loss[r];
        }
        atomicAdd(l3_bias_gradient + chunk.bucket, sum);
        atomicAdd(loss_accumulator, loss);
    }
}

// Kernel parameters of every fused tail, and the same values without the buffer lengths.
#define FUSED_TAIL_PARAMETERS \
    const int* l1_raw, unsigned long long, \
    const signed char* l2_weights, unsigned long long, \
    const float* l2_bias, unsigned long long, \
    const float* l3_weights, unsigned long long, \
    const float* l3_bias, unsigned long long, \
    const int* permutation, unsigned long long, \
    const unsigned* bucket_offsets, unsigned long long, \
    const unsigned* bucket_counts, unsigned long long, \
    const float* score, unsigned long long, \
    const float* wdl, unsigned long long, \
    float* net_output, unsigned long long, \
    float* output_gradient, unsigned long long, \
    double* loss_accumulator, unsigned long long, \
    float* l1_gradient, unsigned long long, \
    float* l2_weight_gradient, unsigned long long, \
    float* l2_bias_gradient, unsigned long long, \
    float* l3_weight_gradient, unsigned long long, \
    float* l3_bias_gradient, unsigned long long, \
    unsigned l2_out, unsigned num_buckets, float square_scale, \
    float per_pos_norm, double lambda, float sample_std, unsigned long long sample_key, \
    unsigned clamp_lambda, unsigned ignore_draws, \
    unsigned win_rate_model, float output_scale, float input_scaling, float input_offset, \
    float target_offset, float target_scaling
#define FUSED_TAIL_ARGUMENTS \
    l1_raw, l2_weights, l2_bias, l3_weights, l3_bias, permutation, bucket_offsets, \
    bucket_counts, score, wdl, net_output, output_gradient, loss_accumulator, l1_gradient, \
    l2_weight_gradient, l2_bias_gradient, l3_weight_gradient, l3_bias_gradient, l2_out, \
    num_buckets, square_scale, per_pos_norm, lambda, sample_std, sample_key, clamp_lambda, \
    ignore_draws, win_rate_model, output_scale, input_scaling, input_offset, target_offset, \
    target_scaling

extern "C" __global__ void layerstack_fused_tail_qat(
    FUSED_TAIL_PARAMETERS
) {
    layerstack_fused_tail<16, 6, false>(FUSED_TAIL_ARGUMENTS, {});
}

extern "C" __global__ void layerstack_fused_tail_qat_32(
    FUSED_TAIL_PARAMETERS
) {
    layerstack_fused_tail<32, 6, false>(FUSED_TAIL_ARGUMENTS, {});
}

extern "C" __global__ void layerstack_fused_tail_qat_48(
    FUSED_TAIL_PARAMETERS
) {
    layerstack_fused_tail<48, 6, false>(FUSED_TAIL_ARGUMENTS, {});
}

extern "C" __global__ void layerstack_fused_tail_qat_64(
    FUSED_TAIL_PARAMETERS
) {
    layerstack_fused_tail<64, 6, false>(FUSED_TAIL_ARGUMENTS, {});
}

extern "C" __global__ void layerstack_fused_tail_qat_80(
    FUSED_TAIL_PARAMETERS
) {
    layerstack_fused_tail<80, 6, false>(FUSED_TAIL_ARGUMENTS, {});
}

// Win-rate-model loss with an exponent, an asymmetry or a weight boost. `weight_sum` holds the
// result of `wrm_weight_sum` for this batch.
#define FUSED_TAIL_EXTENSION_PARAMETERS \
    float pow_exp, float qp_asymmetry, float weight_boost_w1, float weight_boost_w2, \
    const double* weight_sum, unsigned long long, unsigned batch
#define FUSED_TAIL_EXTENSION \
    {pow_exp, qp_asymmetry, weight_boost_w1, weight_boost_w2, weight_sum, batch}

extern "C" __global__ void layerstack_fused_tail_qat_extended_loss(
    FUSED_TAIL_PARAMETERS, FUSED_TAIL_EXTENSION_PARAMETERS
) {
    layerstack_fused_tail<16, 6, true>(FUSED_TAIL_ARGUMENTS, FUSED_TAIL_EXTENSION);
}

extern "C" __global__ void layerstack_fused_tail_qat_32_extended_loss(
    FUSED_TAIL_PARAMETERS, FUSED_TAIL_EXTENSION_PARAMETERS
) {
    layerstack_fused_tail<32, 6, true>(FUSED_TAIL_ARGUMENTS, FUSED_TAIL_EXTENSION);
}

extern "C" __global__ void layerstack_fused_tail_qat_48_extended_loss(
    FUSED_TAIL_PARAMETERS, FUSED_TAIL_EXTENSION_PARAMETERS
) {
    layerstack_fused_tail<48, 6, true>(FUSED_TAIL_ARGUMENTS, FUSED_TAIL_EXTENSION);
}

extern "C" __global__ void layerstack_fused_tail_qat_64_extended_loss(
    FUSED_TAIL_PARAMETERS, FUSED_TAIL_EXTENSION_PARAMETERS
) {
    layerstack_fused_tail<64, 6, true>(FUSED_TAIL_ARGUMENTS, FUSED_TAIL_EXTENSION);
}

extern "C" __global__ void layerstack_fused_tail_qat_80_extended_loss(
    FUSED_TAIL_PARAMETERS, FUSED_TAIL_EXTENSION_PARAMETERS
) {
    layerstack_fused_tail<80, 6, true>(FUSED_TAIL_ARGUMENTS, FUSED_TAIL_EXTENSION);
}

#undef FUSED_TAIL_PARAMETERS
#undef FUSED_TAIL_ARGUMENTS
#undef FUSED_TAIL_EXTENSION_PARAMETERS
#undef FUSED_TAIL_EXTENSION

#include "king_targets.cuh"

extern "C" __global__ void ft_king_aux_gradient(
    const int* rows, unsigned long long, const int* counts, unsigned long long,
    const void* output, unsigned long long, const float* bias, unsigned long long,
    void* gradient, unsigned long long, float* bias_gradient, unsigned long long,
    unsigned long long* clamps, unsigned long long,
    unsigned batch, unsigned stride, unsigned width, float weight, float gradient_scale,
    double* errors, float* sample
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float target[3];
    const bool valid = i < batch &&
        king_targets::compute(rows + partial_ft_row_offset(i, stride), counts[i], target);
    const bool half = gradient_scale > 0.0F;
    for (int j = 0; j < 3; ++j) {
        float residual = 0.0F;
        float delta = 0.0F;
        float main = 0.0F;
        if (valid) {
            auto k = partial_ft_row_offset(i, width) + j;
            float prediction = half ? __half2float(static_cast<const __half*>(output)[k])
                                    : static_cast<const float*>(output)[k];
            residual = prediction + bias[j] - target[j];
            delta = residual * (weight / (3.0F * batch));
            if (half) {
                auto* scaled = static_cast<__half*>(gradient) + k;
                float previous = __half2float(*scaled);
                main = previous / gradient_scale;
                *scaled = __float2half_rn(native_clamp_half(previous + delta * gradient_scale, clamps));
            } else {
                auto* cell = static_cast<float*>(gradient) + k;
                main = *cell;
                *cell += delta;
            }
            atomicAdd(bias_gradient + j, delta);
        } else if (sample && i < batch) {
            auto k = partial_ft_row_offset(i, width) + j;
            main = half ? __half2float(static_cast<const __half*>(gradient)[k]) / gradient_scale
                        : static_cast<const float*>(gradient)[k];
        }
        if (sample && i < batch) {
            size_t k = partial_ft_row_offset(i, 6) + 2 * j;
            sample[k] = main;
            sample[k + 1] = delta;
        }
        double squared = double(residual) * residual;
        for (int offset = 16; offset > 0; offset /= 2) {
            squared += __shfl_down_sync(0xffffffff, squared, offset);
        }
        if ((threadIdx.x & 31) == 0 && errors) atomicAdd(errors + j, squared);
    }
    unsigned count = __popc(__ballot_sync(0xffffffff, valid));
    if ((threadIdx.x & 31) == 0 && errors) atomicAdd(errors + 3, double(count));
}

// Each positive endpoint publishes its slot. Claiming one slot per negative endpoint
// preserves multiplicity even when a feature occurs more than once.
extern "C" __global__ void count_ft_disjoint_rows(
    const int* indices, unsigned long long, const int* nnz, unsigned long long,
    const int* lookup, unsigned long long, int* output, unsigned long long,
    unsigned* counts, unsigned long long, unsigned features, unsigned stride) {
    __shared__ unsigned slots[512];
    __shared__ int rows[256];
    const unsigned lane = threadIdx.x, pos = blockIdx.x, i = pos * stride + lane;
    const bool valid = lane < stride && int(lane) < nnz[pos];
    const int f = valid ? indices[i] : -1;
    rows[lane] = unsigned(f) < features ? f : -1;
    slots[lane] = slots[lane + 256] = 0;
    const int row = rows[lane];
    const int tag = unsigned(row) < features ? lookup[row] : 0;
    unsigned h = (unsigned(abs(tag)) * 2654435761U) >> 23;
    __syncthreads();
    if (tag > 0) {
        const unsigned entry = (unsigned(tag) << 8) | lane;
        while (atomicCAS(slots + h, 0U, entry)) h = (h + 1) & 511;
    }
    __syncthreads();
    if (tag < 0) {
        for (;; h = (h + 1) & 511) {
            const unsigned entry = atomicAdd(slots + h, 0U);
            if (!entry) break;
            if ((entry >> 8) == unsigned(-tag) &&
                atomicCAS(slots + h, entry, ~0U) == entry) {
                rows[entry & 255] = int(features) - tag - 1;
                rows[lane] = -1;
                break;
            }
        }
    }
    __syncthreads();
    if (valid) {
        output[i] = rows[lane];
        if (rows[lane] >= 0) atomicAdd(counts + rows[lane], 1U);
    }
}

extern "C" __global__ void gather_ft_shared_rows(
    const __half* gradient, unsigned long long, const unsigned* positions, unsigned long long,
    const unsigned* offsets, unsigned long long, float* result, unsigned long long,
    const unsigned* endpoints, unsigned long long, unsigned features, unsigned base,
    unsigned rows, unsigned width, unsigned pieces, float scale) {
    const unsigned tile = 2 * blockDim.x;
    const unsigned boundary = pieces * ((rows + tile - 1) / tile);
    const bool threat = blockIdx.x >= boundary;
    const unsigned packed = threat ? width : rows;
    const unsigned tiles = (packed + tile - 1) / tile;
    const unsigned block = threat ? blockIdx.x - boundary : blockIdx.x;
    const unsigned pair = (threat ? pieces : 0) + block / tiles;
    const unsigned begin = offsets[features + pair], end = offsets[features + pair + 1];
    const unsigned c = block % tiles * tile + 2 * threadIdx.x;
    if (begin == end || c >= packed) return;
    const unsigned col = threat && c >= width / 2 ? rows / 2 + c - width / 2 : c;
    const float2 sum = partial_ft_gather_fp16_pair_sum<true>(
        gradient + col, positions, begin, end, rows, scale);
    // Disjoint endpoints allow non-atomic updates.
    #pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned f = endpoints[2 * pair + j];
        const auto start = threat ? partial_ft_row_offset(base, rows) + partial_ft_row_offset(f - base, width)
                                  : partial_ft_row_offset(f, rows);
        float2* dst = reinterpret_cast<float2*>(result + start + c);
        *dst = make_float2(dst->x + sum.x, dst->y + sum.y);
    }
}

namespace ft_sampling {
__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

template<class T>
__device__ void norm(const T* stm, const T* nstm, float* norms, unsigned batch, unsigned rows) {
    const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= batch) return;
    float sum = 0;
    for (unsigned c = threadIdx.x % 32; c < rows; c += 32) {
        const auto j = partial_ft_row_offset(i, rows) + c;
        float a = stm[j], b = nstm[j];
        sum += a * a + b * b;
    }
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) norms[i] = sqrtf(sum);
}

__device__ unsigned long long mix(unsigned long long x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ float probability(float norm, float scale) {
    return fminf(1.f, fmaxf(.05f, norm * scale));
}
}

extern "C" __global__ void ft_sampling_norm(
    const void* stm, unsigned long long, const void* nstm, unsigned long long,
    float* norms, unsigned long long, unsigned batch, unsigned rows, unsigned fp16) {
    if (fp16) ft_sampling::norm(static_cast<const __half*>(stm), static_cast<const __half*>(nstm), norms, batch, rows);
    else ft_sampling::norm(static_cast<const float*>(stm), static_cast<const float*>(nstm), norms, batch, rows);
}

// Adds the squares left by `ft_post_grad_from_l1_*` in a fixed order.
extern "C" __global__ void ft_sampling_norm_finish(
    const float* parts, unsigned long long, float* norms, unsigned long long, unsigned batch, unsigned stride) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;
    float sum = 0;
    for (unsigned k = 0; k < stride; ++k) sum += parts[static_cast<unsigned long long>(i) * stride + k];
    norms[i] = sqrtf(sum);
}

// The search bisects the bit pattern of the scale, `LEVELS` halvings per launch: block `n - 1`
// evaluates node `n` of the binary tree of candidate midpoints. Record `pass` of `state` holds the
// interval the launch started from and the expected count at each node.
namespace ft_sampling {
constexpr unsigned LEVELS = 7;
constexpr unsigned NODES = 1U << LEVELS;
constexpr unsigned RECORD = NODES + 2;

// Positive float bit patterns are ordered, including across widely separated exponents.
__device__ void interval(const unsigned* state, unsigned pass, float target, unsigned& lo, unsigned& hi) {
    lo = 0;
    hi = 0x7f7fffff;
    if (pass == 0) return;
    const unsigned* record = state + (pass - 1) * RECORD;
    lo = record[0];
    hi = record[1];
    for (unsigned node = 1; node < NODES;) {
        const unsigned mid = lo + (hi - lo) / 2;
        const bool below = __uint_as_float(record[2 + node]) < target;
        if (below) lo = mid; else hi = mid;
        node = 2 * node + below;
    }
}
}

extern "C" __global__ void ft_sampling_search(
    const float* norms, unsigned long long, unsigned* state, unsigned long long,
    unsigned batch, float ratio, unsigned pass) {
    __shared__ float sums[32];
    const unsigned node = blockIdx.x + 1;
    if (node >= ft_sampling::NODES) return;
    unsigned lo, hi;
    ft_sampling::interval(state, pass, ratio * batch, lo, hi);
    unsigned* record = state + pass * ft_sampling::RECORD;
    const unsigned t = threadIdx.x;
    if (node == 1 && t == 0) {
        record[0] = lo;
        record[1] = hi;
    }
    for (int bit = 30 - __clz(node); bit >= 0; --bit) {
        const unsigned mid = lo + (hi - lo) / 2;
        if (node >> bit & 1U) lo = mid; else hi = mid;
    }
    const float scale = __uint_as_float(lo + (hi - lo) / 2);
    float sum = 0;
    for (unsigned i = t; i < batch; i += blockDim.x)
        sum += ft_sampling::probability(norms[i], scale);
    sum = ft_sampling::warp_sum(sum);
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = ft_sampling::warp_sum(t < blockDim.x / 32 ? sums[t] : 0.f);
        if (!t) record[2 + node] = __float_as_uint(sum);
    }
}

extern "C" __global__ void ft_sampling_draw(
    float* norms, unsigned long long, const int* counts, unsigned long long,
    int* selected, unsigned long long, const unsigned* state, unsigned long long,
    unsigned batch, float ratio, unsigned long long seed, unsigned long long step, unsigned passes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;
    unsigned lo, hi;
    ft_sampling::interval(state, passes, ratio * batch, lo, hi);
    const auto key = ft_sampling::mix(seed ^ ft_sampling::mix(step));
    const float p = ft_sampling::probability(norms[i], __uint_as_float(hi));
    const auto bits = ft_sampling::mix(key + i + 0x9e3779b97f4a7c15ULL);
    // The draw has 24 bits, so the correction uses the probability it actually realizes.
    const auto threshold = static_cast<unsigned>(ceilf(p * 0x1p24f));
    const bool keep = static_cast<unsigned>(bits >> 40) < threshold;
    selected[i] = keep ? counts[i] : 0;
    norms[i] = keep ? 0x1p24f / threshold : 0.f;
}

// `add` 0 overwrites every row, 1 adds to every row and 2 adds only to the rows of `window_rows`.
extern "C" __global__ void ft_sampled_gather(
    const void* gradient, unsigned long long, const unsigned* positions, unsigned long long,
    const unsigned* offsets, unsigned long long, float* result, unsigned long long,
    const unsigned* active, unsigned long long, const float* factors, unsigned long long,
    const unsigned* window_rows, unsigned long long,
    unsigned first, unsigned features, unsigned rows, unsigned width, unsigned add,
    float scale, unsigned masked, unsigned fp16, unsigned tile) {
    const bool pair = fp16 && !(rows % 4 || width % 4);
    const unsigned stride = pair ? 2 : 1;
    const unsigned span = stride * blockDim.x;
    const unsigned tiles = (width + span - 1) / span;
    const unsigned feature = tile ? blockIdx.x * blockDim.y + threadIdx.y : blockIdx.x / tiles;
    const unsigned c = (tile ? blockIdx.y : blockIdx.x % tiles) * span + stride * threadIdx.x;
    if (feature >= features || c >= width) return;
    const unsigned f = first + feature;
    if (add == 2) add = ft_window_adds(window_rows, f);
    unsigned p = offsets[f], end = offsets[f + 1];
    if (p == end && (add || (masked && !active[f]))) return;
    const unsigned col = c >= width / 2 ? c + (rows - width) / 2 : c;
    float* dst = result + partial_ft_row_offset(first, rows) + partial_ft_row_offset(feature, width) + c;
    float x = 0, y = 0;
    if (pair) {
        const float2 sum = partial_ft_gather_fp16_pair_sum<true, true>(
            static_cast<const __half*>(gradient) + col, positions, p, end, rows, scale, {}, factors);
        x = sum.x;
        y = sum.y;
        dst[1] = add ? dst[1] + y : y;
    } else {
        for (; p < end; ++p) {
            const unsigned pos = positions[p];
            const auto j = partial_ft_row_offset(pos, rows) + col;
            const float g = fp16 ? __half2float(static_cast<const __half*>(gradient)[j])
                                 : static_cast<const float*>(gradient)[j];
            x += g * (scale * factors[pos]);
        }
    }
    dst[0] = add ? dst[0] + x : x;
}

// Row `(slab, o)` of the Gram matrices `W W^T` of the L1 weights over all FT columns, where `W` adds
// the shared weights to those of bucket `slab`; the last slab holds the shared weights alone. Only
// `p <= o` is written, with the off-diagonal cells doubled so that a quadratic form needs no more.
extern "C" __global__ void ft_sampling_l1_gram(
    const float* l1_weights, unsigned long long, const float* shared_weights, unsigned long long,
    float* gram, unsigned long long, unsigned rows, unsigned outputs, unsigned buckets) {
    __shared__ float partial[64][8];
    const unsigned o = blockIdx.x, slab = blockIdx.y, t = threadIdx.x;
    const auto weight = [&](unsigned p, unsigned c) {
        const float shared = shared_weights[static_cast<unsigned long long>(c) * outputs + p];
        return slab < buckets
            ? shared + l1_weights[(static_cast<unsigned long long>(slab) * outputs + p) * rows + c]
            : shared;
    };
    for (unsigned p = 0; p <= o; ++p) {
        float sum = 0;
        for (unsigned c = t; c < rows; c += blockDim.x) sum = fmaf(weight(o, c), weight(p, c), sum);
        sum = ft_sampling::warp_sum(sum);
        if (t % 32 == 0) partial[p][t / 32] = sum;
    }
    __syncthreads();
    if (t > o) return;
    float sum = 0;
    for (unsigned warp = 0; warp < blockDim.x / 32; ++warp) sum += partial[t][warp];
    gram[(static_cast<unsigned long long>(slab) * outputs + o) * outputs + t] = t == o ? sum : 2 * sum;
}

// The norm of each position's L1 input gradient, `sqrt(g^T W W^T g)` with `g` its L1 output
// gradient. `scale` keeps the squares of small gradients in range.
extern "C" __global__ void ft_sampling_norm_from_l1(
    const float* l1_output_gradient_sorted, unsigned long long, const int* permutation, unsigned long long,
    const int* bucket_sorted, unsigned long long, const float* gram, unsigned long long,
    float* norms, unsigned long long, unsigned padded_batch, unsigned outputs, unsigned buckets, float scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded_batch || permutation[i] < 0) return;
    const int bucket = bucket_sorted[i];
    const unsigned slab = bucket >= 0 && static_cast<unsigned>(bucket) < buckets ? bucket : buckets;
    const float* g = l1_output_gradient_sorted + partial_ft_row_offset(i, outputs);
    const float* row = gram + static_cast<unsigned long long>(slab) * outputs * outputs;
    float sum = 0;
    for (unsigned o = 0; o < outputs; ++o, row += outputs) {
        float inner = 0;
        for (unsigned p = 0; p <= o; ++p) inner = fmaf(row[p], g[p] * scale, inner);
        sum = fmaf(inner, g[o] * scale, sum);
    }
    norms[permutation[i]] = sqrtf(fmaxf(sum, 0.f));
}

// Gives each kept position its own gradient row, in no particular order, and copies its factor
// there. The caller zeroes `used`.
extern "C" __global__ void ft_kept_rows_assign(
    const float* factors, unsigned long long, unsigned* slots, unsigned long long,
    unsigned* used, unsigned long long, float* row_factors, unsigned long long, unsigned batch) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;
    if (factors[i] == 0) {
        slots[i] = 0xffffffffU;
        return;
    }
    const unsigned slot = atomicAdd(used, 1U);
    slots[i] = slot;
    row_factors[slot] = factors[i];
}

// Gives each kept position its own row of the dense gradient matrix, in no particular order.
// Positions that were not kept or find no free row get `UINT_MAX`. The caller zeroes `used`.
extern "C" __global__ void ft_dense_rows_slots(
    const float* factors, unsigned long long, unsigned* slots, unsigned long long,
    unsigned* used, unsigned long long, unsigned batch, unsigned capacity) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;
    const unsigned slot = factors[i] == 0 ? capacity : atomicAdd(used, 1U);
    slots[i] = slot < capacity ? slot : 0xffffffffU;
}

// Moves the references to `n` chosen rows from the index into a matrix of sampling factors with
// one row per position, and counts the remaining references per feature. `columns` maps a feature
// and `slots` a position to its place in the matrix; columns of `UINT_MAX` and slots from `capacity`
// on have none. `mark` also sets `active_rows` for every referenced row, moved or not. `n` is even.
// The caller zeroes the matrix and `row_counts`.
extern "C" __global__ void ft_dense_rows_split(
    const int* indices, unsigned long long, const int* counts, unsigned long long,
    const unsigned* columns, unsigned long long, const unsigned* slots, unsigned long long,
    const float* factors, unsigned long long, int* rest, unsigned long long,
    unsigned* row_counts, unsigned long long, __half* matrix, unsigned long long,
    unsigned* active_rows, unsigned long long,
    unsigned batch, unsigned max_active, unsigned n, unsigned rows, unsigned capacity, unsigned mark) {
    visit_active_slots(counts, batch, max_active, [&](unsigned position, unsigned i) {
        const int feature = indices[i];
        if (feature < 0 || static_cast<unsigned>(feature) >= rows) {
            rest[i] = -1;
            return;
        }
        if (mark) mark_feature_row(active_rows, feature);
        const unsigned column = columns[feature], slot = slots[position];
        bool move = column != 0xffffffffU && slot < capacity && factors[position] < 65504.f;
        if (move) {
            // The matrix holds one reference per position and row, so a repeated one stays in the
            // index. The nonzero factor is the same for the whole matrix row, so OR-ing it in
            // again changes nothing and returns that the cell was taken.
            const auto cell = static_cast<unsigned long long>(slot) * n + column;
            const unsigned shift = 16 * (cell % 2);
            const unsigned value = __half_as_ushort(__float2half(factors[position]));
            const unsigned old = atomicOr(reinterpret_cast<unsigned*>(matrix) + cell / 2, value << shift);
            move = (old >> shift & 0xffffU) == 0;
        }
        rest[i] = move ? -1 : feature;
        if (!move) atomicAdd(row_counts + feature, 1U);
    });
}

// Copies the FP16 gradient rows of the kept positions of both perspectives to `slots`.
extern "C" __global__ void ft_dense_rows_compact(
    const __half* stm, unsigned long long, const __half* nstm, unsigned long long,
    __half* stm_rows, unsigned long long, __half* nstm_rows, unsigned long long,
    const unsigned* slots, unsigned long long, unsigned batch, unsigned rows) {
    const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= batch || slots[i] == 0xffffffffU) return;
    for (unsigned c = 4 * (threadIdx.x % 32); c < rows; c += 128) {
        const auto from = partial_ft_row_offset(i, rows) + c;
        const auto to = partial_ft_row_offset(slots[i], rows) + c;
        *reinterpret_cast<uint2*>(stm_rows + to) = *reinterpret_cast<const uint2*>(stm + from);
        *reinterpret_cast<uint2*>(nstm_rows + to) = *reinterpret_cast<const uint2*>(nstm + from);
    }
}

// Int8 copy of the sampled FT gradient, with one scale per position over both perspectives.
namespace ft_grad_i8 {
// Two FP16 magnitudes as integers. They order like the values, with infinity and NaN on top.
__device__ __forceinline__ unsigned larger_magnitude(unsigned pair) {
    return max(pair & 0x7fffU, pair >> 16 & 0x7fffU);
}

__device__ __forceinline__ unsigned level(unsigned short bits, float scale) {
    return static_cast<unsigned>(static_cast<int>(rintf(__half2float(__ushort_as_half(bits)) * scale))) & 0xffU;
}

__device__ __forceinline__ unsigned two_levels(unsigned pair, float scale) {
    return level(static_cast<unsigned short>(pair), scale)
        | level(static_cast<unsigned short>(pair >> 16), scale) << 8;
}

struct Word {
    unsigned levels;
    float factor;
};

struct Columns {
    const signed char* gradient;
    const unsigned* positions;
    unsigned next, end;
};

__device__ __forceinline__ Word load(
    const Columns& side, unsigned position, unsigned rows, const float* factors
) {
    const auto word = reinterpret_cast<const unsigned*>(side.gradient + partial_ft_row_offset(position, rows));
    return {*word, factors[position]};
}

__device__ __forceinline__ void accumulate(float (&sum)[4], Word value, float scale) {
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const auto level = static_cast<signed char>(value.levels >> 8 * k);
        sum[k] = __fmaf_rn(static_cast<float>(level), scale * value.factor, sum[k]);
    }
}

__device__ __forceinline__ void add_rest(
    float (&sum)[4], Columns side, unsigned rows, float scale, const float* factors
) {
    auto load_word = [&](unsigned position) { return load(side, position, rows, factors); };
    auto add_word = [&](unsigned, Word value) { accumulate(sum, value, scale); };
#pragma unroll 1
    for (; side.end - side.next >= 12; side.next += 12) gather_fp16_group<12>(side.positions, side.next, load_word, add_word);
#pragma unroll 1
    for (; side.end - side.next >= 4; side.next += 4) gather_fp16_group<4>(side.positions, side.next, load_word, add_word);
    for (; side.next < side.end; ++side.next) add_word(0, load_word(side.positions[side.next]));
}
}

// Rounds the kept positions of both perspectives to `levels`, and with `dense` copies their FP16
// rows to `slots` from the same read. With `compact` the kept positions fill the gradient rows
// below `*used`, and the later rows and factors are stale. `level_factors` gets the sampling factor
// times the value of one level: zero for an all-zero position, and NaN for one with a non-finite
// value, so that every row that uses the position turns NaN. The rows of dropped positions keep old
// levels; no index refers to them. The dynamic shared memory holds both rows of each warp's position.
extern "C" __global__ void ft_grad_i8_compact(
    const __half* stm, unsigned long long, const __half* nstm, unsigned long long,
    signed char* stm_levels, unsigned long long, signed char* nstm_levels, unsigned long long,
    const float* factors, unsigned long long, float* level_factors, unsigned long long,
    __half* stm_rows, unsigned long long, __half* nstm_rows, unsigned long long,
    const unsigned* slots, unsigned long long, const unsigned* used, unsigned long long,
    unsigned batch, unsigned rows, unsigned dense, unsigned compact) {
    extern __shared__ uint2 staged[];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned i = blockIdx.x * (blockDim.x / 32) + warp;
    if (i >= (compact ? *used : batch) || factors[i] == 0) return;
    const unsigned words = rows / 4;
    const unsigned slot = dense ? slots[i] : 0xffffffffU;
    unsigned largest = 0;
#pragma unroll
    for (unsigned side = 0; side < 2; ++side) {
        const auto from = reinterpret_cast<const uint2*>((side ? nstm : stm) + partial_ft_row_offset(i, rows));
        const auto to = reinterpret_cast<uint2*>((side ? nstm_rows : stm_rows) + partial_ft_row_offset(slot, rows));
        uint2* stage = staged + (2 * warp + side) * words;
        for (unsigned w = lane; w < words; w += 32) {
            const uint2 x = from[w];
            stage[w] = x;
            if (slot != 0xffffffffU) to[w] = x;
            largest = max(largest, max(ft_grad_i8::larger_magnitude(x.x), ft_grad_i8::larger_magnitude(x.y)));
        }
    }
#pragma unroll
    for (int d = 16; d; d /= 2) largest = max(largest, __shfl_xor_sync(0xffffffffU, largest, d));
    const bool finite = largest < 0x7c00U;
    const float maximum = __half2float(__ushort_as_half(static_cast<unsigned short>(largest)));
    const float scale = finite && largest ? 127.f / maximum : 0.f;
#pragma unroll
    for (unsigned side = 0; side < 2; ++side) {
        const auto to = reinterpret_cast<unsigned*>((side ? nstm_levels : stm_levels) + partial_ft_row_offset(i, rows));
        const uint2* stage = staged + (2 * warp + side) * words;
        for (unsigned w = lane; w < words; w += 32) {
            const uint2 x = stage[w];
            to[w] = finite ? ft_grad_i8::two_levels(x.x, scale) | ft_grad_i8::two_levels(x.y, scale) << 16 : 0U;
        }
    }
    if (lane == 0) level_factors[i] = finite ? factors[i] * (maximum / 127.f) : __uint_as_float(0x7fc00000U);
}

// `ft_gather_interleaved_tile` for the levels of `ft_grad_i8_compact`; a thread handles four
// columns. Positions have different factors, so their levels add up in FP32. Without `tile` the
// grid is one-dimensional, a block holds one row, and all columns of a row come before the next.
extern "C" __global__ void ft_gather_interleaved_i8(
    const signed char* stm, unsigned long long, const unsigned* sp, unsigned long long,
    const unsigned* so, unsigned long long, const signed char* nstm, unsigned long long,
    const unsigned* np, unsigned long long, const unsigned* no, unsigned long long,
    float* result, unsigned long long, const unsigned* active, unsigned long long,
    const float* level_factors, unsigned long long, const unsigned* window_rows, unsigned long long,
    unsigned first, unsigned features, unsigned rows, unsigned width, float scale,
    unsigned window, unsigned tile
) {
    const unsigned span = 4 * blockDim.x;
    const unsigned tiles = (width + span - 1) / span;
    const unsigned feature = tile ? blockIdx.x * blockDim.y + threadIdx.y : blockIdx.x / tiles;
    const unsigned c = (tile ? blockIdx.y : blockIdx.x % tiles) * span + 4 * threadIdx.x;
    if (feature >= features || c >= width) return;
    const unsigned f = first + feature;
    const unsigned col = c >= width / 2 ? c + (rows - width) / 2 : c;
    ft_grad_i8::Columns x{stm + col, sp, so[f], so[f + 1]}, y{nstm + col, np, no[f], no[f + 1]};
    const bool add = window && ft_window_adds(window_rows, f);
    if (x.next == x.end && y.next == y.end && (add || !active[f])) return;
    float sum[4] = {}, other[4] = {};
#pragma unroll 1
    for (; x.end - x.next >= 12 && y.end - y.next >= 12; x.next += 12, y.next += 12) {
        ft_grad_i8::Word a[12], b[12];
#pragma unroll
        for (unsigned k = 0; k < 12; ++k) {
            a[k] = ft_grad_i8::load(x, sp[x.next + k], rows, level_factors);
            b[k] = ft_grad_i8::load(y, np[y.next + k], rows, level_factors);
        }
#pragma unroll
        for (unsigned k = 0; k < 12; ++k) {
            ft_grad_i8::accumulate(sum, a[k], scale);
            ft_grad_i8::accumulate(other, b[k], scale);
        }
    }
    ft_grad_i8::add_rest(sum, x, rows, scale, level_factors);
    ft_grad_i8::add_rest(other, y, rows, scale, level_factors);
    float4* target = reinterpret_cast<float4*>(
        result + partial_ft_row_offset(first, rows) + partial_ft_row_offset(feature, width) + c);
    const float4 old = add ? *target : float4{};
    *target = make_float4(old.x + (sum[0] + other[0]), old.y + (sum[1] + other[1]),
                          old.z + (sum[2] + other[2]), old.w + (sum[3] + other[3]));
}

// Adds the products of the chosen rows, piece rows first, to the gradient. Every product has `rows`
// columns, of which Threat rows use the first `width / 2` of each half. Rows without a reference in
// the batch hold an old gradient and are skipped.
extern "C" __global__ void ft_dense_rows_add(
    const float* products, unsigned long long, const unsigned* features, unsigned long long,
    float* result, unsigned long long, const unsigned* active, unsigned long long,
    unsigned pieces, unsigned base, unsigned rows, unsigned width, unsigned long long cells) {
    const unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const auto split = partial_ft_row_offset(pieces, rows);
    const bool threat = i >= split;
    const unsigned stride = threat ? width : rows;
    const unsigned long long j = threat ? i - split : i;
    const unsigned row = (threat ? pieces : 0) + j / stride;
    const unsigned c = j % stride;
    const unsigned f = features[row];
    if (!active[f]) return;
    const auto start = threat ? partial_ft_row_offset(base, rows) + partial_ft_row_offset(f - base, width)
                              : partial_ft_row_offset(f, rows);
    result[start + c] += products[partial_ft_row_offset(row, rows) + (c < stride / 2 ? c : c + (rows - stride) / 2)];
}

// The inverse index stores the scaled sampling factor next to the gradient slot.
// Each kept position has a factor in [1, 2^24] (the draw uses 24 bits). In the
// narrow layout the exponent is relative to the scale's exponent. Five bits
// suffice for the exponent difference and the remaining eleven hold the fraction.
namespace ft_inline {
__host__ __device__ constexpr unsigned encode(unsigned bits, unsigned base, unsigned slot) {
    const unsigned rounded = bits + 0x7ffU + ((bits >> 12) & 1U);
    return ((rounded - base) << 4 & 0xffff0000U) | slot;
}
__host__ __device__ constexpr unsigned decode(unsigned word, unsigned base) {
    return base + ((word >> 16) << 12);
}
static_assert(decode(encode(0x3f800000, 0x33800000, 65535), 0x33800000) == 0x3f800000);

struct Entry {
    unsigned slot;
    float multiplier;
};
__device__ __forceinline__ Entry unpack(uint2 v, unsigned) {
    return {v.x, __uint_as_float(v.y)};
}
__device__ __forceinline__ Entry unpack(unsigned v, unsigned base) {
    return {v & 65535U, __uint_as_float(decode(v, base))};
}
}

extern "C" __global__ void scatter_weighted_slots(
    const int* indices, unsigned long long, const int* counts, unsigned long long,
    const unsigned* offsets, unsigned long long, unsigned* counters, unsigned long long,
    unsigned* positions, unsigned long long, const unsigned* slots, unsigned long long,
    const float* factors, unsigned long long, unsigned batch, unsigned max_active,
    unsigned columns, float scale, unsigned narrow
) {
    visit_active_slots(counts, batch, max_active, [&](unsigned row, unsigned i) {
        const unsigned f = static_cast<unsigned>(indices[i]);
        if (f >= columns) return;
        const unsigned at = offsets[f] + atomicAdd(counters + f, 1U);
        const unsigned bits = __float_as_uint(__fmul_rn(scale, factors[row]));
        if (narrow) {
            positions[at] = ft_inline::encode(bits, __float_as_uint(scale) & 0xff800000U, slots[row]);
        } else {
            reinterpret_cast<uint2*>(positions)[at] = make_uint2(slots[row], bits);
        }
    });
}

namespace ft_inline {
template<unsigned N, typename Ref>
__device__ __forceinline__ void sum_side(
    float (&sum)[N], const __half* input, const Ref* index, unsigned i, unsigned end,
    unsigned rows, unsigned base
) {
    auto load = [&](unsigned p) {
        if constexpr (N == 4)
            return *reinterpret_cast<const uint2*>(input + partial_ft_row_offset(p, rows));
        else
            return *reinterpret_cast<const unsigned*>(input + partial_ft_row_offset(p, rows));
    };
    auto add = [&](auto v, float factor) {
#pragma unroll
        for (unsigned k = 0; k < N; ++k) {
            unsigned word;
            if constexpr (N == 4) word = k < 2 ? v.x : v.y;
            else word = v;
            const auto bits = static_cast<unsigned short>(word >> (16 * (k % 2)));
            sum[k] = __fmaf_rn(__half2float(__ushort_as_half(bits)), factor, sum[k]);
        }
    };
    constexpr unsigned depth = 8;
#pragma unroll 1
    for (; end - i >= depth; i += depth) {
        Entry entries[depth];
        decltype(load(0U)) values[depth];
#pragma unroll
        for (unsigned k = 0; k < depth; ++k) entries[k] = unpack(index[i + k], base);
#pragma unroll
        for (unsigned k = 0; k < depth; ++k) values[k] = load(entries[k].slot);
#pragma unroll
        for (unsigned k = 0; k < depth; ++k) add(values[k], entries[k].multiplier);
    }
    for (; i < end; ++i) {
        const auto e = unpack(index[i], base);
        add(load(e.slot), e.multiplier);
    }
}

template<unsigned N, typename Ref>
__device__ __forceinline__ void gather(
    const __half* stm, const Ref* sp, const unsigned* so,
    const __half* nstm, const Ref* np, const unsigned* no,
    float* result, const unsigned* active, const unsigned* window_rows,
    unsigned first, unsigned features, unsigned rows, unsigned width, float scale, unsigned window
) {
    const unsigned feature = blockIdx.x * blockDim.y + threadIdx.y;
    const unsigned c = N * (blockIdx.y * blockDim.x + threadIdx.x);
    if (feature >= features || c >= width) return;
    const unsigned f = first + feature;
    const unsigned i = so[f], end = so[f + 1], j = no[f], ne = no[f + 1];
    const bool add = window && ft_window_adds(window_rows, f);
    if (i == end && j == ne && (add || !active[f])) return;
    const unsigned col = c >= width / 2 ? c + (rows - width) / 2 : c;
    const unsigned base = __float_as_uint(scale) & 0xff800000U;
    float a[N] = {}, b[N] = {};
    sum_side(a, stm + col, sp, i, end, rows, base);
    if (j != ne) {
        sum_side(b, nstm + col, np, j, ne, rows, base);
#pragma unroll
        for (unsigned k = 0; k < N; ++k) a[k] = __fadd_rn(a[k], b[k]);
    }
    float* dst = result + partial_ft_row_offset(first, rows) + partial_ft_row_offset(feature, width) + c;
    if constexpr (N == 4) {
        auto* p = reinterpret_cast<float4*>(dst);
        float4 v = make_float4(a[0], a[1], a[2], a[3]);
        if (add) {
            const auto old = __ldcs(p);
            v = make_float4(__fadd_rn(old.x, v.x), __fadd_rn(old.y, v.y),
                            __fadd_rn(old.z, v.z), __fadd_rn(old.w, v.w));
        }
        __stcs(p, v);
    } else {
        auto* p = reinterpret_cast<float2*>(dst);
        float2 v = make_float2(a[0], a[1]);
        if (add) {
            const auto old = __ldcs(p);
            v = make_float2(__fadd_rn(old.x, v.x), __fadd_rn(old.y, v.y));
        }
        __stcs(p, v);
    }
}
}

#define FT_INDEX_KERNEL(name, Ref) \
extern "C" __global__ void name( \
    const __half* stm, unsigned long long, const Ref* sp, unsigned long long, \
    const unsigned* so, unsigned long long, const __half* nstm, unsigned long long, \
    const Ref* np, unsigned long long, const unsigned* no, unsigned long long, \
    float* result, unsigned long long, const unsigned* active, unsigned long long, \
    const unsigned* window_rows, unsigned long long, unsigned first, unsigned features, \
    unsigned rows, unsigned width, float scale, unsigned window \
) { \
    if (first == 0 && width == rows && rows % 4 == 0) \
        ft_inline::gather<4>(stm, sp, so, nstm, np, no, result, active, window_rows, \
                             first, features, rows, width, scale, window); \
    else \
        ft_inline::gather<2>(stm, sp, so, nstm, np, no, result, active, window_rows, \
                             first, features, rows, width, scale, window); \
}
FT_INDEX_KERNEL(ft_gather_index64, uint2)
FT_INDEX_KERNEL(ft_gather_index32, unsigned)
#undef FT_INDEX_KERNEL
