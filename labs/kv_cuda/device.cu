// Original bounded FP32 decode kernels, not copied vLLM kernel code.
extern "C" __global__ void append_kv(
    float* keys, float* values, const float* input_k, const float* input_v,
    int block, int used, int count, int B, int H, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * H * D) {
        long long offset = ((long long)block * B + used) * H * D + i;
        keys[offset] = input_k[i];
        values[offset] = input_v[i];
    }
}

extern "C" __global__ void paged_decode(
    const float* keys, const float* values, const int* table,
    const float* query, float* output, int length, int B, int H, int D) {
    const int head = blockIdx.x, lane = threadIdx.x;
    // FP32 storage does not imply FP32 intermediates can represent all finite
    // inputs. D<=128 and T<=1024 bound these sums safely within FP64 range.
    __shared__ double dot[128], alpha, beta, denominator, maximum;
    if (lane == 0) { denominator = 0.0f; maximum = -__int_as_float(0x7f800000); }
    double accumulator = 0.0;
    const double q = lane < D ? (double)query[head * D + lane] : 0.0;
    __syncthreads();
    for (int token = 0; token < length; ++token) {
        const int physical = table[token / B];
        const long long offset = (((long long)physical * B + token % B) * H + head) * D;
        dot[lane] = lane < D ? q * keys[offset + lane] : 0.0f;
        __syncthreads();
        for (int stride = 64; stride; stride /= 2) {
            if (lane < stride) dot[lane] += dot[lane + stride];
            __syncthreads();
        }
        if (lane == 0) {
            const double score = dot[0] / sqrt((double)D);
            const double next = fmax(maximum, score);
            // Rescale the OLD weighted sum whenever the running maximum rises.
            alpha = exp(maximum - next); beta = exp(score - next);
            denominator = denominator * alpha + beta; maximum = next;
        }
        __syncthreads();
        if (lane < D) accumulator = accumulator * alpha + beta * values[offset + lane];
        // No lane may overwrite alpha/beta before every consumer has read them.
        __syncthreads();
    }
    if (lane < D) output[head * D + lane] = length ? accumulator / denominator : 0.0f;
}
