// SPDX-License-Identifier: Apache-2.0
// Native HIP implementation of the pinned NanoQuant checkpoint sign and scale semantics.
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

template<class T>
__device__ float as_float(T value) { return static_cast<float>(value); }
template<>
__device__ float as_float(__half value) { return __half2float(value); }

__device__ float sign_at(const std::uint32_t* row, int k) {
    return ((row[k / 32] >> (k % 32)) & 1u) ? -1.0f : 1.0f;
}

constexpr int vector_threads = 128;

template<class T>
__global__ void decode_dot(const T* x, const std::uint32_t* packed, const float* pre,
                           const float* post, const float* bias, float* y, int in, int out) {
    const int row = blockIdx.x;
    const int thread = threadIdx.x;
    const auto* weights = packed + std::size_t(row) * ((in + 31) / 32);
    __shared__ float sums[vector_threads];
    float acc = 0.0f;
    for (int k = thread; k < in; k += vector_threads) {
        const float activation = as_float(x[k]) * (pre ? pre[k] : 1.0f);
        acc += activation * sign_at(weights, k);
    }
    sums[thread] = acc;
    __syncthreads();
    for (int stride = vector_threads / 2; stride > 0; stride /= 2) {
        if (thread < stride) sums[thread] += sums[thread + stride];
        __syncthreads();
    }
    if (thread == 0) y[row] = sums[0] * (post ? post[row] : 1.0f) + (bias ? bias[row] : 0.0f);
}

// Each logical 32-lane group produces a separate output row. No inter-wave LDS barriers.
template<class T>
__global__ void decode_wave32(const T* x, const std::uint32_t* packed, const float* pre,
                             const float* post, const float* bias, float* y, int in, int out) {
    constexpr int lanes = 32;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x * (vector_threads / lanes) + threadIdx.x / lanes;
    const bool active = row < out;
    float acc = 0.0f;
    if (active) {
        const auto* weights = packed + std::size_t(row) * ((in + 31) / 32);
        for (int k = lane; k < in; k += lanes) {
            const float activation = as_float(x[k]) * (pre ? pre[k] : 1.0f);
            acc += activation * sign_at(weights, k);
        }
    }
    for (int offset = lanes / 2; offset > 0; offset /= 2) {
        acc += __shfl_down(acc, offset, lanes);
    }
    if (active && lane == 0) y[row] = acc * (post ? post[row] : 1.0f) + (bias ? bias[row] : 0.0f);
}

constexpr int tile_m = 8;
constexpr int tile_n = 16;
constexpr int tile_k = 32;

template<class T>
__global__ void prefill_dot(const T* x, const std::uint32_t* packed, const float* pre,
                            const float* post, const float* bias, float* y, int batch, int in, int out) {
    __shared__ float activations[tile_m][tile_k];
    __shared__ std::uint32_t weight_words[tile_n];
    const int tid = threadIdx.x;
    const int first_m = blockIdx.y * tile_m;
    const int first_n = blockIdx.x * tile_n;
    const int m = first_m + tid / tile_n;
    const int n = first_n + tid % tile_n;
    const int words = (in + 31) / 32;
    float acc = 0.0f;
    for (int offset = 0; offset < in; offset += tile_k) {
        for (int i = tid; i < tile_m * tile_k; i += tile_m * tile_n) {
            const int source_m = first_m + i / tile_k;
            const int k = offset + i % tile_k;
            activations[i / tile_k][i % tile_k] = source_m < batch && k < in
                ? as_float(x[std::size_t(source_m) * in + k]) * (pre ? pre[k] : 1.0f) : 0.0f;
        }
        if (tid < tile_n) {
            const int row = first_n + tid;
            weight_words[tid] = row < out ? packed[std::size_t(row) * words + offset / 32] : 0u;
        }
        __syncthreads();
        const auto weight = weight_words[tid % tile_n];
        for (int k = 0; k < tile_k; ++k) {
            const float a = activations[tid / tile_n][k];
            acc += ((weight >> k) & 1u) ? -a : a;
        }
        __syncthreads();
    }
    if (m < batch && n < out) {
        y[std::size_t(m) * out + n] = acc * (post ? post[n] : 1.0f) + (bias ? bias[n] : 0.0f);
    }
}

template<class T>
hipError_t launch(const T* x, const std::uint32_t* weights, const float* pre, const float* post,
                  const float* bias, float* output, int batch, int inputs, int outputs, hipStream_t stream, bool wave32) {
    if (batch == 1 && wave32) {
        hipLaunchKernelGGL(decode_wave32<T>, dim3((outputs + 3) / 4), dim3(vector_threads), 0, stream,
                           x, weights, pre, post, bias, output, inputs, outputs);
    } else if (batch == 1) {
        hipLaunchKernelGGL(decode_dot<T>, dim3(outputs), dim3(vector_threads), 0, stream,
                           x, weights, pre, post, bias, output, inputs, outputs);
    } else {
        dim3 grid((outputs + tile_n - 1) / tile_n, (batch + tile_m - 1) / tile_m);
        hipLaunchKernelGGL(prefill_dot<T>, grid, dim3(tile_m * tile_n), 0, stream,
                           x, weights, pre, post, bias, output, batch, inputs, outputs);
    }
    return hipGetLastError();
}

}  // namespace

extern "C" const char* nq_hip_error(int code) { return hipGetErrorString(static_cast<hipError_t>(code)); }

extern "C" int nq_hip_linear(const void* x, const std::uint32_t* v, const std::uint32_t* u,
                             const float* pre, const float* mid, const float* post, const float* bias,
                             float* hidden, float* output, int batch, int inputs, int rank, int outputs,
                             int dtype, hipStream_t stream, int wave32) {
    if (!x || !v || !u || !pre || !post || !hidden || !output ||
        batch < 1 || inputs < 1 || rank < 1 || outputs < 1) return hipErrorInvalidValue;
    hipError_t error;
    switch (dtype) {
        case 0: error = launch(static_cast<const float*>(x), v, pre, mid, nullptr, hidden,
                               batch, inputs, rank, stream, wave32 != 0); break;
        case 1: error = launch(static_cast<const __half*>(x), v, pre, mid, nullptr, hidden,
                               batch, inputs, rank, stream, wave32 != 0); break;
        case 2: error = launch(static_cast<const hip_bfloat16*>(x), v, pre, mid, nullptr, hidden,
                               batch, inputs, rank, stream, wave32 != 0); break;
        default: return hipErrorInvalidValue;
    }
    if (error != hipSuccess) return error;
    return launch(hidden, u, nullptr, post, bias, output, batch, rank, outputs, stream, wave32 != 0);
}
