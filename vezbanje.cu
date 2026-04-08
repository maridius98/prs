#ifndef __global__
#include "cuda_runtime.h"
#include "helpers.h"
#endif

#include <inttypes.h>
#include <stdio.h>

constexpr int N = 1048576;
constexpr int SIZE = N * sizeof(int);
constexpr int THREAD_COUNT = 256;

__global__ void add_by_block(int *a, int* b, int *c, int max_size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    while (tid < N) {
        c[tid] = a[tid] + b[tid];
        tid += blockIdx.x * blockDim.x;
    }
}

int main(void) {
    int host_vector_left[N], host_vector_right[N], host_vector_output[N];

    int *device_vector_left, *device_vector_right, *device_vector_output;

    for (int i = 0; i < N; i++) {
        host_vector_left[i] = i;
        host_vector_right[i] = 2 * i;
    }

    cudaMalloc((void**)&device_vector_left, SIZE);
    cudaMalloc((void**)&device_vector_right, SIZE);
    cudaMalloc((void**)&device_vector_output, SIZE);

    cudaMemcpy(device_vector_left, host_vector_left, SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(device_vector_right, host_vector_right, SIZE, cudaMemcpyHostToDevice);

    dim3 threads_per_block(THREAD_COUNT);
    dim3 blocks_per_grid((N + THREAD_COUNT - 1) / THREAD_COUNT);

    add_by_block<<<blocks_per_grid, threads_per_block>>>(device_vector_left, device_vector_right, device_vector_output, N);

    cudaMemcpy(host_vector_output, device_vector_output, SIZE, cudaMemcpyDeviceToHost);

    cudaFree(device_vector_left);
    cudaFree(device_vector_right);
    cudaFree(device_vector_output);

    for (int i = 0; i < N; i++) {
        if (host_vector_left[i] + host_vector_right[i] != host_vector_output[i]) {
            printf("ALO DOSLO JE DO GRESKE");
        }
    }
}