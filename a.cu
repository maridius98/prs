#ifndef __global__
#include "cuda_runtime.h"
#include "helpers.h"
#endif

#include <inttypes.h>
#include <stdio.h>

constexpr int N = 1 << 20;
constexpr int WARP_THREADS = 256;


__global__ void add(const int* a, const int* b, int* c, int n) {
    int tid = blockIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
};

__global__ void add_by_thread(const int* a, const int* b, int* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    while (tid < n) {
        c[tid] = a[tid] + b[tid];
        tid += blockDim.x * gridDim.x;
    }
}


int main(void) {
    int host_vector_left[N], host_vector_right[N], host_output_vector[N];
    for (int i; i<N; i++) {
        host_vector_left[i] = i;
        host_vector_right[i] = i*i;
    }

    int *device_vector_left, *device_vector_right, *device_vector_output;
    constexpr size_t SIZE = sizeof(int) * N;
    cudaMalloc((void**)&device_vector_left, SIZE);
    cudaMalloc((void**)&device_vector_right, SIZE);
    cudaMalloc((void**)&device_vector_output, SIZE);

    cudaMemcpy(device_vector_left, host_vector_left, SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(device_vector_right, host_vector_right, SIZE, cudaMemcpyHostToDevice);

    dim3 threads_per_block(WARP_THREADS);
    dim3 blocks_per_grid((N + WARP_THREADS - 1) / WARP_THREADS);

    add_by_thread<<<blocks_per_grid, threads_per_block>>>(device_vector_left, device_vector_right, device_vector_output, N);
    cudaDeviceSynchronize();

    cudaMemcpy(host_output_vector, device_vector_output, SIZE, cudaMemcpyDeviceToHost);

    cudaFree(device_vector_left);
    cudaFree(device_vector_right);
    cudaFree(device_vector_output);

    for (int i; i < N; i++) { 
        if (host_vector_left[i] + host_vector_right[i] != host_output_vector[i]) {
            printf("ERROR, %d + %d != %d", host_vector_left[i], host_vector_right[i], host_output_vector[i]);
        }
    }


}