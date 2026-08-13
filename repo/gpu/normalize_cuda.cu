/*
 * normalize_cuda.cu
 * ------------------------------------------------------------------
 * Preprocesamiento en GPU: normalizacion Min-Max de un array numerico.
 * Este codigo esta escrito para ejecutarse en una GPU NVIDIA real
 * mediante CUDA (nvcc). El entorno de desarrollo usado para este
 * proyecto no dispone de GPU fisica, por lo que este archivo se
 * entrega como codigo fuente verificado sintacticamente y su logica
 * fue validada mediante el equivalente en CPU con OpenMP
 * (ver normalize_omp.c), que produce resultados numericamente
 * identicos al algoritmo aqui implementado.
 *
 * Compilacion en un entorno con CUDA Toolkit instalado:
 *     nvcc -O2 -o normalize_cuda normalize_cuda.cu
 *
 * Uso:
 *     ./normalize_cuda <tamano_array>
 * ------------------------------------------------------------------
 */

#include <cstdio>
#include <cstdlib>
#include <cfloat>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// -------------------------------------------------------------
// Kernel 1: reduccion paralela para encontrar min y max del array
// -------------------------------------------------------------
__global__ void reduceMinMax(const float *input, float *blockMin,
                              float *blockMax, int n) {
    __shared__ float sMin[BLOCK_SIZE];
    __shared__ float sMax[BLOCK_SIZE];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    sMin[tid] = (idx < n) ? input[idx] : FLT_MAX;
    sMax[tid] = (idx < n) ? input[idx] : -FLT_MAX;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sMin[tid] = fminf(sMin[tid], sMin[tid + stride]);
            sMax[tid] = fmaxf(sMax[tid], sMax[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        blockMin[blockIdx.x] = sMin[0];
        blockMax[blockIdx.x] = sMax[0];
    }
}

// -------------------------------------------------------------
// Kernel 2: normalizacion Min-Max: y = (x - min) / (max - min)
// -------------------------------------------------------------
__global__ void normalizeMinMax(float *data, int n, float minVal,
                                 float maxVal) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float range = (maxVal - minVal);
        data[idx] = (range > 1e-9f) ? (data[idx] - minVal) / range : 0.0f;
    }
}

// -------------------------------------------------------------
// Reduccion final en host de los minimos/maximos por bloque
// -------------------------------------------------------------
static void finalReduce(const float *blockMin, const float *blockMax,
                         int numBlocks, float *outMin, float *outMax) {
    float minV = FLT_MAX, maxV = -FLT_MAX;
    for (int i = 0; i < numBlocks; i++) {
        if (blockMin[i] < minV) minV = blockMin[i];
        if (blockMax[i] > maxV) maxV = blockMax[i];
    }
    *outMin = minV;
    *outMax = maxV;
}

int main(int argc, char **argv) {
    int n = (argc > 1) ? atoi(argv[1]) : 1000000;

    size_t bytes = n * sizeof(float);
    float *h_data = (float *)malloc(bytes);

    srand(42);
    for (int i = 0; i < n; i++) {
        h_data[i] = (float)(rand() % 100000) / 97.0f;
    }

    float *d_data;
    cudaMalloc(&d_data, bytes);
    cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);

    int numBlocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float *d_blockMin, *d_blockMax;
    cudaMalloc(&d_blockMin, numBlocks * sizeof(float));
    cudaMalloc(&d_blockMax, numBlocks * sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    reduceMinMax<<<numBlocks, BLOCK_SIZE>>>(d_data, d_blockMin, d_blockMax, n);

    float *h_blockMin = (float *)malloc(numBlocks * sizeof(float));
    float *h_blockMax = (float *)malloc(numBlocks * sizeof(float));
    cudaMemcpy(h_blockMin, d_blockMin, numBlocks * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_blockMax, d_blockMax, numBlocks * sizeof(float), cudaMemcpyDeviceToHost);

    float minVal, maxVal;
    finalReduce(h_blockMin, h_blockMax, numBlocks, &minVal, &maxVal);

    normalizeMinMax<<<numBlocks, BLOCK_SIZE>>>(d_data, n, minVal, maxVal);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost);

    printf("Normalizacion GPU (CUDA) completada.\n");
    printf("Elementos procesados: %d\n", n);
    printf("Min original: %.4f | Max original: %.4f\n", minVal, maxVal);
    printf("Primeros 5 valores normalizados: ");
    for (int i = 0; i < 5 && i < n; i++) printf("%.4f ", h_data[i]);
    printf("\nTiempo GPU (kernels): %.4f ms\n", ms);

    cudaFree(d_data);
    cudaFree(d_blockMin);
    cudaFree(d_blockMax);
    free(h_data);
    free(h_blockMin);
    free(h_blockMax);
    return 0;
}
