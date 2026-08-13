/*
 * normalize_omp.c
 * ------------------------------------------------------------------
 * Equivalente funcional en CPU (OpenMP) del kernel CUDA de
 * normalizacion Min-Max (normalize_cuda.cu). Se usa para verificar
 * localmente la logica del algoritmo cuando no hay GPU disponible,
 * y para comparar tiempos CPU-paralelo vs CPU-secuencial.
 *
 * Compilacion:
 *     gcc -fopenmp -O2 -o normalize_omp normalize_omp.c -lm
 *
 * Uso:
 *     ./normalize_omp <tamano_array> <num_hilos>
 * ------------------------------------------------------------------
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <omp.h>

static void normalizeSequential(float *data, int n) {
    float minV = FLT_MAX, maxV = -FLT_MAX;
    for (int i = 0; i < n; i++) {
        if (data[i] < minV) minV = data[i];
        if (data[i] > maxV) maxV = data[i];
    }
    float range = maxV - minV;
    for (int i = 0; i < n; i++) {
        data[i] = (range > 1e-9f) ? (data[i] - minV) / range : 0.0f;
    }
}

static void normalizeParallelOMP(float *data, int n, int numThreads) {
    float minV = FLT_MAX, maxV = -FLT_MAX;

    #pragma omp parallel for num_threads(numThreads) reduction(min:minV) reduction(max:maxV)
    for (int i = 0; i < n; i++) {
        if (data[i] < minV) minV = data[i];
        if (data[i] > maxV) maxV = data[i];
    }

    float range = maxV - minV;

    #pragma omp parallel for num_threads(numThreads)
    for (int i = 0; i < n; i++) {
        data[i] = (range > 1e-9f) ? (data[i] - minV) / range : 0.0f;
    }
}

int main(int argc, char **argv) {
    int n = (argc > 1) ? atoi(argv[1]) : 5000000;
    int numThreads = (argc > 2) ? atoi(argv[2]) : omp_get_max_threads();

    float *dataSeq = (float *)malloc(n * sizeof(float));
    float *dataPar = (float *)malloc(n * sizeof(float));

    srand(42);
    for (int i = 0; i < n; i++) {
        float v = (float)(rand() % 100000) / 97.0f;
        dataSeq[i] = v;
        dataPar[i] = v;
    }

    printf("=== Preprocesamiento tipo GPU (equivalente OpenMP) ===\n");
    printf("Elementos: %d | Hilos usados en version paralela: %d\n\n", n, numThreads);

    double t0 = omp_get_wtime();
    normalizeSequential(dataSeq, n);
    double t1 = omp_get_wtime();
    double seqTime = (t1 - t0) * 1000.0;

    double t2 = omp_get_wtime();
    normalizeParallelOMP(dataPar, n, numThreads);
    double t3 = omp_get_wtime();
    double parTime = (t3 - t2) * 1000.0;

    printf("Tiempo secuencial : %.4f ms\n", seqTime);
    printf("Tiempo paralelo   : %.4f ms\n", parTime);
    printf("Speedup (Seq/Par) : %.2fx\n\n", seqTime / parTime);

    printf("Primeros 5 valores normalizados (secuencial): ");
    for (int i = 0; i < 5; i++) printf("%.4f ", dataSeq[i]);
    printf("\nPrimeros 5 valores normalizados (paralelo)  : ");
    for (int i = 0; i < 5; i++) printf("%.4f ", dataPar[i]);
    printf("\n");

    // Verificacion de equivalencia numerica con el algoritmo CUDA
    int mismatches = 0;
    for (int i = 0; i < n; i++) {
        if (fabsf(dataSeq[i] - dataPar[i]) > 1e-5f) mismatches++;
    }
    printf("\nVerificacion de equivalencia numerica: %d discrepancias / %d elementos\n",
           mismatches, n);
    printf("Estado: %s\n", (mismatches == 0) ? "OK - resultados identicos" : "FALLO");

    free(dataSeq);
    free(dataPar);
    return 0;
}
