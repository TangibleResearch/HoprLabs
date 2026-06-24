#define _POSIX_C_SOURCE 199309L

#include "matmul.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double elapsed_ms(struct timespec start, struct timespec end) {
    return (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1000000.0;
}

double hoprlab_matmul_benchmark(int n, double *gflops) {
    size_t cells = (size_t)n * (size_t)n;
    float *a = (float *)malloc(cells * sizeof(float));
    float *b = (float *)malloc(cells * sizeof(float));
    float *c = (float *)calloc(cells, sizeof(float));
    if (a == NULL || b == NULL || c == NULL) {
        free(a);
        free(b);
        free(c);
        *gflops = 0.0;
        return -1.0;
    }

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            a[i * n + j] = (float)((i + j) % 13);
            b[i * n + j] = (float)((i * j + 1) % 17);
        }
    }

    struct timespec start;
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            float aik = a[i * n + k];
            for (int j = 0; j < n; j++) {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &end);

    double ms = elapsed_ms(start, end);
    double operations = 2.0 * (double)n * (double)n * (double)n;
    *gflops = operations / ((ms / 1000.0) * 1e9);

    free(a);
    free(b);
    free(c);
    return ms;
}

int main(int argc, char **argv) {
    int n = 512;
    if (argc > 1) {
        n = atoi(argv[1]);
    }
    if (n <= 0) {
        fprintf(stderr, "matrix size must be positive\n");
        return 2;
    }

    double gflops = 0.0;
    double ms = hoprlab_matmul_benchmark(n, &gflops);
    if (ms < 0.0) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    double memory_touched_mb = (3.0 * (double)n * (double)n * 4.0) / 1024.0 / 1024.0;
    printf(
        "{\"backend\":\"c\",\"matrix_size\":%d,\"elapsed_ms\":%.4f,\"gflops\":%.6f,\"memory_touched_mb\":%.4f}\n",
        n,
        ms,
        gflops,
        memory_touched_mb
    );
    return 0;
}
