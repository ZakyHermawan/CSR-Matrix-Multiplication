#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <riscv_vector.h>

// =========================================================
// FUNCTION PROTOTYPE
// =========================================================
void sparse__multiply(
    int rows,
    int cols,
    const double* A,
    const double* x,
    int* out_nnz,
    double* values,
    int* col_indices,
    int* row_ptrs,
    double* y
);

// Vectorized implementation of sparse matmul in CSR format
void sparse_multiply_vectorized(
    int rows, int cols, const double* A, const double* x,
    int* out_nnz, double* values, int* col_indices, int* row_ptrs,
    double* y
) {
    int nnz = 0;

    // Convert dense matrix to CSR format
    for (int i = 0; i < rows; ++i) {
        row_ptrs[i] = nnz;
        for (int j = 0; j < cols; ++j) {
            double val = A[i * cols + j];
            if (val != 0.0) {
                values[nnz] = val;
                col_indices[nnz] = j;
                nnz++;
            }
        }
    }
    row_ptrs[rows] = nnz;
    *out_nnz = nnz;

    // Compute Sparse Matrix-Vector Multiplication (y = A * x) using vector intrinsics.
    for (int i = 0; i < rows; ++i) {
        int row_start = row_ptrs[i];
        int row_end   = row_ptrs[i + 1];
        int n = row_end - row_start;

        int k = row_start;

        // Initialize the accumulator vector to 0.0
        size_t vlmax = __riscv_vsetvlmax_e64m1();
        vfloat64m1_t v_sum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        while (n > 0) {
            // Set active vector length for this batch (handling up to 'n' elements).
            size_t vl = __riscv_vsetvl_e64m1(n);

            // Load non-zero values
            vfloat64m1_t v_val = __riscv_vle64_v_f64m1(&values[k], vl);

            // Load column indices (32-bit)
            vint32mf2_t v_idx = __riscv_vle32_v_i32mf2(&col_indices[k], vl);
            
            // Manual address scaling to get byte offsets.
            // Without this, vloxei32 would read misaligned/incorrect data from the x vector.
            vuint32mf2_t v_idx_u = __riscv_vreinterpret_v_i32mf2_u32mf2(v_idx);
            vuint32mf2_t v_offsets = __riscv_vmul_vx_u32mf2(v_idx_u, sizeof(double), vl);

            // Indexed Load using byte offsets
            vfloat64m1_t v_x = __riscv_vloxei32_v_f64m1(x, v_offsets, vl);

            // Multiply and Accumulate
            v_sum = __riscv_vfmacc_vv_f64m1_tu(v_sum, v_val, v_x, vl);

            // Advance the data index and decrease the remaining element count
            // by the exact number of elements processed in this iteration.
            k += vl;
            n -= vl;
        }

        // Horizontal reduction: sum elements in v_sum
        // Ensure the active VL covers the full accumulator.
        __riscv_vsetvl_e64m1(vlmax);
        // Start with a scalar register initialized to 0.0
        vfloat64m1_t v_scalar = __riscv_vfmv_s_f_f64m1(0.0, 1);
        vfloat64m1_t v_res = __riscv_vfredusum_vs_f64m1_f64m1(v_sum, v_scalar, vlmax);
        
        // Extract the scalar sum from the 0th element of the vector register and store it.
        y[i] = __riscv_vfmv_f_s_f64m1_f64(v_res);
    }
}

// =========================================================
// TEST HARNESS
// =========================================================
int main(void) {
    srand(time(NULL));
    
    const int num_iterations = 100;
    int passed_count = 0;

    for (int iter = 0; iter < num_iterations; ++iter) {
        int rows = rand() % 41 + 5;
        int cols = rand() % 41 + 5;
        double density = 0.05 + (rand() / (double) RAND_MAX) * 0.35;
        
        size_t mat_sz = (size_t) rows * cols;

        double* A = calloc(mat_sz, sizeof(double));
        for (size_t i = 0; i < mat_sz; ++i) {
            if (((double) rand() / RAND_MAX) < density) {
                A[i] = ((double) rand() / RAND_MAX) * 20.0 - 10.0;
            }
        }

        double* values = malloc(mat_sz * sizeof(double));
        int* col_indices = malloc(mat_sz * sizeof(int));
        int* row_ptrs = malloc((rows + 1) * sizeof(int));
        double* x = malloc(cols * sizeof(double));
        double* y_user = malloc(rows * sizeof(double));
        double* y_ref = calloc(rows, sizeof(double));
        int out_nnz = 0;

        for (int i = 0; i < cols; ++i) {
            x[i] = ((double) rand() / RAND_MAX) * 20.0 - 10.0;
        }

        for (int i = 0; i < rows; ++i) {
            double sum = 0.0;
            for (int j = 0; j < cols; ++j) {
                sum += A[i * cols + j] * x[j];
            }
            y_ref[i] = sum;
        }

        sparse_multiply_vectorized(rows, cols, A, x, &out_nnz, values, col_indices, row_ptrs, y_user);

        double max_err = 0.0;
        int passed = 1;
        for (int i = 0; i < rows; ++i) {
            double diff = fabs(y_user[i] - y_ref[i]);
            double tol = 1e-7 + 1e-7 * fabs(y_ref[i]); // Mixed absolute/relative tolerance
            if (diff > tol) {
                max_err = fmax(max_err, diff);
                passed = 0;
            }
        }

        if (passed) {
            passed_count++;
        }

        printf(
            "Iter %2d [%3dx%3d, density=%.2f, nnz=%4d]: %s (Max error: %.2e)\n",
            iter, rows, cols, density, out_nnz, passed ? "PASS" : "FAIL", max_err
        );

        free(A);
        free(values);
        free(col_indices);
        free(row_ptrs);
        free(x);
        free(y_user);
        free(y_ref);
    }

    printf(
        "\n%s (%d/%d iterations passed)\n",
        passed_count == num_iterations ? "All tests passed!" : "Some tests failed.",
        passed_count, num_iterations
    );
           
    return passed_count == num_iterations ? 0 : 1;
}
