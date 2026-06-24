use std::time::Instant;

pub fn estimate_memory_bytes(parameters: u64, bytes_per_value: u64) -> u64 {
    let weights = parameters * bytes_per_value;
    let gradients = parameters * bytes_per_value;
    let optimizer = parameters * 8;
    weights + gradients + optimizer
}

pub fn matmul_benchmark(matrix_size: usize) -> (f64, f64) {
    let n = matrix_size;
    let mut a = vec![0.0_f32; n * n];
    let mut b = vec![0.0_f32; n * n];
    let mut c = vec![0.0_f32; n * n];

    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = ((i + j) % 13) as f32;
            b[i * n + j] = ((i * j + 1) % 17) as f32;
        }
    }

    let start = Instant::now();
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            for j in 0..n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let operations = 2.0 * (n as f64).powi(3);
    let gflops = operations / ((elapsed_ms / 1000.0) * 1e9);
    (elapsed_ms, gflops)
}
