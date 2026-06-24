use std::env;

use hoprlab_native::matmul_benchmark;

fn main() {
    let matrix_size = env::args()
        .nth(1)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(512);

    let (elapsed_ms, gflops) = matmul_benchmark(matrix_size);
    let memory_touched_mb = (3.0 * matrix_size as f64 * matrix_size as f64 * 4.0) / 1024.0 / 1024.0;

    println!(
        "{{\"backend\":\"rust\",\"matrix_size\":{},\"elapsed_ms\":{:.4},\"gflops\":{:.6},\"memory_touched_mb\":{:.4}}}",
        matrix_size, elapsed_ms, gflops, memory_touched_mb
    );
}
