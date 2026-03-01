use std::env;
use std::path::Path;
use std::process::Command;

fn main() {
    // Metal shader compilation (macOS only)
    #[cfg(target_os = "macos")]
    {
        if env::var("CARGO_FEATURE_METAL").is_ok() {
            compile_metal_shader();
        }
    }

    // CUDA shader compilation
    if env::var("CARGO_FEATURE_CUDA").is_ok() {
        compile_cuda_shader();
    }
}

#[cfg(target_os = "macos")]
fn compile_metal_shader() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let shader_src = "src/shaders/vanity.metal";

    println!("cargo:rerun-if-changed={}", shader_src);

    // Compile .metal -> .air
    let air_path = format!("{}/vanity.air", out_dir);
    let status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-c", shader_src, "-o", &air_path])
        .status()
        .expect("Failed to run xcrun metal compiler. Is Xcode installed?");
    assert!(status.success(), "Metal shader compilation failed");

    // Link .air -> .metallib
    let lib_path = format!("{}/vanity.metallib", out_dir);
    let status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib", &air_path, "-o", &lib_path])
        .status()
        .expect("Failed to run xcrun metallib linker");
    assert!(status.success(), "Metal library linking failed");

    assert!(
        Path::new(&lib_path).exists(),
        "metallib not found at {}",
        lib_path
    );
}

fn compile_cuda_shader() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let shader_src = "src/shaders/vanity.cu";

    println!("cargo:rerun-if-changed={}", shader_src);

    // Default to compute_70 (Volta/V100) — forward-compatible with all newer GPUs.
    // The CUDA driver JIT-compiles PTX to native code at load time.
    // Override with CUDA_ARCH env var to target a specific architecture.
    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "compute_70".to_string());

    let ptx_path = format!("{}/vanity.ptx", out_dir);

    let status = Command::new("nvcc")
        .args([
            "-ptx",
            shader_src,
            "-o",
            &ptx_path,
            "-O3",
            &format!("--gpu-architecture={}", cuda_arch),
            "--restrict",
        ])
        .status()
        .expect("Failed to run nvcc. Is CUDA toolkit installed?");
    assert!(status.success(), "CUDA shader compilation failed");

    assert!(
        Path::new(&ptx_path).exists(),
        "PTX not found at {}",
        ptx_path
    );
}
