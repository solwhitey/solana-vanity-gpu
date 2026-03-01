use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use ed25519_dalek::SigningKey;
use rand::rngs::OsRng;
use rand::RngCore;

use super::{
    build_prefix_configs, format_eta, save_keypair, verify_and_extract, GePrecomp, KernelParams,
    PrefixConfig, VanityResult,
};
use crate::fe_arith;
use crate::precomp_data;

const PTX_SRC: &str = include_str!(concat!(env!("OUT_DIR"), "/vanity.ptx"));

// ---------------------------------------------------------------------------
// Shared data prepared once on the CPU, then uploaded to each GPU
// ---------------------------------------------------------------------------

struct SharedHostData {
    prefix_configs: Vec<PrefixConfig>,
    precomp_bytes: Vec<u8>,
    bi_bytes: Vec<u8>,
    suffix_host: Vec<u8>,
    prefix_buf_size: usize,
}

fn prepare_shared_data(
    prefixes: &[String],
    suffix: &str,
    no_filter: bool,
    compute_byte_range: &impl Fn(&str) -> Option<([u8; 32], [u8; 32], usize)>,
) -> SharedHostData {
    // Prefix configs
    let prefix_configs = build_prefix_configs(prefixes, no_filter, compute_byte_range);

    for pc in &prefix_configs {
        if pc.reject_len > 0 {
            eprintln!(
                "Byte-range pre-filter for \"{}\": {} bytes, min={:02x}{:02x}{:02x}{:02x}.. max={:02x}{:02x}{:02x}{:02x}..",
                pc.prefix, pc.reject_len,
                pc.reject_min[0], pc.reject_min[1], pc.reject_min[2], pc.reject_min[3],
                pc.reject_max[0], pc.reject_max[1], pc.reject_max[2], pc.reject_max[3]
            );
        }
    }

    // Precomp table
    let precomp_start = Instant::now();
    let precomp_local = fe_arith::generate_6bit_precomp_table();
    let precomp_gpu: Vec<GePrecomp> = precomp_local
        .iter()
        .map(|p| fe_arith::to_gpu_precomp(p))
        .collect();
    assert_eq!(precomp_gpu.len(), 704);
    eprintln!(
        "6-bit precomp table generated: {} entries ({} bytes) in {:.1}ms",
        precomp_gpu.len(),
        precomp_gpu.len() * mem::size_of::<GePrecomp>(),
        precomp_start.elapsed().as_secs_f64() * 1000.0
    );
    let precomp_bytes: Vec<u8> = unsafe {
        std::slice::from_raw_parts(
            precomp_gpu.as_ptr() as *const u8,
            precomp_gpu.len() * mem::size_of::<GePrecomp>(),
        )
        .to_vec()
    };

    // Bi table
    let bi_bytes: Vec<u8> = unsafe {
        std::slice::from_raw_parts(
            precomp_data::BI.as_ptr() as *const u8,
            precomp_data::BI.len() * mem::size_of::<GePrecomp>(),
        )
        .to_vec()
    };

    // Suffix
    let mut suffix_host = suffix.as_bytes().to_vec();
    suffix_host.push(0);

    // Prefix buffer size
    let max_prefix_len = prefixes.iter().map(|p| p.len()).max().unwrap_or(0);
    let prefix_buf_size = std::cmp::max(max_prefix_len + 1, 45);

    SharedHostData {
        prefix_configs,
        precomp_bytes,
        bi_bytes,
        suffix_host,
        prefix_buf_size,
    }
}

// ---------------------------------------------------------------------------
// Helper: kernel params to bytes
// ---------------------------------------------------------------------------

fn params_to_bytes(params: &KernelParams) -> Vec<u8> {
    unsafe {
        std::slice::from_raw_parts(
            params as *const KernelParams as *const u8,
            mem::size_of::<KernelParams>(),
        )
        .to_vec()
    }
}

// ---------------------------------------------------------------------------
// Single-GPU setup: init context, load module, allocate buffers
// ---------------------------------------------------------------------------

struct GpuState {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    seed_bufs: [CudaSlice<u8>; 2],
    prefix_buf: CudaSlice<u8>,
    suffix_buf: CudaSlice<u8>,
    result_bufs: [CudaSlice<u8>; 2],
    params_buf: CudaSlice<u8>,
    base_table_buf: CudaSlice<u8>,
    bi_table_buf: CudaSlice<u8>,
    reject_min_buf: CudaSlice<u8>,
    reject_max_buf: CudaSlice<u8>,
    debug_pubkeys_buf: CudaSlice<u8>,
    launch_cfg: LaunchConfig,
    total_threads: u64,
    seed_byte_len: usize,
    result_byte_len: usize,
    result_count: usize,
}

fn init_gpu(
    device_id: usize,
    num_blocks: u64,
    shared: &SharedHostData,
    attempts_per_thread: u32,
    suffix: &str,
) -> GpuState {
    let ctx = CudaContext::new(device_id)
        .unwrap_or_else(|e| panic!("Failed to create CUDA context for GPU {}: {:?}", device_id, e));
    let device_name = ctx.name().unwrap_or_else(|_| "Unknown".to_string());
    eprintln!("  GPU {}: {}", device_id, device_name);

    let stream = ctx.default_stream();

    let module = ctx
        .load_module(Ptx::from_src(PTX_SRC))
        .expect("Failed to load CUDA PTX module");
    let kernel = module
        .load_function("vanity_search")
        .expect("Kernel function 'vanity_search' not found in PTX");

    let block_size: u32 = 256;
    let total_threads = block_size as u64 * num_blocks;
    let seed_byte_len = 32 * total_threads as usize;
    let result_count = total_threads as usize;
    let result_byte_len = result_count * mem::size_of::<VanityResult>();

    // Allocate buffers
    let seed_bufs = [
        stream.alloc_zeros::<u8>(seed_byte_len).unwrap(),
        stream.alloc_zeros::<u8>(seed_byte_len).unwrap(),
    ];

    let first_prefix = if shared.prefix_configs.is_empty() {
        ""
    } else {
        &shared.prefix_configs[0].prefix
    };
    let mut prefix_host = vec![0u8; shared.prefix_buf_size];
    prefix_host[..first_prefix.len()].copy_from_slice(first_prefix.as_bytes());
    let prefix_buf = stream.clone_htod(&prefix_host).unwrap();
    let suffix_buf = stream.clone_htod(&shared.suffix_host).unwrap();

    let result_bufs = [
        stream.alloc_zeros::<u8>(result_byte_len).unwrap(),
        stream.alloc_zeros::<u8>(result_byte_len).unwrap(),
    ];

    let params = KernelParams {
        prefix_len: shared.prefix_configs[0].prefix.len() as u32,
        suffix_len: suffix.len() as u32,
        attempts_per_thread,
        profile_mode: 0,
        reject_len: shared.prefix_configs[0].reject_len,
    };
    let params_buf = stream.clone_htod(&params_to_bytes(&params)).unwrap();
    let base_table_buf = stream.clone_htod(&shared.precomp_bytes).unwrap();
    let bi_table_buf = stream.clone_htod(&shared.bi_bytes).unwrap();
    let reject_min_buf = stream.clone_htod(&shared.prefix_configs[0].reject_min).unwrap();
    let reject_max_buf = stream.clone_htod(&shared.prefix_configs[0].reject_max).unwrap();
    let debug_pubkeys_len = total_threads as usize * 32;
    let debug_pubkeys_buf = stream.alloc_zeros::<u8>(debug_pubkeys_len).unwrap();

    let launch_cfg = LaunchConfig {
        grid_dim: (num_blocks as u32, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    GpuState {
        stream,
        kernel,
        seed_bufs,
        prefix_buf,
        suffix_buf,
        result_bufs,
        params_buf,
        base_table_buf,
        bi_table_buf,
        reject_min_buf,
        reject_max_buf,
        debug_pubkeys_buf,
        launch_cfg,
        total_threads,
        seed_byte_len,
        result_byte_len,
        result_count,
    }
}

// ---------------------------------------------------------------------------
// Helper functions operating on GpuState
// ---------------------------------------------------------------------------

fn launch_kernel(gpu: &GpuState) {
    launch_kernel_bufs(
        &gpu.stream, &gpu.kernel,
        &gpu.seed_bufs[0], &gpu.prefix_buf, &gpu.suffix_buf,
        &gpu.result_bufs[0], &gpu.params_buf, &gpu.base_table_buf,
        &gpu.bi_table_buf, &gpu.reject_min_buf, &gpu.reject_max_buf,
        &gpu.debug_pubkeys_buf, gpu.launch_cfg,
    );
}

fn launch_kernel_idx(gpu: &GpuState, seed_idx: usize, result_idx: usize) {
    launch_kernel_bufs(
        &gpu.stream, &gpu.kernel,
        &gpu.seed_bufs[seed_idx], &gpu.prefix_buf, &gpu.suffix_buf,
        &gpu.result_bufs[result_idx], &gpu.params_buf, &gpu.base_table_buf,
        &gpu.bi_table_buf, &gpu.reject_min_buf, &gpu.reject_max_buf,
        &gpu.debug_pubkeys_buf, gpu.launch_cfg,
    );
}

fn launch_kernel_bufs(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    seed_buf: &CudaSlice<u8>,
    prefix_buf: &CudaSlice<u8>,
    suffix_buf: &CudaSlice<u8>,
    result_buf: &CudaSlice<u8>,
    params_buf: &CudaSlice<u8>,
    base_table_buf: &CudaSlice<u8>,
    bi_table_buf: &CudaSlice<u8>,
    reject_min_buf: &CudaSlice<u8>,
    reject_max_buf: &CudaSlice<u8>,
    debug_pubkeys_buf: &CudaSlice<u8>,
    cfg: LaunchConfig,
) {
    let mut builder = stream.launch_builder(kernel);
    builder.arg(seed_buf);
    builder.arg(prefix_buf);
    builder.arg(suffix_buf);
    builder.arg(result_buf);
    builder.arg(params_buf);
    builder.arg(base_table_buf);
    builder.arg(bi_table_buf);
    builder.arg(reject_min_buf);
    builder.arg(reject_max_buf);
    builder.arg(debug_pubkeys_buf);
    unsafe { builder.launch(cfg) }.expect("CUDA kernel launch failed");
}

fn seed_buffer(stream: &Arc<CudaStream>, buf: &mut CudaSlice<u8>, len: usize) {
    let mut host_data = vec![0u8; len];
    OsRng.fill_bytes(&mut host_data);
    stream.memcpy_htod(&host_data, buf).unwrap();
}

fn update_params_buf(stream: &Arc<CudaStream>, params_buf: &mut CudaSlice<u8>, params: &KernelParams) {
    stream.memcpy_htod(&params_to_bytes(params), params_buf).unwrap();
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

pub fn run_gpu_search(
    prefixes: &[String],
    suffix: &str,
    difficulty: f64,
    num_blocks: u64,
    attempts_per_thread: u32,
    no_filter: bool,
    profile: bool,
    verify_rate: bool,
    gpu_duty: Option<u32>,
    compute_byte_range: impl Fn(&str) -> Option<([u8; 32], [u8; 32], usize)>,
) {
    // Detect GPUs
    let num_gpus = CudaContext::device_count().unwrap_or(0) as usize;
    if num_gpus == 0 {
        eprintln!("Error: no CUDA GPUs found");
        std::process::exit(1);
    }
    eprintln!("Found {} CUDA GPU(s)", num_gpus);

    // Prepare shared data (precomp table, prefix configs, etc.)
    let shared = prepare_shared_data(prefixes, suffix, no_filter, &compute_byte_range);

    let block_size: u32 = 256;
    let total_threads_per_gpu = block_size as u64 * num_blocks;
    let keys_per_dispatch = total_threads_per_gpu * attempts_per_thread as u64;

    eprintln!(
        "GPU config: {} blocks x {} threads = {} threads/GPU, {} attempts/thread",
        num_blocks, block_size, total_threads_per_gpu, attempts_per_thread
    );
    eprintln!(
        "Keys per dispatch per GPU: {} | Total across {} GPU(s): {}",
        keys_per_dispatch, num_gpus, keys_per_dispatch * num_gpus as u64
    );

    // -----------------------------------------------------------------------
    // Profiling mode (single GPU only)
    // -----------------------------------------------------------------------

    if profile {
        eprintln!("\nInitializing GPU 0 for profiling...");
        let mut gpu = init_gpu(0, num_blocks, &shared, attempts_per_thread, suffix);

        eprintln!("Profiling GPU stages...\n");

        let stage_names = [
            "0: noop (baseline)",
            "1: SHA-512 only",
            "2: + scalarmult",
            "3: + tobytes (fe_invert)",
            "4: + Base58 encode",
            "0: full pipeline (match check)",
        ];
        let stage_modes: [u32; 6] = [1, 1, 2, 3, 4, 0];
        let mut stage_times = vec![0.0f64; 6];

        seed_buffer(&gpu.stream, &mut gpu.seed_bufs[0], gpu.seed_byte_len);

        for (idx, &mode) in stage_modes.iter().enumerate() {
            let prof_params = KernelParams {
                prefix_len: shared.prefix_configs[0].prefix.len() as u32,
                suffix_len: suffix.len() as u32,
                attempts_per_thread,
                profile_mode: mode,
                reject_len: 0,
            };
            update_params_buf(&gpu.stream, &mut gpu.params_buf, &prof_params);
            seed_buffer(&gpu.stream, &mut gpu.seed_bufs[0], gpu.seed_byte_len);

            // Warmup
            launch_kernel(&gpu);
            gpu.stream.synchronize().unwrap();

            seed_buffer(&gpu.stream, &mut gpu.seed_bufs[0], gpu.seed_byte_len);

            // Timed
            let t0 = Instant::now();
            launch_kernel(&gpu);
            gpu.stream.synchronize().unwrap();
            let elapsed = t0.elapsed().as_secs_f64();

            stage_times[idx] = elapsed;
            let keys = gpu.total_threads as f64 * attempts_per_thread as f64;
            eprintln!(
                "  {:35} {:7.1}ms  ({:.2}M keys/sec)",
                stage_names[idx],
                elapsed * 1000.0,
                keys / elapsed / 1_000_000.0
            );
        }

        eprintln!("\n--- Cost breakdown (by subtraction) ---");
        let labels = [
            "SHA-512",
            "scalarmult (ge_scalarmult_base)",
            "tobytes (fe_invert)",
            "Base58 encode",
            "prefix/suffix check",
        ];
        for i in 0..5 {
            let delta = stage_times[i + 1] - stage_times[i];
            let pct = delta / stage_times[5] * 100.0;
            eprintln!(
                "  {:35} {:7.1}ms  ({:5.1}%)",
                labels[i],
                delta * 1000.0,
                pct
            );
        }
        eprintln!(
            "  {:35} {:7.1}ms  (100.0%)",
            "TOTAL (full pipeline)",
            stage_times[5] * 1000.0
        );
        eprintln!();
        std::process::exit(0);
    }

    // -----------------------------------------------------------------------
    // Verify-rate mode (single GPU only)
    // -----------------------------------------------------------------------

    if verify_rate {
        eprintln!("\nInitializing GPU 0 for verification...");
        let mut gpu = init_gpu(0, num_blocks, &shared, attempts_per_thread, suffix);

        eprintln!(
            "Verify-rate mode: dispatching {} threads x 1 attempt...",
            gpu.total_threads
        );

        let verify_params = KernelParams {
            prefix_len: shared.prefix_configs[0].prefix.len() as u32,
            suffix_len: suffix.len() as u32,
            attempts_per_thread: 1,
            profile_mode: 5,
            reject_len: 0,
        };
        update_params_buf(&gpu.stream, &mut gpu.params_buf, &verify_params);

        let mut seeds_host = vec![0u8; gpu.seed_byte_len];
        OsRng.fill_bytes(&mut seeds_host);
        gpu.stream.memcpy_htod(&seeds_host, &mut gpu.seed_bufs[0]).unwrap();

        let debug_pubkeys_len = gpu.total_threads as usize * 32;
        let zeros = vec![0u8; debug_pubkeys_len];
        gpu.stream.memcpy_htod(&zeros, &mut gpu.debug_pubkeys_buf).unwrap();

        launch_kernel(&gpu);
        gpu.stream.synchronize().unwrap();

        let gpu_pubkeys = gpu.stream.clone_dtoh(&gpu.debug_pubkeys_buf).unwrap();

        let mut correct = 0u64;
        let mut wrong = 0u64;
        let mut first_wrong: Option<usize> = None;
        let check_count = gpu.total_threads as usize;

        for t in 0..check_count {
            let seed: [u8; 32] = seeds_host[t * 32..(t + 1) * 32].try_into().unwrap();
            let gpu_pubkey = &gpu_pubkeys[t * 32..(t + 1) * 32];

            let signing_key = SigningKey::from_bytes(&seed);
            let cpu_pubkey = signing_key.verifying_key();
            let cpu_bytes = cpu_pubkey.as_bytes();

            if gpu_pubkey == cpu_bytes {
                correct += 1;
            } else {
                wrong += 1;
                if first_wrong.is_none() {
                    first_wrong = Some(t);
                    eprintln!("\nFirst mismatch at thread {}:", t);
                    eprintln!(
                        "  Seed:       {:02x}{:02x}{:02x}{:02x}...",
                        seed[0], seed[1], seed[2], seed[3]
                    );
                    eprintln!(
                        "  GPU pubkey: {:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}...",
                        gpu_pubkey[0], gpu_pubkey[1], gpu_pubkey[2], gpu_pubkey[3],
                        gpu_pubkey[4], gpu_pubkey[5], gpu_pubkey[6], gpu_pubkey[7]
                    );
                    eprintln!(
                        "  CPU pubkey: {:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}...",
                        cpu_bytes[0], cpu_bytes[1], cpu_bytes[2], cpu_bytes[3],
                        cpu_bytes[4], cpu_bytes[5], cpu_bytes[6], cpu_bytes[7]
                    );
                    let gpu_b58 = bs58::encode(gpu_pubkey).into_string();
                    let cpu_b58 = bs58::encode(cpu_bytes).into_string();
                    eprintln!("  GPU Base58: {}", gpu_b58);
                    eprintln!("  CPU Base58: {}", cpu_b58);
                }
            }
        }

        let pct = correct as f64 / check_count as f64 * 100.0;
        eprintln!(
            "\nVerification results: {}/{} correct ({:.2}%), {} wrong",
            correct, check_count, pct, wrong
        );

        if wrong > 0 {
            let mut shown = 0;
            for t in 0..check_count {
                if shown >= 5 {
                    break;
                }
                let seed: [u8; 32] = seeds_host[t * 32..(t + 1) * 32].try_into().unwrap();
                let gpu_pubkey = &gpu_pubkeys[t * 32..(t + 1) * 32];
                let signing_key = SigningKey::from_bytes(&seed);
                let cpu_pubkey = signing_key.verifying_key();
                if gpu_pubkey != cpu_pubkey.as_bytes() {
                    let gpu_b58 = bs58::encode(gpu_pubkey).into_string();
                    let cpu_b58 = bs58::encode(cpu_pubkey.as_bytes()).into_string();
                    eprintln!(
                        "  Thread {}: GPU={} CPU={}",
                        t,
                        &gpu_b58[..8],
                        &cpu_b58[..8]
                    );
                    shown += 1;
                }
            }
        }

        std::process::exit(0);
    }

    // -----------------------------------------------------------------------
    // Main search loop — one thread per GPU
    // -----------------------------------------------------------------------

    let found = Arc::new(AtomicBool::new(false));
    let total_attempts = Arc::new(AtomicU64::new(0));
    let start_time = Instant::now();

    eprintln!("\nInitializing {} GPU(s)...", num_gpus);

    // Duty cycle
    let adaptive_duty = gpu_duty.is_none();
    let initial_duty: f64 = match gpu_duty {
        Some(d) => d.clamp(1, 100) as f64,
        None => 100.0,
    };
    if adaptive_duty {
        eprintln!("GPU duty cycle: adaptive (auto-adjusts to prevent thermal throttling)");
    } else if initial_duty < 100.0 {
        eprintln!("GPU duty cycle: fixed at {:.0}%", initial_duty);
    }

    eprintln!("Starting search...\n");

    let prefixes_owned: Vec<String> = prefixes.to_vec();
    let suffix_owned: String = suffix.to_string();

    std::thread::scope(|s| {
        let found = &found;
        let total_attempts = &total_attempts;
        let shared = &shared;
        let prefixes = &prefixes_owned;
        let suffix = suffix_owned.as_str();

        // Progress reporter thread
        s.spawn(|| {
            let mut prev_total: u64 = 0;
            let mut prev_time = start_time;
            while !found.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let total = total_attempts.load(Ordering::Relaxed);
                let now = Instant::now();
                let elapsed = start_time.elapsed().as_secs_f64();
                if elapsed > 0.5 {
                    let avg_rate = total as f64 / elapsed;
                    let dt = now.duration_since(prev_time).as_secs_f64();
                    let live_rate = if dt > 0.1 {
                        (total - prev_total) as f64 / dt
                    } else {
                        avg_rate
                    };
                    let expected_seconds = difficulty / avg_rate;
                    let progress_pct = (total as f64 / difficulty * 100.0).min(999.0);
                    eprint!(
                        "\r{:.1}% | {:.1}M/s live | {:.1}M/s avg | {} keys | {} GPU(s) | ~{}   ",
                        progress_pct,
                        live_rate / 1_000_000.0,
                        avg_rate / 1_000_000.0,
                        total,
                        num_gpus,
                        format_eta(expected_seconds),
                    );
                    prev_total = total;
                    prev_time = now;
                }
            }
        });

        // One worker thread per GPU
        let handles: Vec<_> = (0..num_gpus)
            .map(|gpu_id| {
                s.spawn(move || -> Option<(String, Vec<u8>)> {
                    let mut gpu = init_gpu(gpu_id, num_blocks, shared, attempts_per_thread, suffix);
                    let multi_prefix = shared.prefix_configs.len() > 1;

                    // Seed both buffers
                    for buf in &mut gpu.seed_bufs {
                        seed_buffer(&gpu.stream, buf, gpu.seed_byte_len);
                    }

                    // Duty cycle state
                    let mut duty_pct = initial_duty;
                    const WARMUP_DISPATCHES: u64 = 8;
                    const THROTTLE_THRESHOLD: f64 = 0.80;
                    const RECOVERY_THRESHOLD: f64 = 0.95;
                    const DUTY_STEP_DOWN: f64 = 2.0;
                    const DUTY_STEP_UP: f64 = 1.0;
                    const DUTY_FLOOR: f64 = 50.0;
                    const EMA_ALPHA: f64 = 0.2;
                    let mut peak_rate: f64 = 0.0;
                    let mut smoothed_rate: f64 = 0.0;
                    let mut warmup_rates: Vec<f64> = Vec::with_capacity(WARMUP_DISPATCHES as usize);

                    let mut prefix_idx: usize = gpu_id % shared.prefix_configs.len();
                    let mut dispatch_count: u64 = 0;
                    let mut cur: usize = 0;

                    // Set initial prefix for this GPU (stagger across prefixes)
                    if multi_prefix || prefix_idx != 0 {
                        let pc = &shared.prefix_configs[prefix_idx];
                        let mut host = vec![0u8; shared.prefix_buf_size];
                        host[..pc.prefix.len()].copy_from_slice(pc.prefix.as_bytes());
                        gpu.stream.memcpy_htod(&host, &mut gpu.prefix_buf).unwrap();

                        let new_params = KernelParams {
                            prefix_len: pc.prefix.len() as u32,
                            suffix_len: suffix.len() as u32,
                            attempts_per_thread,
                            profile_mode: 0,
                            reject_len: pc.reject_len,
                        };
                        update_params_buf(&gpu.stream, &mut gpu.params_buf, &new_params);
                        gpu.stream.memcpy_htod(pc.reject_min.as_slice(), &mut gpu.reject_min_buf).unwrap();
                        gpu.stream.memcpy_htod(pc.reject_max.as_slice(), &mut gpu.reject_max_buf).unwrap();
                    }

                    // Clear and submit first dispatch
                    let zeros = vec![0u8; gpu.result_byte_len];
                    gpu.stream.memcpy_htod(&zeros, &mut gpu.result_bufs[0]).unwrap();
                    let mut gpu_start = Instant::now();
                    launch_kernel_idx(&gpu, 0, 0);

                    loop {
                        if found.load(Ordering::Relaxed) {
                            return None;
                        }

                        gpu.stream.synchronize().unwrap();
                        let gpu_elapsed = gpu_start.elapsed();

                        dispatch_count += 1;
                        total_attempts.fetch_add(keys_per_dispatch, Ordering::Relaxed);

                        let gpu_rate = keys_per_dispatch as f64 / gpu_elapsed.as_secs_f64();

                        // Adaptive duty cycle
                        if adaptive_duty {
                            if dispatch_count <= WARMUP_DISPATCHES {
                                warmup_rates.push(gpu_rate);
                                if dispatch_count == WARMUP_DISPATCHES {
                                    warmup_rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                    let p75_idx = (warmup_rates.len() * 3) / 4;
                                    peak_rate = warmup_rates[p75_idx];
                                    smoothed_rate = peak_rate;
                                }
                            } else if peak_rate > 0.0 {
                                smoothed_rate = EMA_ALPHA * gpu_rate + (1.0 - EMA_ALPHA) * smoothed_rate;
                                let ratio = smoothed_rate / peak_rate;
                                if ratio < THROTTLE_THRESHOLD {
                                    duty_pct = (duty_pct - DUTY_STEP_DOWN).max(DUTY_FLOOR);
                                } else if ratio > RECOVERY_THRESHOLD && duty_pct < 100.0 {
                                    duty_pct = (duty_pct + DUTY_STEP_UP).min(100.0);
                                }
                            }
                        }

                        // Duty cycle sleep
                        if duty_pct < 100.0 {
                            let sleep_nanos = gpu_elapsed.as_nanos() as u64
                                * (100.0 - duty_pct) as u64
                                / duty_pct as u64;
                            std::thread::sleep(std::time::Duration::from_nanos(sleep_nanos));
                        }

                        // Cycle prefix
                        if multi_prefix {
                            prefix_idx = (prefix_idx + 1) % shared.prefix_configs.len();
                            let pc = &shared.prefix_configs[prefix_idx];
                            let mut host = vec![0u8; shared.prefix_buf_size];
                            host[..pc.prefix.len()].copy_from_slice(pc.prefix.as_bytes());
                            gpu.stream.memcpy_htod(&host, &mut gpu.prefix_buf).unwrap();

                            let new_params = KernelParams {
                                prefix_len: pc.prefix.len() as u32,
                                suffix_len: suffix.len() as u32,
                                attempts_per_thread,
                                profile_mode: 0,
                                reject_len: pc.reject_len,
                            };
                            update_params_buf(&gpu.stream, &mut gpu.params_buf, &new_params);
                            gpu.stream.memcpy_htod(pc.reject_min.as_slice(), &mut gpu.reject_min_buf).unwrap();
                            gpu.stream.memcpy_htod(pc.reject_max.as_slice(), &mut gpu.reject_max_buf).unwrap();
                        }

                        // Submit next dispatch on OTHER buffer
                        let next = 1 - cur;
                        gpu.stream.memcpy_htod(&zeros, &mut gpu.result_bufs[next]).unwrap();
                        gpu_start = Instant::now();
                        launch_kernel_idx(&gpu, next, next);

                        // Check results from completed dispatch
                        let host_results = gpu.stream.clone_dtoh(&gpu.result_bufs[cur]).unwrap();
                        let results_ptr = host_results.as_ptr() as *const VanityResult;
                        let results_slice =
                            unsafe { std::slice::from_raw_parts(results_ptr, gpu.result_count) };

                        for (i, result) in results_slice.iter().enumerate() {
                            if result.found != 0 {
                                let gpu_pubkey = {
                                    let end = result
                                        .pubkey_b58
                                        .iter()
                                        .position(|&b| b == 0)
                                        .unwrap_or(result.pubkey_b58.len());
                                    String::from_utf8_lossy(&result.pubkey_b58[..end]).to_string()
                                };
                                eprintln!(
                                    "\n\nGPU {} match candidate (thread {}): {}",
                                    gpu_id, i, gpu_pubkey
                                );

                                match verify_and_extract(&result.seed, prefixes, suffix) {
                                    Some(verified) => {
                                        eprintln!("CPU verification: PASSED");
                                        found.store(true, Ordering::Relaxed);
                                        return Some(verified);
                                    }
                                    None => {
                                        eprintln!(
                                            "CPU verification: FAILED (GPU math bug). Continuing search..."
                                        );
                                    }
                                }
                            }
                        }

                        cur = next;
                    }
                })
            })
            .collect();

        // Collect results
        for handle in handles {
            if let Some((pubkey_b58, keypair_bytes)) = handle.join().unwrap() {
                let total = total_attempts.load(Ordering::Relaxed);
                let elapsed = start_time.elapsed();
                let rate = total as f64 / elapsed.as_secs_f64();

                eprintln!();
                println!("Found vanity address!");
                println!("Public key: {}", pubkey_b58);
                println!(
                    "Search stats: {} total keys in {:.1}s ({:.2}M keys/sec, {} GPUs)",
                    total,
                    elapsed.as_secs_f64(),
                    rate / 1_000_000.0,
                    num_gpus,
                );

                save_keypair(&pubkey_b58, &keypair_bytes);
            }
        }
    });
}
