use std::mem;
use std::time::Instant;

use ed25519_dalek::SigningKey;
use metal_rs::*;
use rand::rngs::OsRng;
use rand::RngCore;

use super::{
    build_prefix_configs, format_eta, save_keypair, verify_and_extract, GePrecomp, KernelParams,
    VanityResult,
};
use crate::fe_arith;
use crate::precomp_data;

fn create_buffer_with_data<T: Copy>(device: &Device, data: &[T]) -> Buffer {
    let byte_len = data.len() * mem::size_of::<T>();
    let buffer = device.new_buffer(byte_len as u64, MTLResourceOptions::StorageModeShared);
    unsafe {
        let dst = buffer.contents() as *mut T;
        std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
    }
    buffer
}

fn create_buffer_zeroed(device: &Device, byte_len: u64) -> Buffer {
    let buffer = device.new_buffer(byte_len, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::write_bytes(buffer.contents() as *mut u8, 0, byte_len as usize);
    }
    buffer
}

pub fn run_gpu_search(
    prefixes: &[String],
    suffix: &str,
    difficulty: f64,
    num_threadgroups: u64,
    attempts_per_thread: u32,
    no_filter: bool,
    profile: bool,
    verify_rate: bool,
    gpu_duty: Option<u32>,
    compute_byte_range: impl Fn(&str) -> Option<([u8; 32], [u8; 32], usize)>,
) {
    let device = Device::system_default()
        .expect("No Metal GPU found. Are you on macOS with Apple Silicon or a discrete GPU?");
    eprintln!("Using Metal device: {}", device.name());

    // Load precompiled metallib (embedded at compile time by build.rs)
    let lib_data = include_bytes!(concat!(env!("OUT_DIR"), "/vanity.metallib"));
    let library = device
        .new_library_with_data(lib_data)
        .expect("Failed to load Metal library from embedded metallib data");

    let kernel_fn = library
        .get_function("vanity_search", None)
        .expect("Kernel function 'vanity_search' not found in metallib");

    let pipeline = device
        .new_compute_pipeline_state_with_function(&kernel_fn)
        .expect("Failed to create compute pipeline state");

    // Determine thread layout
    let max_threads_per_tg = pipeline.max_total_threads_per_threadgroup();
    let threadgroup_size: u64 = std::cmp::min(256, max_threads_per_tg);
    let total_threads = threadgroup_size * num_threadgroups;

    eprintln!(
        "GPU config: {} threadgroups x {} threads = {} total threads, {} attempts/thread",
        num_threadgroups, threadgroup_size, total_threads, attempts_per_thread
    );
    eprintln!(
        "Keys per dispatch: {}",
        total_threads as u64 * attempts_per_thread as u64
    );

    // -----------------------------------------------------------------------
    // Create buffers
    // -----------------------------------------------------------------------

    let seed_byte_len = 32 * total_threads;
    let seed_buffers = [
        device.new_buffer(seed_byte_len, MTLResourceOptions::StorageModeShared),
        device.new_buffer(seed_byte_len, MTLResourceOptions::StorageModeShared),
    ];

    let max_prefix_len = prefixes.iter().map(|p| p.len()).max().unwrap_or(0);
    let prefix_buf_size = std::cmp::max(max_prefix_len + 1, 45) as u64;
    let prefix_buffer = device.new_buffer(prefix_buf_size, MTLResourceOptions::StorageModeShared);
    {
        let first_prefix = if prefixes.is_empty() {
            ""
        } else {
            &prefixes[0]
        };
        let mut prefix_bytes = first_prefix.as_bytes().to_vec();
        prefix_bytes.push(0);
        unsafe {
            let dst = prefix_buffer.contents() as *mut u8;
            std::ptr::write_bytes(dst, 0, prefix_buf_size as usize);
            std::ptr::copy_nonoverlapping(prefix_bytes.as_ptr(), dst, prefix_bytes.len());
        }
    }

    let mut suffix_bytes = suffix.as_bytes().to_vec();
    suffix_bytes.push(0);
    let suffix_buffer = create_buffer_with_data(&device, &suffix_bytes);

    let result_byte_len = total_threads * mem::size_of::<VanityResult>() as u64;
    let results_buffers = [
        create_buffer_zeroed(&device, result_byte_len),
        create_buffer_zeroed(&device, result_byte_len),
    ];

    let prefix_configs = build_prefix_configs(prefixes, no_filter, &compute_byte_range);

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

    let initial_reject_len = prefix_configs[0].reject_len;
    let params = KernelParams {
        prefix_len: prefix_configs[0].prefix.len() as u32,
        suffix_len: suffix.len() as u32,
        attempts_per_thread,
        profile_mode: 0,
        reject_len: initial_reject_len,
    };
    let params_buffer = create_buffer_with_data(&device, std::slice::from_ref(&params));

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
    let base_table_buffer = create_buffer_with_data(&device, &precomp_gpu);

    let bi_table_buffer = create_buffer_with_data(&device, &precomp_data::BI);
    let reject_min_buffer = create_buffer_with_data(&device, &prefix_configs[0].reject_min);
    let reject_max_buffer = create_buffer_with_data(&device, &prefix_configs[0].reject_max);

    let debug_pubkeys_byte_len = (total_threads * 32) as u64;
    let debug_pubkeys_buffer = create_buffer_zeroed(&device, debug_pubkeys_byte_len);

    let command_queue = device.new_command_queue();

    // -----------------------------------------------------------------------
    // Profiling mode
    // -----------------------------------------------------------------------

    if profile {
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

        {
            let ptr = seed_buffers[0].contents() as *mut u8;
            let seed_slice =
                unsafe { std::slice::from_raw_parts_mut(ptr, seed_byte_len as usize) };
            OsRng.fill_bytes(seed_slice);
        }

        for (idx, &mode) in stage_modes.iter().enumerate() {
            let prof_params = KernelParams {
                prefix_len: prefix_configs[0].prefix.len() as u32,
                suffix_len: suffix.len() as u32,
                attempts_per_thread,
                profile_mode: mode,
                reject_len: 0,
            };
            unsafe {
                let dst = params_buffer.contents() as *mut KernelParams;
                std::ptr::copy_nonoverlapping(&prof_params, dst, 1);
            }

            {
                let ptr = seed_buffers[0].contents() as *mut u8;
                let seed_slice =
                    unsafe { std::slice::from_raw_parts_mut(ptr, seed_byte_len as usize) };
                OsRng.fill_bytes(seed_slice);
            }

            // Warmup dispatch
            let cb = command_queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipeline);
            enc.set_buffer(0, Some(&seed_buffers[0]), 0);
            enc.set_buffer(1, Some(&prefix_buffer), 0);
            enc.set_buffer(2, Some(&suffix_buffer), 0);
            enc.set_buffer(3, Some(&results_buffers[0]), 0);
            enc.set_buffer(4, Some(&params_buffer), 0);
            enc.set_buffer(5, Some(&base_table_buffer), 0);
            enc.set_buffer(6, Some(&bi_table_buffer), 0);
            enc.set_buffer(7, Some(&reject_min_buffer), 0);
            enc.set_buffer(8, Some(&reject_max_buffer), 0);
            enc.set_buffer(9, Some(&debug_pubkeys_buffer), 0);
            let tg = MTLSize::new(threadgroup_size, 1, 1);
            let grid = MTLSize::new(num_threadgroups, 1, 1);
            enc.dispatch_thread_groups(grid, tg);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            {
                let ptr = seed_buffers[0].contents() as *mut u8;
                let seed_slice =
                    unsafe { std::slice::from_raw_parts_mut(ptr, seed_byte_len as usize) };
                OsRng.fill_bytes(seed_slice);
            }

            // Timed dispatch
            let t0 = Instant::now();
            let cb = command_queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipeline);
            enc.set_buffer(0, Some(&seed_buffers[0]), 0);
            enc.set_buffer(1, Some(&prefix_buffer), 0);
            enc.set_buffer(2, Some(&suffix_buffer), 0);
            enc.set_buffer(3, Some(&results_buffers[0]), 0);
            enc.set_buffer(4, Some(&params_buffer), 0);
            enc.set_buffer(5, Some(&base_table_buffer), 0);
            enc.set_buffer(6, Some(&bi_table_buffer), 0);
            enc.set_buffer(7, Some(&reject_min_buffer), 0);
            enc.set_buffer(8, Some(&reject_max_buffer), 0);
            enc.set_buffer(9, Some(&debug_pubkeys_buffer), 0);
            enc.dispatch_thread_groups(grid, tg);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let elapsed = t0.elapsed().as_secs_f64();

            stage_times[idx] = elapsed;
            let keys = total_threads as f64 * attempts_per_thread as f64;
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
    // Verify-rate mode
    // -----------------------------------------------------------------------

    if verify_rate {
        eprintln!(
            "Verify-rate mode: dispatching {} threads x 1 attempt...",
            total_threads
        );

        let verify_params = KernelParams {
            prefix_len: prefix_configs[0].prefix.len() as u32,
            suffix_len: suffix.len() as u32,
            attempts_per_thread: 1,
            profile_mode: 5,
            reject_len: 0,
        };
        unsafe {
            let dst = params_buffer.contents() as *mut KernelParams;
            std::ptr::copy_nonoverlapping(&verify_params, dst, 1);
        }

        {
            let ptr = seed_buffers[0].contents() as *mut u8;
            let seed_slice =
                unsafe { std::slice::from_raw_parts_mut(ptr, seed_byte_len as usize) };
            OsRng.fill_bytes(seed_slice);
        }

        unsafe {
            std::ptr::write_bytes(
                debug_pubkeys_buffer.contents() as *mut u8,
                0,
                debug_pubkeys_byte_len as usize,
            );
        }

        let seeds_copy: Vec<u8> = {
            let ptr = seed_buffers[0].contents() as *const u8;
            unsafe { std::slice::from_raw_parts(ptr, seed_byte_len as usize) }.to_vec()
        };

        let cb = command_queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pipeline);
        enc.set_buffer(0, Some(&seed_buffers[0]), 0);
        enc.set_buffer(1, Some(&prefix_buffer), 0);
        enc.set_buffer(2, Some(&suffix_buffer), 0);
        enc.set_buffer(3, Some(&results_buffers[0]), 0);
        enc.set_buffer(4, Some(&params_buffer), 0);
        enc.set_buffer(5, Some(&base_table_buffer), 0);
        enc.set_buffer(6, Some(&bi_table_buffer), 0);
        enc.set_buffer(7, Some(&reject_min_buffer), 0);
        enc.set_buffer(8, Some(&reject_max_buffer), 0);
        enc.set_buffer(9, Some(&debug_pubkeys_buffer), 0);
        let tg = MTLSize::new(threadgroup_size, 1, 1);
        let grid = MTLSize::new(num_threadgroups, 1, 1);
        enc.dispatch_thread_groups(grid, tg);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let gpu_pubkeys: &[u8] = unsafe {
            std::slice::from_raw_parts(
                debug_pubkeys_buffer.contents() as *const u8,
                debug_pubkeys_byte_len as usize,
            )
        };

        let mut correct = 0u64;
        let mut wrong = 0u64;
        let mut first_wrong: Option<usize> = None;
        let check_count = total_threads as usize;

        for t in 0..check_count {
            let seed: [u8; 32] = seeds_copy[t * 32..(t + 1) * 32].try_into().unwrap();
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
                        gpu_pubkey[0],
                        gpu_pubkey[1],
                        gpu_pubkey[2],
                        gpu_pubkey[3],
                        gpu_pubkey[4],
                        gpu_pubkey[5],
                        gpu_pubkey[6],
                        gpu_pubkey[7]
                    );
                    eprintln!(
                        "  CPU pubkey: {:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}...",
                        cpu_bytes[0],
                        cpu_bytes[1],
                        cpu_bytes[2],
                        cpu_bytes[3],
                        cpu_bytes[4],
                        cpu_bytes[5],
                        cpu_bytes[6],
                        cpu_bytes[7]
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
                let seed: [u8; 32] = seeds_copy[t * 32..(t + 1) * 32].try_into().unwrap();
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
    // Main search loop (double-buffered)
    // -----------------------------------------------------------------------

    let start_time = Instant::now();
    let mut total_attempts: u64 = 0;
    let mut dispatch_count: u64 = 0;
    let keys_per_dispatch = total_threads as u64 * attempts_per_thread as u64;
    let multi_prefix = prefix_configs.len() > 1;

    eprintln!("Starting search...\n");

    for buf in &seed_buffers {
        let ptr = buf.contents() as *mut u8;
        let seed_slice =
            unsafe { std::slice::from_raw_parts_mut(ptr, seed_byte_len as usize) };
        OsRng.fill_bytes(seed_slice);
    }

    let tg_size = MTLSize::new(threadgroup_size, 1, 1);
    let grid_size = MTLSize::new(num_threadgroups, 1, 1);

    let set_prefix_config = |pc: &super::PrefixConfig| {
        unsafe {
            let dst = prefix_buffer.contents() as *mut u8;
            std::ptr::write_bytes(dst, 0, prefix_buf_size as usize);
            let bytes = pc.prefix.as_bytes();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        let new_params = KernelParams {
            prefix_len: pc.prefix.len() as u32,
            suffix_len: suffix.len() as u32,
            attempts_per_thread,
            profile_mode: 0,
            reject_len: pc.reject_len,
        };
        unsafe {
            let dst = params_buffer.contents() as *mut KernelParams;
            std::ptr::copy_nonoverlapping(&new_params, dst, 1);
        }
        unsafe {
            let dst = reject_min_buffer.contents() as *mut [u8; 8];
            std::ptr::copy_nonoverlapping(&pc.reject_min, dst, 1);
            let dst = reject_max_buffer.contents() as *mut [u8; 8];
            std::ptr::copy_nonoverlapping(&pc.reject_max, dst, 1);
        }
    };

    let submit_dispatch = |idx: usize| {
        unsafe {
            let results_ptr = results_buffers[idx].contents() as *mut VanityResult;
            for i in 0..total_threads as usize {
                (*results_ptr.add(i)).found = 0;
            }
        }

        let cb = command_queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pipeline);
        enc.set_buffer(0, Some(&seed_buffers[idx]), 0);
        enc.set_buffer(1, Some(&prefix_buffer), 0);
        enc.set_buffer(2, Some(&suffix_buffer), 0);
        enc.set_buffer(3, Some(&results_buffers[idx]), 0);
        enc.set_buffer(4, Some(&params_buffer), 0);
        enc.set_buffer(5, Some(&base_table_buffer), 0);
        enc.set_buffer(6, Some(&bi_table_buffer), 0);
        enc.set_buffer(7, Some(&reject_min_buffer), 0);
        enc.set_buffer(8, Some(&reject_max_buffer), 0);
        enc.set_buffer(9, Some(&debug_pubkeys_buffer), 0);
        enc.dispatch_thread_groups(grid_size, tg_size);
        enc.end_encoding();
        cb.commit();
        cb
    };

    let check_results = |idx: usize| -> Option<(String, Vec<u8>)> {
        let ptr = results_buffers[idx].contents() as *const VanityResult;
        let results_slice =
            unsafe { std::slice::from_raw_parts(ptr, total_threads as usize) };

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
                eprintln!("\n\nGPU match candidate (thread {}): {}", i, gpu_pubkey);

                match verify_and_extract(&result.seed, prefixes, suffix) {
                    Some(result) => {
                        eprintln!("CPU verification: PASSED");
                        return Some(result);
                    }
                    None => {
                        eprintln!(
                            "CPU verification: FAILED (GPU math bug). Continuing search..."
                        );
                    }
                }
            }
        }
        None
    };

    // Duty cycle
    let adaptive_duty = gpu_duty.is_none();
    let mut duty_pct: f64 = match gpu_duty {
        Some(d) => d.clamp(1, 100) as f64,
        None => 100.0,
    };
    if adaptive_duty {
        eprintln!("GPU duty cycle: adaptive (auto-adjusts to prevent thermal throttling)");
    } else if duty_pct < 100.0 {
        eprintln!("GPU duty cycle: fixed at {:.0}%", duty_pct);
    }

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

    let mut prefix_idx: usize = 0;
    let mut gpu_start = Instant::now();
    let mut in_flight = submit_dispatch(0);
    let mut cur: usize = 0;

    loop {
        in_flight.wait_until_completed();
        let gpu_elapsed = gpu_start.elapsed();

        if in_flight.status() == MTLCommandBufferStatus::Error {
            eprintln!("\nGPU command buffer error!");
            std::process::exit(1);
        }

        dispatch_count += 1;
        total_attempts += keys_per_dispatch;

        let gpu_rate = keys_per_dispatch as f64 / gpu_elapsed.as_secs_f64();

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

        if duty_pct < 100.0 {
            let sleep_nanos = gpu_elapsed.as_nanos() as u64 * (100.0 - duty_pct) as u64
                / duty_pct as u64;
            std::thread::sleep(std::time::Duration::from_nanos(sleep_nanos));
        }

        if multi_prefix {
            prefix_idx = (prefix_idx + 1) % prefix_configs.len();
            set_prefix_config(&prefix_configs[prefix_idx]);
        }

        let next = 1 - cur;
        gpu_start = Instant::now();
        in_flight = submit_dispatch(next);

        if let Some((verified_pubkey, keypair_bytes)) = check_results(cur) {
            in_flight.wait_until_completed();
            total_attempts += keys_per_dispatch;

            let elapsed = start_time.elapsed();
            let rate = total_attempts as f64 / elapsed.as_secs_f64();

            eprintln!();
            println!("Found vanity address!");
            println!("Public key: {}", verified_pubkey);
            println!(
                "Search stats: {} total keys in {:.1}s ({:.2}M keys/sec)",
                total_attempts,
                elapsed.as_secs_f64(),
                rate / 1_000_000.0
            );

            save_keypair(&verified_pubkey, &keypair_bytes);
            break;
        }

        let elapsed = start_time.elapsed().as_secs_f64();
        if elapsed > 0.0 {
            let rate = total_attempts as f64 / elapsed;
            let expected_seconds = difficulty / rate;
            let progress_pct = (total_attempts as f64 / difficulty * 100.0).min(999.0);
            let duty_display = if adaptive_duty && duty_pct < 100.0 {
                format!(" | duty:{:.0}%", duty_pct)
            } else {
                String::new()
            };
            let display_rate = if duty_pct < 100.0 { rate } else { gpu_rate };
            eprint!(
                "\r{:.1}% | {:.2}M keys/sec | {} dispatches | ~{}{}   ",
                progress_pct,
                display_rate / 1_000_000.0,
                dispatch_count,
                format_eta(expected_seconds),
                duty_display,
            );
        }

        cur = next;
    }
}
