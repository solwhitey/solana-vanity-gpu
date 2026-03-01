use clap::Parser;

mod backend;
mod fe_arith;
mod precomp_data;

// ---------------------------------------------------------------------------
// 256-bit big-endian arithmetic (for prefix byte-range computation)
// ---------------------------------------------------------------------------

fn wide_mul_u8(a: &[u8; 33], b: u8) -> [u8; 33] {
    let mut result = [0u8; 33];
    let mut carry: u16 = 0;
    for i in (0..33).rev() {
        let prod = a[i] as u16 * b as u16 + carry;
        result[i] = (prod & 0xff) as u8;
        carry = prod >> 8;
    }
    result
}

fn wide_add(a: &[u8; 33], b: &[u8; 33]) -> [u8; 33] {
    let mut result = [0u8; 33];
    let mut carry: u16 = 0;
    for i in (0..33).rev() {
        let sum = a[i] as u16 + b[i] as u16 + carry;
        result[i] = (sum & 0xff) as u8;
        carry = sum >> 8;
    }
    result
}

fn wide_pow58(exp: u32) -> [u8; 33] {
    let mut result = [0u8; 33];
    result[32] = 1;
    for _ in 0..exp {
        result = wide_mul_u8(&result, 58);
    }
    result
}

fn wide_overflows_256(val: &[u8; 33]) -> bool {
    val[0] != 0
}

fn wide_to_32(val: &[u8; 33]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&val[1..33]);
    out
}

fn wide_cmp(a: &[u8; 33], b: &[u8; 33]) -> std::cmp::Ordering {
    a.cmp(b)
}

fn compute_prefix_byte_range(prefix: &str) -> Option<([u8; 32], [u8; 32], usize)> {
    if prefix.is_empty() {
        return None;
    }

    let alpha = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    let leading_ones = prefix.chars().take_while(|&c| c == '1').count();
    let numeric_prefix = &prefix[leading_ones..];

    if leading_ones > 0 && numeric_prefix.is_empty() {
        if leading_ones > 8 {
            return None;
        }
        let min_val = [0u8; 32];
        let mut max_val = [0u8; 32];
        max_val[leading_ones - 1] = 0x01;
        let check_len = leading_ones;
        return Some((min_val, max_val, check_len));
    }

    if leading_ones > 0 {
        let rem_bytes = 32 - leading_ones;
        let max_digits = rem_bytes * 138 / 100 + 1;

        let mut overall_min: Option<[u8; 33]> = None;
        let mut overall_max: Option<[u8; 33]> = None;

        for total_digits in [max_digits.saturating_sub(1), max_digits] {
            if total_digits < numeric_prefix.len() {
                continue;
            }
            let mut min_val = [0u8; 33];
            for (i, c) in numeric_prefix.chars().enumerate() {
                let d = alpha.iter().position(|&b| b == c as u8).unwrap() as u8;
                if total_digits - 1 < i {
                    break;
                }
                let power = (total_digits - 1 - i) as u32;
                let term = wide_mul_u8(&wide_pow58(power), d);
                min_val = wide_add(&min_val, &term);
            }
            let span = wide_pow58((total_digits - numeric_prefix.len()) as u32);
            let max_val = wide_add(&min_val, &span);

            let mut max_rem = [0u8; 33];
            if rem_bytes <= 32 {
                max_rem[32 - rem_bytes] = 0x01;
            }

            let clamped_min = min_val;
            let mut clamped_max = max_val;

            if wide_cmp(&clamped_max, &max_rem) > std::cmp::Ordering::Equal {
                clamped_max = max_rem;
            }
            if wide_cmp(&clamped_min, &clamped_max) >= std::cmp::Ordering::Equal {
                continue;
            }

            overall_min = Some(match overall_min {
                None => clamped_min,
                Some(prev) => {
                    if wide_cmp(&clamped_min, &prev) < std::cmp::Ordering::Equal {
                        clamped_min
                    } else {
                        prev
                    }
                }
            });
            overall_max = Some(match overall_max {
                None => clamped_max,
                Some(prev) => {
                    if wide_cmp(&clamped_max, &prev) > std::cmp::Ordering::Equal {
                        clamped_max
                    } else {
                        prev
                    }
                }
            });
        }

        let (overall_min, overall_max) = match (overall_min, overall_max) {
            (Some(mn), Some(mx)) => (mn, mx),
            _ => return None,
        };

        let num_min = wide_to_32(&overall_min);
        let num_max = wide_to_32(&overall_max);

        let mut min_32 = [0u8; 32];
        let mut max_32 = [0u8; 32];
        for i in 0..rem_bytes {
            min_32[leading_ones + i] = num_min[32 - rem_bytes + i];
            max_32[leading_ones + i] = num_max[32 - rem_bytes + i];
        }

        let mut check_len = 1;
        for i in 0..32 {
            check_len = i + 1;
            if min_32[i] != max_32[i] {
                check_len = (i + 2).min(8);
                break;
            }
        }
        check_len = check_len.min(8);

        if min_32[..check_len] == max_32[..check_len] {
            return None;
        }

        return Some((min_32, max_32, check_len));
    }

    // No leading '1's: pure numeric prefix.
    let threshold = wide_pow58(43);
    let mut max_256 = [0u8; 33];
    max_256[0] = 1;

    let mut ranges: Vec<([u8; 33], [u8; 33])> = Vec::new();

    for total_digits in [43usize, 44] {
        let mut min_val = [0u8; 33];
        for (i, c) in numeric_prefix.chars().enumerate() {
            let d = alpha.iter().position(|&b| b == c as u8).unwrap() as u8;
            let power = (total_digits - 1 - i) as u32;
            let term = wide_mul_u8(&wide_pow58(power), d);
            min_val = wide_add(&min_val, &term);
        }

        let span = wide_pow58((total_digits - numeric_prefix.len()) as u32);
        let mut max_val = wide_add(&min_val, &span);

        if total_digits == 44 {
            if wide_cmp(&max_val, &threshold) <= std::cmp::Ordering::Equal {
                continue;
            }
            if wide_cmp(&min_val, &max_256) >= std::cmp::Ordering::Equal {
                continue;
            }
            if wide_cmp(&min_val, &threshold) < std::cmp::Ordering::Equal {
                min_val = threshold;
            }
            if wide_cmp(&max_val, &max_256) > std::cmp::Ordering::Equal {
                max_val = max_256;
            }
        } else {
            if wide_cmp(&min_val, &threshold) >= std::cmp::Ordering::Equal {
                continue;
            }
            if wide_cmp(&max_val, &threshold) > std::cmp::Ordering::Equal {
                max_val = threshold;
            }
        }

        if wide_cmp(&min_val, &max_val) >= std::cmp::Ordering::Equal {
            continue;
        }

        ranges.push((min_val, max_val));
    }

    if ranges.is_empty() {
        return None;
    }

    let (best_min, best_max) = if ranges.len() == 2 {
        let (min0, max0) = ranges[0];
        let (min1, max1) = ranges[1];
        if wide_cmp(&max0, &min1) == std::cmp::Ordering::Equal {
            (min0, max1)
        } else {
            if wide_cmp(&min1, &max1) < std::cmp::Ordering::Equal {
                (min1, max1)
            } else {
                (min0, max0)
            }
        }
    } else {
        (ranges[0].0, ranges[0].1)
    };

    if wide_overflows_256(&best_min) {
        return None;
    }

    let min_32 = wide_to_32(&best_min);
    let max_32 = if wide_overflows_256(&best_max) {
        [0xFF; 32]
    } else {
        wide_to_32(&best_max)
    };

    let mut check_len = 1;
    for i in 0..32 {
        check_len = i + 1;
        if min_32[i] != max_32[i] {
            check_len = (i + 2).min(8);
            break;
        }
    }
    check_len = check_len.min(8);

    if min_32[..check_len] == max_32[..check_len] {
        return None;
    }

    Some((min_32, max_32, check_len))
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(
    name = "solana-keygen-gpu",
    about = "GPU-accelerated Solana vanity address generator"
)]
struct Cli {
    /// Case-sensitive Base58 prefix to search for. Can be specified multiple times.
    #[arg(long)]
    prefix: Vec<String>,

    /// Optional Base58 suffix to match
    #[arg(long, default_value = "")]
    suffix: String,

    /// Number of GPU threadgroups (default: 256)
    #[arg(long)]
    threads: Option<u64>,

    /// Attempts per thread per dispatch (default: 128)
    #[arg(long)]
    attempts: Option<u32>,

    /// Run profiling mode to measure per-stage GPU costs
    #[arg(long)]
    profile: bool,

    /// Disable byte-range pre-filter
    #[arg(long)]
    no_filter: bool,

    /// Verify GPU correctness: single dispatch with attempts=1, check every pubkey on CPU
    #[arg(long)]
    verify_rate: bool,

    /// GPU duty cycle percentage (1-100). Lower values insert sleep between dispatches to
    /// prevent thermal throttling. Default: adaptive (auto-adjusts based on throughput).
    #[arg(long)]
    gpu_duty: Option<u32>,

    /// Use CPU instead of GPU (works on any platform, slower but portable)
    #[arg(long)]
    cpu: bool,

    /// Use Metal GPU backend (macOS only)
    #[arg(long)]
    metal: bool,

    /// Use CUDA GPU backend (NVIDIA GPUs)
    #[arg(long)]
    cuda: bool,

    /// Number of CPU threads (default: all available cores). Only used with --cpu.
    #[arg(long)]
    cpu_threads: Option<usize>,
}

// ---------------------------------------------------------------------------
// Base58 validation
// ---------------------------------------------------------------------------

const BASE58_ALPHABET: &str = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

fn validate_base58(s: &str, label: &str) {
    for ch in s.chars() {
        if !BASE58_ALPHABET.contains(ch) {
            eprintln!(
                "Error: {} contains invalid Base58 character '{}'. Valid: {}",
                label, ch, BASE58_ALPHABET
            );
            std::process::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------
// Difficulty estimation
// ---------------------------------------------------------------------------

fn estimate_difficulty(prefix: &str, suffix: &str) -> f64 {
    let leading_ones = prefix.chars().take_while(|&c| c == '1').count();
    let regular_prefix_chars = prefix.len() - leading_ones;
    let suffix_chars = suffix.len();

    let base_difficulty = 256.0_f64.powi(leading_ones as i32)
        * 58.0_f64.powi((regular_prefix_chars + suffix_chars) as i32);

    if leading_ones == 0 && !prefix.is_empty() {
        let alpha = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
        let first_digit = alpha
            .iter()
            .position(|&b| b == prefix.as_bytes()[0])
            .unwrap_or(0);
        if first_digit > 17 {
            let p_43 = 58.0_f64.powi(43) / 2.0_f64.powi(256);
            return base_difficulty / p_43;
        }
    }

    base_difficulty
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() {
    let cli = Cli::parse();
    let prefixes = &cli.prefix;
    let suffix = &cli.suffix;

    if prefixes.is_empty() && suffix.is_empty() {
        eprintln!("Error: at least one of --prefix or --suffix must be specified");
        std::process::exit(1);
    }

    // Validate Base58
    for p in prefixes {
        validate_base58(p, "--prefix");
    }
    if !suffix.is_empty() {
        validate_base58(suffix, "--suffix");
    }

    // Check for conflicting backend flags
    let backend_count =
        cli.cpu as u32 + cli.metal as u32 + cli.cuda as u32;
    if backend_count > 1 {
        eprintln!("Error: only one of --cpu, --metal, --cuda can be specified");
        std::process::exit(1);
    }

    // Difficulty estimate — each key is checked against ALL prefixes, so the
    // difficulty to find "any one" is the harmonic mean of individual difficulties.
    // For "find all" the hardest prefix dominates, but this gives a good ETA for the next find.
    let difficulty = if prefixes.is_empty() {
        estimate_difficulty("", suffix)
    } else if prefixes.len() == 1 {
        estimate_difficulty(&prefixes[0], suffix)
    } else {
        let inv_sum: f64 = prefixes
            .iter()
            .map(|p| 1.0 / estimate_difficulty(p, suffix))
            .sum();
        1.0 / inv_sum
    };
    if prefixes.len() == 1 {
        eprintln!(
            "Searching for prefix=\"{}\" suffix=\"{}\"",
            prefixes[0], suffix
        );
    } else {
        let prefix_list: Vec<&str> = prefixes.iter().map(|s| s.as_str()).collect();
        eprintln!(
            "Searching for all prefixes in {:?} suffix=\"{}\"",
            prefix_list, suffix
        );
        for p in prefixes {
            let d = estimate_difficulty(p, suffix);
            eprintln!("  \"{}\" ~ 1 in {:.0} ({:.1} bits)", p, d, d.log2());
        }
    }
    eprintln!(
        "Estimated difficulty (next match): 1 in {:.0} (~{:.1} bits)",
        difficulty,
        difficulty.log2()
    );

    // -----------------------------------------------------------------------
    // Backend dispatch
    // -----------------------------------------------------------------------

    // Determine which backend to use
    let use_cpu = cli.cpu;
    let use_metal = cli.metal;
    let use_cuda = cli.cuda;

    // Auto-detect if no backend specified
    let auto_detect = !use_cpu && !use_metal && !use_cuda;

    if use_cpu || (auto_detect && !cfg!(feature = "cuda") && !cfg!(feature = "metal")) {
        let num_threads = cli
            .cpu_threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            });
        let byte_ranges: Vec<_> = if cli.no_filter {
            vec![]
        } else {
            let ranges: Vec<_> = prefixes
                .iter()
                .filter_map(|p| compute_prefix_byte_range(p))
                .collect();
            if ranges.len() == prefixes.len() {
                ranges
            } else {
                vec![]
            }
        };
        backend::cpu::run_cpu_search(prefixes, suffix, difficulty, num_threads, &byte_ranges);
        return;
    }

    // GPU parameters
    let num_threadgroups = cli.threads.unwrap_or(256);
    let attempts_per_thread = cli.attempts.unwrap_or(128);

    if use_cuda || (auto_detect && cfg!(feature = "cuda")) {
        #[cfg(feature = "cuda")]
        {
            backend::cuda::run_gpu_search(
                prefixes,
                suffix,
                difficulty,
                num_threadgroups,
                attempts_per_thread,
                cli.no_filter,
                cli.profile,
                cli.verify_rate,
                cli.gpu_duty,
                compute_prefix_byte_range,
            );
            return;
        }
        #[cfg(not(feature = "cuda"))]
        {
            eprintln!("Error: CUDA support not compiled. Build with: cargo build --release --features cuda");
            std::process::exit(1);
        }
    }

    if use_metal || (auto_detect && cfg!(feature = "metal")) {
        #[cfg(feature = "metal")]
        {
            backend::metal::run_gpu_search(
                prefixes,
                suffix,
                difficulty,
                num_threadgroups,
                attempts_per_thread,
                cli.no_filter,
                cli.profile,
                cli.verify_rate,
                cli.gpu_duty,
                compute_prefix_byte_range,
            );
            return;
        }
        #[cfg(not(feature = "metal"))]
        {
            eprintln!("Error: Metal support not compiled. Build with: cargo build --release --features metal");
            std::process::exit(1);
        }
    }

    eprintln!("Error: no GPU backend available. Use --cpu or build with --features cuda/metal");
    std::process::exit(1);
}
