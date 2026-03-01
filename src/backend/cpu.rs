use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ed25519_dalek::SigningKey;
use rand::rngs::OsRng;
use rand::RngCore;

use super::{format_eta, save_keypair};

pub fn run_cpu_search(
    prefixes: &[String],
    suffix: &str,
    difficulty: f64,
    num_threads: usize,
    byte_ranges: &[([u8; 32], [u8; 32], usize)],
) {
    eprintln!("CPU mode: {} threads", num_threads);
    if !byte_ranges.is_empty() {
        eprintln!(
            "Byte-range pre-filter: {} prefix(es) covered",
            byte_ranges.len()
        );
    }
    eprintln!("Starting search...\n");

    let found = Arc::new(AtomicBool::new(false));
    let total_attempts = Arc::new(AtomicU64::new(0));
    let start_time = Instant::now();

    let prefixes: Vec<String> = prefixes.to_vec();
    let suffix = suffix.to_string();

    std::thread::scope(|s| {
        let found = &found;
        let total_attempts = &total_attempts;
        let prefixes = &prefixes;
        let suffix = &suffix;

        // Progress reporter thread
        s.spawn(|| {
            while !found.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let total = total_attempts.load(Ordering::Relaxed);
                let elapsed = start_time.elapsed().as_secs_f64();
                if elapsed > 0.5 {
                    let rate = total as f64 / elapsed;
                    let expected_seconds = difficulty / rate;
                    let progress_pct = (total as f64 / difficulty * 100.0).min(999.0);
                    eprint!(
                        "\r{:.1}% | {:.2}M keys/sec | {} keys | ~{} ETA   ",
                        progress_pct,
                        rate / 1_000_000.0,
                        total,
                        format_eta(expected_seconds)
                    );
                }
            }
        });

        // Spawn worker threads
        let handles: Vec<_> = (0..num_threads)
            .map(|_| {
                s.spawn(move || -> Option<(String, Vec<u8>)> {
                    let mut seed = [0u8; 32];
                    let mut local_count: u64 = 0;

                    OsRng.fill_bytes(&mut seed);

                    loop {
                        if found.load(Ordering::Relaxed) {
                            total_attempts.fetch_add(local_count, Ordering::Relaxed);
                            return None;
                        }

                        let signing_key = SigningKey::from_bytes(&seed);
                        let pubkey = signing_key.verifying_key();
                        let pubkey_bytes = pubkey.as_bytes();

                        local_count += 1;

                        // Byte-range pre-filter: skip Base58 if no prefix range matches
                        if !byte_ranges.is_empty() {
                            let mut any_range_ok = false;
                            for &(ref min_b, ref max_b, check_len) in byte_ranges {
                                let mut ge_min = true;
                                for i in 0..check_len {
                                    if pubkey_bytes[i] < min_b[i] {
                                        ge_min = false;
                                        break;
                                    }
                                    if pubkey_bytes[i] > min_b[i] {
                                        break;
                                    }
                                }
                                if !ge_min {
                                    continue;
                                }
                                let mut lt_max = true;
                                for i in 0..check_len {
                                    if pubkey_bytes[i] < max_b[i] {
                                        break;
                                    }
                                    if pubkey_bytes[i] > max_b[i] {
                                        lt_max = false;
                                        break;
                                    }
                                }
                                if lt_max {
                                    any_range_ok = true;
                                    break;
                                }
                            }
                            if !any_range_ok {
                                for b in seed.iter_mut() {
                                    *b = b.wrapping_add(1);
                                    if *b != 0 {
                                        break;
                                    }
                                }
                                if local_count % 10_000 == 0 {
                                    total_attempts.fetch_add(10_000, Ordering::Relaxed);
                                    local_count = 0;
                                }
                                continue;
                            }
                        }

                        let pubkey_b58 = bs58::encode(pubkey_bytes).into_string();

                        let prefix_ok = prefixes.is_empty()
                            || prefixes.iter().any(|p| pubkey_b58.starts_with(p.as_str()));
                        let suffix_ok = suffix.is_empty() || pubkey_b58.ends_with(suffix.as_str());

                        if prefix_ok && suffix_ok {
                            found.store(true, Ordering::Relaxed);
                            total_attempts.fetch_add(local_count, Ordering::Relaxed);
                            let mut keypair_bytes = Vec::with_capacity(64);
                            keypair_bytes.extend_from_slice(&seed);
                            keypair_bytes.extend_from_slice(pubkey_bytes);
                            return Some((pubkey_b58, keypair_bytes));
                        }

                        // Increment seed (little-endian)
                        for b in seed.iter_mut() {
                            *b = b.wrapping_add(1);
                            if *b != 0 {
                                break;
                            }
                        }

                        if local_count % 10_000 == 0 {
                            total_attempts.fetch_add(10_000, Ordering::Relaxed);
                            local_count = 0;
                        }
                    }
                })
            })
            .collect();

        for handle in handles {
            if let Some((pubkey_b58, keypair_bytes)) = handle.join().unwrap() {
                let total = total_attempts.load(Ordering::Relaxed);
                let elapsed = start_time.elapsed();
                let rate = total as f64 / elapsed.as_secs_f64();

                eprintln!();
                println!("Found vanity address!");
                println!("Public key: {}", pubkey_b58);
                println!(
                    "Search stats: {} total keys in {:.1}s ({:.2}M keys/sec)",
                    total,
                    elapsed.as_secs_f64(),
                    rate / 1_000_000.0
                );
                save_keypair(&pubkey_b58, &keypair_bytes);
            }
        }
    });
}
