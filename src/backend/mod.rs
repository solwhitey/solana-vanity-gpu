pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "metal")]
pub mod metal;

use std::fs;
use std::path::Path;

// ---------------------------------------------------------------------------
// Structs matching the GPU shader layout
// ---------------------------------------------------------------------------

// 10-limb signed representation (matches shader fe struct)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Fe {
    pub v: [i32; 10],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GePrecomp {
    pub yplusx: Fe,
    pub yminusx: Fe,
    pub xy2d: Fe,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VanityResult {
    pub seed: [u8; 32],
    pub pubkey_b58: [u8; 45], // 44 chars + null terminator
    pub found: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelParams {
    pub num_prefixes: u32,
    pub suffix_len: u32,
    pub attempts_per_thread: u32,
    pub profile_mode: u32,
    pub merged_reject_len: u32,
}

/// Per-prefix entry matching the CUDA PrefixEntry struct (36 bytes, naturally aligned)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PrefixEntry {
    pub len: u32,
    pub reject_len: u32,
    pub reject_min: [u8; 8],
    pub reject_max: [u8; 8],
    pub chars: [u8; 12], // null-terminated, max 11 chars
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

pub fn format_eta(seconds: f64) -> String {
    if !seconds.is_finite() || seconds > 365.0 * 86400.0 * 1000.0 {
        "forever".to_string()
    } else if seconds < 1.0 {
        "<1s".to_string()
    } else if seconds < 60.0 {
        format!("{:.0}s", seconds)
    } else if seconds < 3600.0 {
        let m = (seconds / 60.0) as u64;
        let s = (seconds % 60.0) as u64;
        format!("{}m {:02}s", m, s)
    } else if seconds < 86400.0 {
        let h = (seconds / 3600.0) as u64;
        let m = ((seconds % 3600.0) / 60.0) as u64;
        format!("{}h {:02}m", h, m)
    } else if seconds < 365.0 * 86400.0 {
        let d = (seconds / 86400.0) as u64;
        let h = ((seconds % 86400.0) / 3600.0) as u64;
        format!("{}d {}h", d, h)
    } else {
        let y = (seconds / (365.0 * 86400.0)) as u64;
        format!("{}y", y)
    }
}

pub fn save_keypair(pubkey_b58: &str, keypair_bytes: &[u8]) {
    let keys_dir = Path::new("keys");
    if !keys_dir.exists() {
        fs::create_dir_all(keys_dir).unwrap_or_else(|e| {
            eprintln!("Warning: Failed to create keys/ directory: {}", e);
        });
    }
    let filename = format!("keys/{}.json", pubkey_b58);
    let json_array: Vec<String> = keypair_bytes.iter().map(|b| b.to_string()).collect();
    let json_str = format!("[{}]", json_array.join(","));
    fs::write(&filename, &json_str).unwrap_or_else(|e| {
        eprintln!("Warning: Failed to write keypair file: {}", e);
    });
    if Path::new(&filename).exists() {
        println!("Keypair saved to: {}", filename);
    }
}

/// Per-prefix byte-range filter configuration for GPU dispatch
pub struct PrefixConfig {
    pub prefix: String,
    pub reject_len: u32,
    pub reject_min: [u8; 8],
    pub reject_max: [u8; 8],
}

pub fn build_prefix_configs(
    prefixes: &[String],
    no_filter: bool,
    compute_byte_range: impl Fn(&str) -> Option<([u8; 32], [u8; 32], usize)>,
) -> Vec<PrefixConfig> {
    if prefixes.is_empty() {
        vec![PrefixConfig {
            prefix: String::new(),
            reject_len: 0,
            reject_min: [0u8; 8],
            reject_max: [0xFF; 8],
        }]
    } else {
        prefixes
            .iter()
            .map(|p| {
                let byte_range = if no_filter {
                    None
                } else {
                    compute_byte_range(p)
                };
                let (reject_len, reject_min, reject_max) =
                    if let Some((min_b, max_b, len)) = byte_range {
                        let mut rmin = [0u8; 8];
                        let mut rmax = [0u8; 8];
                        rmin.copy_from_slice(&min_b[..8]);
                        rmax.copy_from_slice(&max_b[..8]);
                        (len as u32, rmin, rmax)
                    } else {
                        (0u32, [0u8; 8], [0xFF; 8])
                    };
                PrefixConfig {
                    prefix: p.clone(),
                    reject_len,
                    reject_min,
                    reject_max,
                }
            })
            .collect()
    }
}

#[allow(dead_code)] /// only used on Apple machine
pub fn verify_and_extract(
    seed: &[u8; 32],
    prefixes: &[String],
    suffix: &str,
) -> Option<(String, Vec<u8>)> {
    verify_and_identify(seed, prefixes, suffix).map(|(_, pubkey, keypair)| (pubkey, keypair))
}

/// Like verify_and_extract, but also returns the index of the matched prefix.
pub fn verify_and_identify(
    seed: &[u8; 32],
    prefixes: &[String],
    suffix: &str,
) -> Option<(usize, String, Vec<u8>)> {
    use ed25519_dalek::SigningKey;

    let signing_key = SigningKey::from_bytes(seed);
    let pubkey = signing_key.verifying_key();
    let pubkey_b58 = bs58::encode(pubkey.as_bytes()).into_string();

    let suffix_ok = suffix.is_empty() || pubkey_b58.ends_with(suffix);
    if !suffix_ok {
        return None;
    }

    let prefix_idx = if prefixes.is_empty() {
        0
    } else if let Some(idx) = prefixes.iter().position(|p| pubkey_b58.starts_with(p.as_str())) {
        idx
    } else {
        return None;
    };

    let mut keypair_bytes = Vec::with_capacity(64);
    keypair_bytes.extend_from_slice(seed);
    keypair_bytes.extend_from_slice(pubkey.as_bytes());
    Some((prefix_idx, pubkey_b58, keypair_bytes))
}
