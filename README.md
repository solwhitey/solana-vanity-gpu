# solana-vanity-gpu

The fastest GPU-accelerated Solana vanity address generator. Supports **CUDA** (NVIDIA) and **Metal** (Apple Silicon) backends, with a CPU fallback for any platform.

- **Highest throughput CUDA implementation** for Solana vanity address generation — 174M keys/sec per RTX 5090, 145M keys/sec per RTX 4090
- **Only Solana vanity keygen with native Apple Silicon GPU support** via Metal compute shaders (M1/M2/M3/M4)
- **Automatic multi-GPU** — detects and uses all available NVIDIA GPUs in parallel
- Generates Ed25519 keypairs with Base58 prefix and suffix matching
- Cryptographically secure key generation (CSPRNG + CPU-side verification of all GPU results)

**Benchmarks:**
| Backend | Keys/sec (per GPU) | Keys/sec (multi-GPU) |
|---|---|---|
| CUDA (RTX 5090) | 174M | 1795M (10 GPUs) |
| CUDA (RTX 4090) | 145M | 1160M (8 GPUs) |
| CUDA (H100 80GB) | 114M | 910M (8 GPUs) |
| CUDA (RTX 3090) | 58M | — |
| CUDA (A100 80GB) | 57.5M | — |
| Metal (M3 Max) | 15-17M | — |
| CUDA (Jetson Orin NX) | 3.6M | — |
| CPU (16 threads) | 1.1M | — |
| solana-keygen (CLI) | ~500K | — |

## Requirements

**CUDA mode (`--cuda`):**
- Linux with NVIDIA GPU (RTX 4090, RTX 5090, etc.)
- NVIDIA driver + CUDA toolkit 12.8
- Rust toolchain (`rustup`)
- See [INSTALL.md](INSTALL.md) for full setup instructions

**Metal mode (default on macOS):**
- macOS with Apple Silicon (M1/M2/M3/M4)
- Xcode Command Line Tools (`xcode-select --install`)
- Rust toolchain (`rustup`)

**CPU mode (`--cpu`):**
- Any platform with Rust toolchain

## Build

```bash
# macOS (Metal)
cargo build --release

# NVIDIA GPU (CUDA)
CUDA_ARCH=compute_89 cargo build --release --features cuda   # RTX 4090
CUDA_ARCH=compute_100 cargo build --release --features cuda  # RTX 5090
```

## Usage

```bash
# CUDA mode (NVIDIA GPUs)
./target/release/solana-vanity-gpu --cuda --prefix SoL

# Metal mode (macOS, default)
./target/release/solana-vanity-gpu --prefix SoL

# Find an address ending with "pump"
./target/release/solana-vanity-gpu --cuda --suffix pump

# Both prefix and suffix
./target/release/solana-vanity-gpu --cuda --prefix AA --suffix zz

# CPU mode (works on any platform)
./target/release/solana-vanity-gpu --prefix SoL --cpu

# CPU mode with custom thread count
./target/release/solana-vanity-gpu --prefix SoL --cpu --cpu-threads 8
```

Keypairs are saved to the `keys/` directory in Solana CLI-compatible JSON format (64-byte array: 32-byte secret + 32-byte public key). You can import them directly:

```bash
solana-keygen pubkey keys/SoLxxxxx.json
solana config set --keypair keys/SoLxxxxx.json
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--prefix <STR>` | `""` | Case-sensitive Base58 prefix to match |
| `--suffix <STR>` | `""` | Case-sensitive Base58 suffix to match |
| `--cuda` | | Use CUDA backend (NVIDIA GPUs, auto-detects all GPUs) |
| `--cpu` | | Use CPU backend (portable, works on any platform) |
| `--cpu-threads <N>` | all cores | Number of CPU threads (only with `--cpu`) |
| `--threads <N>` | `256` | Number of GPU threadgroups |
| `--attempts <N>` | `128` | Attempts per thread per dispatch |
| `--gpu-duty <1-100>` | adaptive | GPU duty cycle percentage (see [Thermal Throttling](#thermal-throttling)) |
| `--profile` | | Run profiling mode to measure per-stage GPU costs |
| `--verify-rate` | | Verify GPU correctness against CPU (single dispatch) |
| `--no-filter` | | Disable byte-range pre-filter optimization |

## Difficulty Estimates

The tool displays the exact difficulty for your prefix at startup. Difficulty varies significantly depending on which characters are in your prefix — not just the length.

**Why difficulty varies:** Solana addresses are Base58-encoded Ed25519 public keys (32 bytes). The encoding produces either 43 or 44 character addresses, and the first character is constrained to the range `1`–`H` due to the key space. Prefixes starting with characters early in the Base58 alphabet (like `A`) can appear in both 43 and 44-char addresses, making them easier to find. Prefixes starting with later characters (like `N`, `W`, `z`) can only appear in 43-char addresses, making them significantly harder.

**Example:** an 8-char prefix starting with `A` is ~1 in 128T, but `Saturday` is ~1 in 2,206T — roughly **17x harder** for the same length.

| Prefix | Difficulty | 10x RTX 5090 (~1.7B/s) | 8x RTX 4090 (~1.2B/s) | M3 Max (~16M/s) | solana-keygen (~500K/s) |
|---|---|---|---|---|---|
| `SoL` | ~1 in 195K | instant | instant | instant | <1 second |
| `AAAA` | ~1 in 11.3M | instant | instant | ~1 second | ~23 seconds |
| `pump` | ~1 in 656M | <1 second | <1 second | ~41 seconds | ~22 minutes |
| `AAAAA` | ~1 in 656M | <1 second | <1 second | ~41 seconds | ~22 minutes |
| `AAAAAA` | ~1 in 38B | ~22 seconds | ~33 seconds | ~40 minutes | ~21 hours |
| `AAAAAAA` | ~1 in 2.2T | ~21 minutes | ~31 minutes | ~38 hours | ~51 days |
| `AAAAAAAA` | ~1 in 128T | ~21 hours | ~30 hours | ~92 days | ~8 years |
| `Saturday` | ~1 in 2,206T | ~15 days | ~21 days | ~4.4 years | ~140 years |

Suffix matching has the same difficulty scaling but cannot benefit from the byte-range pre-filter, so it may be marginally slower.

## Thermal Throttling (Metal)

Under sustained 100% GPU load, Apple Silicon will thermally throttle, reducing throughput over time. The severity depends on your machine — MacBook Air (fanless) throttles much harder than Mac Studio. NVIDIA GPUs have their own thermal management and generally don't need duty cycling.

By default, the tool uses **adaptive duty cycling**: it monitors GPU throughput and automatically inserts sleep between dispatches when throttling is detected. The status line shows `duty:XX%` when active.

```bash
# Adaptive (default) — auto-adjusts, no tuning needed
./target/release/solana-vanity-gpu --prefix AAAAA

# Fixed duty cycle — override adaptive with a manual setting
./target/release/solana-vanity-gpu --prefix AAAAA --gpu-duty 80
```

On machines with mild throttling (e.g. M3 Max desktop), the adaptive system stays near 100%. On fanless machines with severe throttling, it reduces duty automatically to maintain sustained performance.

## How It Works

### GPU Mode

1. **Seed generation** — CPU fills a seed buffer with cryptographically random bytes (CSPRNG) once at startup. Seeds carry forward between dispatches via a GPU-side PRNG (double-buffered).

2. **GPU kernel** — Each thread independently:
   - Derives a private scalar from its seed (SHA-512 + Ed25519 clamping)
   - Computes the public key via fixed-base scalar multiplication (6-bit comb method with precomputed table)
   - Compresses the point to 32 bytes (batch Montgomery inversion across 8 keys per thread)
   - Checks a byte-range pre-filter to skip obviously non-matching keys
   - Base58-encodes passing candidates and checks prefix/suffix

3. **Double-buffered dispatch** — Two seed/result buffers alternate: while the GPU processes buffer A, the CPU checks results from buffer B.

4. **CPU verification** — GPU matches are verified on the CPU using `ed25519-dalek` before saving.

### CPU Mode

Each thread generates a random 32-byte seed via OS CSPRNG, then loops: derive keypair using `ed25519-dalek`, check byte-range pre-filter on raw public key bytes, Base58-encode only passing candidates, check prefix/suffix match, increment seed.

### Performance Breakdown (GPU, M3 Max)

| Stage | % of Runtime |
|---|---|
| Scalar multiplication | ~86% |
| Point compression (batch inversion) | ~6% |
| Base58 encoding | ~4% |
| SHA-512 | <1% |
| Prefix/suffix check | <1% |

## Limitations

- **Metal mode: Apple Silicon only** — Intel Macs have Metal support but performance will be poor.
- **Metal: single GPU only** — CUDA mode automatically uses all available NVIDIA GPUs.
- **Single match** — exits after finding the first matching address. Run multiple instances in parallel for faster results on longer prefixes.
- **Base58 character set** — prefix and suffix must only contain valid Base58 characters: `123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz` (no `0`, `O`, `I`, `l`).

## Security

- Private keys are generated from `OsRng` (operating system CSPRNG).
- GPU mode: seeds are CSPRNG-initialized, then derived via GPU-side SHA-512 PRNG. CPU mode: each thread gets an independent CSPRNG seed.
- All GPU-found keypairs are verified on the CPU before saving.
- Generated keypairs are saved to `keys/` which is gitignored by default. **Never commit or share your keypair files.**

## Disclaimer

This software is provided as-is, with no warranty of any kind. The author is not responsible for any loss of funds, compromised keys, or damages resulting from the use of this tool. You are solely responsible for the security and management of any keypairs generated. This is not financial advice, and no endorsement of any particular use case is implied. Use at your own risk.

## License

MIT
