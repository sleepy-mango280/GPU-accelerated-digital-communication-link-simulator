# GPU-accelerated digital communication link simulator

Simulating noisy radio links on the GPU: modulation, error-correcting codes, and bit-error-rate curves with CUDA and Python.

The simulator sends random bits through a complete digital link, counts how many arrive wrong, and plots the
**bit error rate (BER)** against the signal-to-noise ratio **Eb/N0**. Every stage is a Numba CUDA kernel. Data
stays on the GPU from bit generation to error counting, so millions of bits per SNR point take very little
time. Each GPU stage also has a NumPy reference implementation, used for testing and as a CPU
baseline. Simulated curves are checked against closed-form theory.

## Block diagram

```mermaid
flowchart LR
    A[random bits<br/>bits.py] --> B[encoder<br/>codes.py]
    B --> C[modulator<br/>modulation.py]
    C --> D((AWGN channel<br/>channel.py))
    D --> E[demodulator<br/>modulation.py]
    E --> F[decoder<br/>codes.py]
    F --> G[error count<br/>bits.py]
    A -. reference bits .-> G
    G --> H[BER vs Eb/N0<br/>plots.py]
    T[theory.py<br/>Q-function] --> H
```

```
bits ─► encoder ─► modulator ─► (+ noise) ─► demodulator ─► decoder ─► bits'
  └───────────────────────── compare: BER = errors / bits ──────────────┘
```

## Setup

Requires Python 3.10+. For real GPU runs you also need an NVIDIA GPU with a working driver and CUDA toolkit.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# numba >= 0.62, or the newest CUDA toolkits, need NVIDIA's package as well:
pip install "numba-cuda[cu12]"
```

Check that Numba can see the GPU:

```bash
python -c "from numba import cuda; cuda.detect()"
```

## Usage

```bash
python main.py --mod bpsk --code none --snr 0 10 --bits 1e7
python main.py --mod bpsk --code hamming --snr 0 12 --bits 1e7
```

| Option | Meaning | Default |
|---|---|---|
| `--mod` | modulation (`bpsk`) | `bpsk` |
| `--code` | channel code (`none`, `hamming`) | `none` |
| `--snr START STOP` | Eb/N0 range in dB, inclusive | `0 10` |
| `--step` | Eb/N0 step in dB | `1` |
| `--bits` | information bits per SNR point (accepts `1e7`) | `1e6` |
| `--seed` | base random seed | `1234` |
| `--blocks`, `--threads` | CUDA launch grid | `256 256` |
| `--out` | output directory | `results/` |
| `--cpu` | use the NumPy reference instead of CUDA | off |
| `--cudasim` | run the CUDA kernels on Numba's CPU simulator | off |

Each run prints a table of simulated vs theoretical BER and writes `results/ber_<mod>_<code>.csv` and `.png`.
Plots for a coded link also show the uncoded theory curve, so the coding gain can be read off directly.
Results are reproducible: each SNR point gets its own seed derived from `(seed, Eb/N0)`.

### Running without a GPU

At startup the program checks for a CUDA device. If there is none, it exits with an explanation. Two
fallbacks are available:

- `--cpu` runs the NumPy reference implementation. It is fast and good for checking the math.
- `--cudasim` runs the *same CUDA kernel code* on Numba's simulator (`NUMBA_ENABLE_CUDASIM=1`). It checks the
  kernel logic but is very slow (~20k bits in 40 s), gives no speedup, and does not compile the kernels
  for real GPU hardware.

The results below were produced with the NumPy reference. Running the kernels on the simulator gives
outputs identical to the reference for every stage.

## Tests

```bash
pytest
```

The suite covers the bit utilities, modulation, the Q-function and noise scaling, Hamming(7,4) (including
every single-bit error in every codeword), and end-to-end BER against theory. GPU tests run on the real
device when an NVIDIA driver is present. Otherwise `tests/conftest.py` switches them to the CUDA simulator.
On the simulator the suite takes about 40 s.

## Results

### Uncoded BPSK over AWGN

`python main.py --cpu --mod bpsk --code none --snr 0 10 --bits 1e7`

![BPSK BER vs Eb/N0](results/ber_bpsk_none.png)

| Eb/N0 (dB) | bits | errors | simulated BER | theory Q(√(2Eb/N0)) | sim / theory |
|---:|---:|---:|---:|---:|---:|
| 0 | 10,000,000 | 786,747 | 7.867e-02 | 7.865e-02 | 1.000 |
| 2 | 10,000,000 | 375,005 | 3.750e-02 | 3.751e-02 | 1.000 |
| 4 | 10,000,000 | 124,489 | 1.245e-02 | 1.250e-02 | 0.996 |
| 6 | 10,000,000 | 23,763 | 2.376e-03 | 2.388e-03 | 0.995 |
| 8 | 10,000,000 | 1,878 | 1.878e-04 | 1.909e-04 | 0.984 |
| 10 | 10,000,000 | 42 | 4.200e-06 | 3.872e-06 | 1.085 |

With N errors counted, the relative statistical uncertainty is about 1/√N. That is ±2 % at 8 dB and ±15 %
at 10 dB, so every point agrees with theory. The full sweep is in
[`results/ber_bpsk_none.csv`](results/ber_bpsk_none.csv).

### Hamming(7,4) over BPSK

`python main.py --cpu --mod bpsk --code hamming --snr 0 12 --bits 1e7`

![Hamming(7,4) vs uncoded BPSK](results/ber_bpsk_hamming.png)

| Eb/N0 (dB) | errors | simulated BER | theory (exact) | uncoded theory |
|---:|---:|---:|---:|---:|
| 0 | 1,191,125 | 1.191e-01 | 1.192e-01 | 7.865e-02 |
| 4 | 159,798 | 1.598e-02 | 1.604e-02 | 1.250e-02 |
| 6 | 23,105 | 2.311e-03 | 2.325e-03 | 2.388e-03 |
| 8 | 1,209 | 1.209e-04 | 1.169e-04 | 1.909e-04 |
| 10 | 12 | 1.200e-06 | 1.176e-06 | 3.872e-06 |

At low SNR the code does *worse* than no code. Spending 3 of every 7 bits on parity lowers the energy per
coded bit by 10·log₁₀(7/4) = 2.4 dB, and with many errors per block the decoder cannot keep up. The curves
cross at **5.9 dB**. Above that, single-error correction wins. The **coding gain** is 0.41 dB at BER 1e-5
and 0.47 dB at 1e-6, rising toward 0.5 dB at lower error rates. That is modest, as expected for a short
hard-decision code. With 1e7 bits, 11–12 dB produce no errors (the expected BER there is below 1e-7), so
those points are not plotted.

## The math, module by module

### `config.py` — simulation parameters
Holds the default SNR range, bits per point, launch grid and seed. A Monte-Carlo BER estimate needs about
100/BER bits for ~10 % accuracy, so `--bits` sets how far down the curve results can be trusted.

### `gpu.py` — launch geometry and random numbers
Kernels use a fixed grid of B × T threads with **grid-stride loops**: thread *t* handles elements
*t*, *t* + BT, *t* + 2BT, … Because the grid is fixed, each thread owns one **xoroshiro128+** state
(`numba.cuda.random`). Each state is the previous one jumped ahead by 2⁶⁴ steps, so the streams never overlap.

### `bits.py` — bits and error counting
Text is UTF-8 encoded and unpacked MSB-first, one bit per `uint8`. Random bits are `u < 0.5` with
`u ~ U[0,1)`. Error counting is a reduction: each thread counts mismatches in its slice, then does one atomic add.

### `modulation.py` — bits ↔ symbols
A constellation is a table of M = 2ᵏ points indexed by bit label. The modulator reads k bits as a label and
looks up the point. The demodulator picks the **nearest point**, argminₘ |r − sₘ|². That is the
maximum-likelihood decision for AWGN with equally likely symbols. Tables are scaled to unit average energy.
BPSK maps 0 → +1 and 1 → −1.

### `channel.py` — additive white Gaussian noise
Each unit-energy symbol carries k coded bits, and each coded bit carries R information bits, so
**Eb = 1/(kR)**. For Eb/N0 = γ (linear), N0 = Eb/γ. Complex AWGN puts variance N0/2 on each of I and Q:

  σ = √(1 / (2kRγ))

For uncoded BPSK (k = R = 1) a bit is wrong when the noise exceeds 1, so P_b = Q(1/σ) = Q(√(2γ)).

### `theory.py` — Q-function by numerical integration
Q(x) = P(N(0,1) > x) is evaluated with **Craig's formula**, which has a finite range:

  Q(x) = (1/π) ∫₀^{π/2} exp(−x² / (2 sin²θ)) dθ,  x ≥ 0

It is computed as a midpoint Riemann sum on the GPU. One block handles each x, and its threads split the
θ slices and atomically add their partial sums. The integrand is smooth, so 2048 slices match `erfc` to
~1e-15. Theory curve: BPSK P_b = Q(√(2Eb/N0)).

### `codes.py` — channel codes
A common interface for codes that map k information bits to n coded bits (rate R = k/n), with
`encode`/`decode` on both CPU and GPU. `none` is the identity code, for uncoded transmission.

### `hamming.py` — Hamming(7,4)
A single-error-correcting code built from mod-2 matrices. With P = [[1,1,0],[1,0,1],[0,1,1],[1,1,1]]:

  G = [ I₄ | P ] (4 × 7),  H = [ Pᵀ | I₃ ] (3 × 7),  codeword c = mG mod 2

Since GHᵀ = P + P = 0 (mod 2), every codeword has syndrome s = Hrᵀ = 0. A single error in position j makes
the syndrome equal to column j of H. The seven columns are the seven distinct nonzero 3-bit vectors, so the
syndrome names the bit to flip. The code is systematic, so the first four bits of the corrected word are the
message. Minimum distance is 3: one error per block is always corrected, two or more are not.

On the GPU, one thread encodes or decodes one block in a grid-stride loop. G, H and the syndrome → position
table sit in device memory.

**Theory.** Each coded bit carries R = 4/7 information bits, so it sees Eb/N0 reduced by 10·log₁₀(7/4) and
errs with p = Q(√(2R·Eb/N0)). The code is linear and the channel is symmetric, so the exact post-decoding BER
follows from assuming the all-zero codeword and summing over all 2⁷ error patterns e:

  P_b = Σₑ p^{w(e)} (1 − p)^{7 − w(e)} · (info bits wrong after decoding e) / 4

For small p this is ≈ 9p². The 21 double-error patterns leave 36 wrong info bits in total, spread over
4 info bits.

### `link.py` — the Monte-Carlo pipeline
Streams the bits for each SNR point through encode → modulate → AWGN → demodulate → decode in chunks. Each
chunk holds a whole number of codewords and symbols. On the GPU the only per-chunk transfer to the host is
the error count.

### `plots.py` — figures
Semilog BER plots: simulated points as markers, theory as lines. Points with zero errors are left out,
because they cannot be drawn on a log axis.

## Project layout

```
├── main.py          CLI entry point
├── config.py        defaults: SNR range, bits, grid, seed
├── gpu.py           CUDA check, simulator switch, grid, RNG states
├── bits.py          text <-> bits, random bits, error counting
├── modulation.py    constellation tables, modulate / nearest-point demodulate
├── channel.py       Eb/N0 -> sigma, AWGN kernel
├── codes.py         channel-code interface and registry
├── hamming.py       Hamming(7,4) encode / syndrome decode, exact BER
├── link.py          end-to-end pipeline and BER estimation
├── theory.py        Q-function (GPU Riemann sum), theoretical BER
├── plots.py         BER plots
├── tests/           pytest suite (runs on the CUDA simulator without a GPU)
└── results/         generated CSVs and PNGs
```

## License

MIT. See [LICENSE](LICENSE).
