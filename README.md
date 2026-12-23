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
python main.py --mod bpsk --code rs --snr 3 7 --step 0.5 --bits 1e7
python main.py --mod qpsk --code hamming --snr 0 12
python main.py --mod 16qam --code rs --burst --snr 4 16
python main.py --mod qpsk --burst --compare none hamming rs --snr 0 14 --bits 1e7
python main.py --mod 16qam --constellation --snr 14 14
python main.py --demo-text "hello world" --snr 3
python main.py --demo-image --snr 2 8 --step 2
python benchmark.py
```

| Option | Meaning | Default |
|---|---|---|
| `--mod` | modulation (`bpsk`, `qpsk`, `16qam`) | `bpsk` |
| `--code` | channel code (`none`, `hamming`, `rs`) | `none` |
| `--snr DB` or `--snr START STOP` | one Eb/N0 in dB, or an inclusive range | `0 10` |
| `--step` | Eb/N0 step in dB | `1` |
| `--bits` | information bits per SNR point (accepts `1e7`) | `1e6` |
| `--seed` | base random seed | `1234` |
| `--blocks`, `--threads` | CUDA launch grid | `256 256` |
| `--burst` | burst-noise (Gilbert–Elliott) channel instead of plain AWGN | off |
| `--compare CODE …` | run several codes on the same channel, plot them together | — |
| `--constellation` | save a received-constellation scatter at the first SNR | off |
| `--demo-text TEXT` | send a message and print what arrives at each SNR | — |
| `--demo-image [PATH]` | send an image (default: built-in test pattern), save a results grid | — |
| `--out` | output directory | `results/` |
| `--cpu` | use the NumPy reference instead of CUDA | off |
| `--cudasim` | run the CUDA kernels on Numba's CPU simulator | off |

Each run prints a table of simulated vs theoretical BER and writes `results/ber_<mod>_<code>.csv` and `.png`.
Plots for a coded link also show the uncoded theory curve, so the coding gain can be read off directly.
With `--burst` there is no closed-form curve, so the table shows simulation only, and the uncoded AWGN
curve is drawn for reference. `--compare` writes `results/compare_<mod>[_burst].png`.
Results are reproducible: each SNR point gets its own seed derived from `(seed, Eb/N0)`.

The demos run all three codes unless `--code` or `--compare` picks some. At a given SNR every code sees
the same noise draws, so the rows are a like-for-like comparison.

`benchmark.py` times the full link on CPU and GPU from 1e4 to 1e8 bits (`--sizes` to change, `--mod` and
`--code` to pick the link). `--update-readme` rewrites the table below, and `--cpu-only` runs without a GPU.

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
every single-bit error in every codeword), GF(2⁸) field laws checked exhaustively over all elements,
Reed–Solomon (every error count from 0 to 16 corrected, failure reported at 17 and beyond, GPU decoder
identical to the CPU one), Gray coding of QPSK/16-QAM, burst-channel statistics on CPU and GPU, and
end-to-end BER against theory. GPU tests run on the real device when an NVIDIA driver is present.
Otherwise `tests/conftest.py` switches them to the CUDA simulator. On the simulator the suite takes under
a minute.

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

### Reed–Solomon RS(255,223) over BPSK

`python main.py --cpu --mod bpsk --code rs --snr 3 7 --step 0.5 --bits 1e7`

![RS(255,223) vs uncoded BPSK](results/ber_bpsk_rs.png)

| Eb/N0 (dB) | errors | simulated BER | theory | uncoded theory |
|---:|---:|---:|---:|---:|
| 3.0 | 309,304 | 3.093e-02 | 3.087e-02 | 2.288e-02 |
| 4.0 | 180,566 | 1.805e-02 | 1.804e-02 | 1.250e-02 |
| 5.0 | 70,397 | 7.039e-03 | 7.017e-03 | 5.954e-03 |
| 5.5 | 13,035 | 1.303e-03 | 1.283e-03 | 3.862e-03 |
| 6.0 | 496 | 4.959e-05 | 4.333e-05 | 2.388e-03 |
| 6.5 | 18 | 1.800e-06 | 2.349e-07 | 1.400e-03 |

RS(255,223) shows the *waterfall* typical of long codes. It is slightly worse than uncoded below
**5.1 dB**, then the BER falls by four orders of magnitude in 1 dB. The coding gain is **3.4 dB at BER
1e-5**, 4.2 dB at 1e-6 and 5.7 dB at 1e-9. Hamming(7,4) manages 0.4–0.5 dB at the same error rates.

Errors come in clusters, which matters when reading the high-SNR points. The decoder either fixes a whole
255-byte block or gives up on it, and a failed block carries about 17 bit errors. At 6.0 dB the 496 errors
are 31 failed blocks out of 5,606 (theory: ~25). At 6.5 dB the 18 errors are a *single* failed block,
when theory expects 0.13 per 1e7 bits. Seeing at least one has a ~12 % chance, so that point is a lucky
draw, not a disagreement. Trustworthy points further down the curve need far more bits.

### QPSK and 16-QAM over AWGN

`python main.py --cpu --mod qpsk --code none --snr 0 10 --bits 1e7`<br>
`python main.py --cpu --mod 16qam --code none --snr 0 14 --bits 1e7`

| Eb/N0 (dB) | QPSK simulated | QPSK theory | 16-QAM simulated | 16-QAM theory |
|---:|---:|---:|---:|---:|
| 0 | 7.865e-02 | 7.865e-02 | 1.409e-01 | 1.410e-01 |
| 4 | 1.242e-02 | 1.250e-02 | 5.858e-02 | 5.862e-02 |
| 8 | 1.883e-04 | 1.909e-04 | 9.309e-03 | 9.247e-03 |
| 10 | 3.900e-06 | 3.872e-06 | 1.757e-03 | 1.754e-03 |
| 12 | | | 1.402e-04 | 1.387e-04 |
| 14 | | | 2.800e-06 | 2.763e-06 |

Gray QPSK has exactly the BER of BPSK at the same Eb/N0: it is two BPSKs, one on each axis. 16-QAM carries
twice the bits per symbol but needs about 4 dB more Eb/N0 for the same error rate. Full sweeps:
[`ber_qpsk_none.csv`](results/ber_qpsk_none.csv), [`ber_16qam_none.csv`](results/ber_16qam_none.csv).

| QPSK at 10 dB | 16-QAM at 14 dB |
|---|---|
| ![QPSK constellation](results/constellation_qpsk.png) | ![16-QAM constellation](results/constellation_16qam.png) |

The labels show the Gray mapping. Every pair of nearest neighbours differs in exactly one bit, so the most
likely symbol error, to an adjacent point, costs a single bit error.

### Burst noise: Reed–Solomon vs Hamming

`python main.py --cpu --mod qpsk --burst --compare none hamming rs --snr 0 14 --bits 1e7`

![QPSK over a burst channel: none vs Hamming vs RS](results/compare_qpsk_burst.png)

| Eb/N0 (dB) | uncoded | Hamming(7,4) | RS(255,223) |
|---:|---:|---:|---:|
| 6 | 2.772e-03 | 2.705e-03 | 1.545e-04 |
| 7 | 1.177e-03 | 1.037e-03 | 2.500e-06 |
| 8 | 5.627e-04 | 5.015e-04 | 0 |
| 10 | 3.964e-04 | 3.756e-04 | 0 |
| 12 | 3.766e-04 | 3.758e-04 | 0 |
| 14 | 3.801e-04 | 3.910e-04 | 0 |

(0 = no errors in 1e7 bits.) The channel adds bursts of strong interference, 16 bits long on average and
10,000 bits apart. Above ~9 dB the Gaussian noise no longer matters, and both the uncoded link and Hamming
hit an **error floor of 3.8e-4** that no amount of signal power removes. That matches a direct estimate:
0.16 % of bits fall inside a burst, and about 24 % of those are flipped. Hamming gives no help at all,
because a burst puts several errors into each 7-bit word and the code can fix only one.

RS works on bytes. A 16-bit burst damages just 2–3 of a block's 255 bytes, far below the 16 it can
repair, so RS shows **no errors in 1e7 bits from 8 dB up**. The same holds for 16-QAM
(`python main.py --mod 16qam --code rs --burst --snr 4 16`): zero errors at 12–14 dB and 16 dB.
At 15 dB there were 54 errors from a single failed block, out of 5,606. In that block three separate
bursts happened to touch 20 bytes. Coincidences like this set a small residual floor (around 1e-6 with
these burst settings). Interleaving across blocks would push it lower.

### Sending a message

`python main.py --cpu --demo-text "Reed-Solomon fixes bursts that Hamming cannot." --snr 0 8 --step 2`

```
 Eb/N0 dB  code       bit errors  received
      2.0  none         9/368     "Reeu-solomo, fixm� bursts that HammIng canngt."
      2.0  hamming     21/368     "Ree�-Sflg�on �ixes#b}rst�that Hamming(ca.nOtn"
      2.0  rs          11/368     "Reeu-solomo, fixm� burcts that HammI~g canngt."

      4.0  none         6/368     "Reed%Solomon dixes bursts that"HamMing0cannov."
      4.0  hamming      0/368     "Reed-Solomon fixes bursts that Hamming cannot."
      4.0  rs           9/368     "Reed%Sol/mon!dixes cursts that"HamMing0cannov."

      6.0  none         0/368     "Reed-Solomon fixes bursts that Hamming cannot."
      6.0  hamming      2/368     "Reed-Solonon fixes bursts that Hamming cannot."
      6.0  rs           0/368     "Reed-Solomon fixes bursts that Hamming cannot."
```

Below about 5 dB, RS meets more than 16 bad bytes in its block, gives up, and passes the received bytes
through. Its output then looks like the uncoded line, because both saw the same noise. With 368 bits per
message, single runs are noisy: Hamming's 2 errors at 6 dB are bad luck, not a trend.

### Sending an image

`python main.py --cpu --demo-image --snr 2 8 --step 2` (a 96×96 test pattern, 73,728 bits)

![Image over AWGN](results/demo_image_bpsk.png)

`python main.py --cpu --mod qpsk --burst --demo-image --snr 8 14 --step 2`

![Image over a burst channel](results/demo_image_qpsk_burst.png)

On the burst channel, the uncoded and Hamming images keep small scars from the handful of bursts at every
SNR. RS delivers the image intact each time.

### Benchmark

`python benchmark.py --update-readme`

<!-- benchmark:start -->
Full link, BPSK + code `none`, Eb/N0 = 6 dB. CPU: Apple M4 (NumPy). GPU: not measured.

| bits | CPU time | GPU time | CPU Mbit/s | GPU Mbit/s | speedup |
|---:|---:|---:|---:|---:|---:|
| 1e+04 | 0.5 ms | — | 19.7 | — | — |
| 1e+05 | 5.1 ms | — | 19.5 | — | — |
| 1e+06 | 59.5 ms | — | 16.8 | — | — |
| 1e+07 | 722.6 ms | — | 13.8 | — | — |
| 1e+08 | 6.41 s | — | 15.6 | — | — |
<!-- benchmark:end -->

The GPU column needs an NVIDIA GPU. A free Google Colab T4 runtime is enough:
`pip install -r requirements.txt`, then `python benchmark.py --update-readme`.

## Mathematical context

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

- **BPSK:** 0 → +1, 1 → −1.
- **QPSK:** bits b₀b₁ → ((1 − 2b₀) + j(1 − 2b₁)) / √2. Each bit sets the sign of one axis, which is Gray
  by construction.
- **16-QAM:** b₀b₁ picks the I level and b₂b₃ the Q level, each with Gray 4-PAM
  00 → −3, 01 → −1, 11 → +1, 10 → +3. The levels ±1, ±3 have mean energy 5 per axis, 10 per point, so the
  table is divided by √10.

### `channel.py` — AWGN and burst noise
Each unit-energy symbol carries k coded bits, and each coded bit carries R information bits, so
**Eb = 1/(kR)**. For Eb/N0 = γ (linear), N0 = Eb/γ. Complex AWGN puts variance N0/2 on each of I and Q:

  σ = √(1 / (2kRγ))

For uncoded BPSK (k = R = 1) a bit is wrong when the noise exceeds 1, so P_b = Q(1/σ) = Q(√(2γ)).

**Burst noise** uses a Gilbert–Elliott channel, a two-state Markov chain over the symbols. The *good*
state is plain AWGN. In the *bad* state a jammer adds variance σ_J² per dimension (σ_J = 1, i.e. 3 dB
stronger than the signal). The chain switches good → bad with probability p_GB and bad → good with p_BG
per symbol. Time spent in each state is therefore geometric, with mean burst 1/p_BG and mean gap 1/p_GB
symbols, and the long-run bad fraction is p_GB / (p_GB + p_BG). The defaults are set in channel bits
(mean burst 16 bits, mean gap 10,000 bits) and converted per modulation, so bursts cover the same number of
bits whatever the constellation.

The chain is sequential, which does not map directly onto thousands of independent threads. On the GPU
each thread runs the chain over a contiguous segment of 4,096 symbols, in a grid-stride loop over segments,
and starts each segment in the stationary distribution. Every symbol then has exactly the right marginal
probability of being in a burst. The only approximation is that the chain restarts at segment edges, which
are 250× longer than a burst. The CPU reference avoids stepping symbol by symbol: it draws alternating
geometric sojourn lengths and expands them with `np.repeat`.

### `theory.py` — Q-function by numerical integration
Q(x) = P(N(0,1) > x) is evaluated with **Craig's formula**, which has a finite range:

  Q(x) = (1/π) ∫₀^{π/2} exp(−x² / (2 sin²θ)) dθ,  x ≥ 0

It is computed as a midpoint Riemann sum on the GPU. One block handles each x, and its threads split the
θ slices and atomically add their partial sums. The integrand is smooth, so 2048 slices match `erfc` to
~1e-15.

Theory curves (Gray coding, AWGN, γ = Eb/N0):

- **BPSK and QPSK:** P_b = Q(√(2γ)).
- **16-QAM:** two Gray 4-PAMs. Averaging the sign bit and the inner/outer bit over the four levels gives the
  exact result, with x = √(4γ/5) (half the point spacing over σ):

  P_b = ¾ Q(x) + ½ Q(3x) − ¼ Q(5x)

- **Coded curves** feed the coded-bit error rate into the Hamming and RS formulas below. That is exact for
  BPSK and QPSK, whose bit errors are independent. For 16-QAM it is an approximation, because the two bits
  on one axis have different error rates and are correlated.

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

### `galois.py` — arithmetic in GF(2⁸)
Reed–Solomon works on bytes as elements of the finite field GF(256). An element is a polynomial of degree
< 8 over GF(2), stored as its 8 coefficient bits. Products are reduced modulo the primitive polynomial
**x⁸ + x⁴ + x³ + x² + 1 (0x11D)**.

- **Addition** is coefficient-wise mod 2, i.e. XOR. Subtraction is the same operation, and every element
  is its own negative.
- **Multiplication** uses log/antilog tables. Because 0x11D is primitive, α = x (the byte 2) generates all
  255 nonzero elements: α⁰, α¹, …, α²⁵⁴ are distinct and α²⁵⁵ = 1. With EXP[i] = αⁱ and LOG = EXP⁻¹,

  a · b = EXP[LOG[a] + LOG[b]],  a⁻¹ = EXP[255 − LOG[a]],  a / b = EXP[(LOG[a] − LOG[b]) mod 255]

  EXP is stored twice over (510 entries), so the sum of two logs never needs a mod.
- **Polynomials** over GF(256) (coefficients highest degree first) support add, multiply, Horner
  evaluation and long division, which the Reed–Solomon encoder and decoder build on.

The same operations exist as CUDA device functions that take EXP/LOG as device arrays, so an RS kernel can
do field arithmetic per thread. The tests check the tables against a table-free shift-and-XOR multiply
for all 65,536 pairs. They also check a · a⁻¹ = 1 for all 255 nonzero elements, and associativity and
distributivity for all 256³ triples.

### `reed_solomon.py` — RS(255,223)
A systematic Reed–Solomon code over GF(256): 223 message bytes plus 32 parity bytes. It corrects any
**t = 16** byte errors per block, whatever bits inside those bytes are wrong, which makes it strong
against bursts. Byte i of a block is the coefficient of x²⁵⁴⁻ⁱ.

- **Generator:** g(x) = (x − α⁰)(x − α¹)···(x − α³¹).
- **Encoding (polynomial division):** c(x) = m(x)·x³² + (m(x)·x³² mod g(x)). Then c(x) is a multiple of
  g(x) and so vanishes at α⁰…α³¹, and the message bytes appear unchanged. The single-block reference
  divides with `galois.poly_divmod`. The batch and GPU encoders run the same division as a 32-byte shift
  register.
- **Syndromes:** Sⱼ = r(αʲ) for j = 0…31. All zero means no detectable error.
- **Berlekamp–Massey** finds the shortest linear recurrence that generates the syndromes. Its connection
  polynomial is the error locator Λ(x) = Π(1 − Xₖx), whose degree ν is the number of errors.
- **Chien search** tests Λ(α⁻ᵖ) = 0 for all 255 positions p. Each root gives an error location Xₖ = αᵖ.
- **Forney's formula** gives each error value, with Ω(x) = S(x)Λ(x) mod x³²:

  eₖ = Xₖ · Ω(Xₖ⁻¹) / Λ′(Xₖ⁻¹)

  In characteristic 2 the formal derivative Λ′ keeps only the odd-degree terms of Λ.
- **Failure detection:** if ν > 16, or Chien finds fewer than ν roots in the field, or Λ′ vanishes at a
  root, the block has too many errors. The decoder reports failure (status −1) and passes the received
  message bytes through.

On the GPU one thread decodes one block. Syndromes, Λ, Ω and the error list live in per-thread local
arrays, and all field arithmetic uses the `galois.py` device functions.

**Theory.** A coded bit errs with p = Q(√(2R·Eb/N0)), R = 223/255, and a byte with Pₛ = 1 − (1 − p)⁸.
A bounded-distance decoder fails when more than 16 bytes are wrong and then leaves them in place, so

  P_b = Σ_{i=17}^{255} C(255, i) Pₛⁱ (1 − Pₛ)^{255−i} · (i / 255) · (p / Pₛ)

Here i/255 is the fraction of wrong bytes and p/Pₛ the fraction of wrong bits inside a wrong byte. The
sum is done in log space. Miscorrection (landing on a wrong codeword) has probability ≈ 1/16! and is
neglected. A Monte-Carlo check over 10,000 blocks agrees with the formula to 0.1 %.

### `link.py` — the Monte-Carlo pipeline
Streams the bits for each SNR point through encode → modulate → channel → demodulate → decode in chunks. Each
chunk holds a whole number of codewords and symbols. On the GPU the only per-chunk transfer to the host is
the error count.

### `demo.py` — sending real data
Turns a message or an image into bits (UTF-8 text, or 8-bit grayscale pixels), pads them with zeros to a
whole number of codewords and symbols, sends them through the same link the BER sweeps use, and trims the
padding. Text is printed, with control characters from corrupted bytes shown as `·`. Images are drawn in a
grid of codes × SNRs.

### `benchmark.py` — timing
Times `run_point` (random bits through the whole chain, then the error count) on both backends. Kernels
are compiled in a warm-up run first, so JIT time is not counted. Sizes below 1e7 bits take the best of
three runs. The GPU side copies the error count back after each chunk, so the timer stops only once the
device has finished.

### `plots.py` — figures
Semilog BER plots: simulated points as markers, theory as lines. Points with zero errors are left out,
because they cannot be drawn on a log axis. Constellation plots scatter the received symbols around the ideal
points and label each point with its Gray bits.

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
├── galois.py        GF(2^8) arithmetic: log/antilog tables, polynomials, CUDA device functions
├── reed_solomon.py  RS(255,223): encoder, Berlekamp–Massey / Chien / Forney decoder, theory
├── link.py          end-to-end pipeline and BER estimation
├── theory.py        Q-function (GPU Riemann sum), theoretical BER
├── plots.py         BER, constellation and image-grid plots
├── demo.py          text and image sent through the link
├── benchmark.py     CPU vs GPU timing, 1e4 to 1e8 bits
├── tests/           pytest suite (runs on the CUDA simulator without a GPU)
└── results/         generated CSVs and PNGs
```

## License

MIT. See [LICENSE](LICENSE).
