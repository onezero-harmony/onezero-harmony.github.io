---
title: "Why FP8 Breaks Gated DeltaNet Training"
date: 2026-12-03T20:24:00+08:00
description: "Training Gated DeltaNet in FP8 causes silent training collapse—not because 8-bit precision is inherently insufficient, but because its WY operator is incompatible with standard dynamic FP8 scaling protocols."
summary: "FP8 training of Gated DeltaNet collapses without NaNs because the WY operator is incompatible with non-power-of-two dynamic FP8 scaling."
draft: false
translationKey: "why-fp8-breaks-gated-deltanet"
tags: ["FP8", "Gated DeltaNet", "AI Systems"]
categories: ["Numerical Precision & Training"]
math: true
---

In recent long-context LLM architectures, linear attention and hybrid models (such as Qwen3.5, Qwen3-Next, and Kimi Linear, built around Gated DeltaNet) are rapidly replacing traditional Softmax Attention; at the same time, FP8 low-precision training is becoming standard practice.

Combining the two, however, turned a seemingly straightforward engineering step—lowering the GDN operators in pretrained `Qwen3.5-0.8B` and `Qwen3.5-2B` (each with 18 Gated DeltaNet layers) from BF16 to FP8—into a severe and stealthy training collapse: at a standard length of `T = 4096`, not a single `NaN` appeared in either forward or backward passes, yet gradient errors grew to $10^{12} \sim 10^{21}$, and the 2B model's validation PPL on real pretraining data quickly deteriorated from `12.87` to `435,984`.

Following the actual debugging order, this post starts from the fundamentals of Gated DeltaNet and its chunkwise parallel implementation in `fla` (Flash Linear Attention), then walks through reproduction, controlled ablation, a near-zero-overhead fix, and the underlying cause—not that 8-bit width itself cannot support linear attention, but that standard non-power-of-two dynamic FP8 scaling conflicts with Gated DeltaNet's core WY matrix structure.

---

## 1. How Gated DeltaNet Works

In standard Softmax Attention, generating each new token requires attending to the Keys and Values of every preceding token, so memory grows linearly with sequence length $T$ and compute scales as $O(T^2)$. Linear attention instead compresses all history into a fixed-size 2D state matrix $S_t \in \mathbb{R}^{D_k \times D_v}$, reducing inference memory to $O(1)$ and compute to $O(T)$.

The simplest form of linear attention only accumulates new key-value pairs:
$$S_t = S_{t-1} + k_t v_t^\top$$
Reading simply computes $q_t^\top S_t$. Without an erasure mechanism, however, keys and values pile up in the same fixed space, old memories interfere with new ones, and capacity quickly saturates.

**DeltaNet** introduces targeted erasure inspired by the classic Delta Rule: before writing a new value $v_t$ along key direction $k_t$, it first reads out the existing memory $S_{t-1}^\top k_t$ in that direction, subtracts a fraction $\beta_t \in (0, 1]$ of it, and then writes the new value:
$$S_t = S_{t-1} - \beta_t k_t (k_t^\top S_{t-1}) + \beta_t k_t v_t^\top = (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$$

**Gated DeltaNet (ICLR 2025)** adds a scalar forget gate $\alpha_t = e^{g_t} \in (0, 1]$ (where $g_t \le 0$ is a learnable log-decay factor):
$$S_t = \underbrace{\alpha_t (I - \beta_t k_t k_t^\top)}_{T_t} S_{t-1} + \beta_t k_t v_t^\top$$

This update combines two complementary memory controls: $\alpha_t$ smoothly decays the entire historical state to free up capacity, while $I - \beta_t k_t k_t^\top$ performs targeted erasure and overwriting along the current key $k_t$.

Crucially, this recurrence comes with a built-in **mathematical contraction property** that guarantees long-sequence stability: because keys are L2-normalized ($\|k_t\|_2 = 1$) and $\alpha_t \in (0, 1]$, $\beta_t \in (0, 1]$, the single-step state transition operator $T_t = \alpha_t (I - \beta_t k_t k_t^\top)$ is a Householder-like contraction matrix whose largest singular value (spectral norm) strictly satisfies:
$$\sigma_{\max}(T_t) \le 1$$
In other words, as the state propagates through time, it is only preserved or damped—never amplified out of thin air—and small numerical perturbations decay over subsequent steps rather than compounding exponentially.

---

## 2. Chunkwise Parallelism & the WY Representation in `fla`

Unrolling the recurrence token-by-token is inherently sequential and underutilizes GPU Tensor Cores. The open-source library **`fla` (Flash Linear Attention)** uses **Chunkwise Parallelism** and the **WY Representation** to turn the serial recurrence into parallel intra-chunk matrix multiplications plus a low-frequency inter-chunk recurrence.

Specifically, a sequence is split into $N_c = T / 64$ chunks of fixed length $C = 64$. Within each 64-token chunk, the 64 sequential Householder updates can be rewritten equivalently as inverting a $64 \times 64$ lower-triangular linear system followed by matrix multiplications.

> If you want to skip the algebra for now, you can leave the collapsible section closed and jump straight to the takeaway and `fla` pipeline below.

<details>
<summary><strong>Expand: Full derivation of the WY representation (from single-step recurrence to unit lower-triangular inverse)</strong></summary>

Consider a single chunk of length $C = 64$ with initial state $S_0 \in \mathbb{R}^{D_k \times D_v}$, and let the intra-chunk cumulative log-decay be $G_t = \sum_{s=1}^t g_s$ (with $G_0 = 0$, so $\alpha_t = e^{g_t} = e^{G_t - G_{t-1}}$).

Rewrite step $t$ as "decay the previous state, then add a corrected value vector $\tilde{v}_t$":
$$S_t = e^{g_t} S_{t-1} + k_t \tilde{v}_t^\top, \qquad \text{where } \tilde{v}_t^\top = \beta_t \big(v_t^\top - e^{g_t} k_t^\top S_{t-1}\big)$$

Unroll $S_{t-1}$ back to the chunk start $S_0$:
$$S_{t-1} = e^{G_{t-1}} S_0 + \sum_{j=1}^{t-1} e^{G_{t-1} - G_j} k_j \tilde{v}_j^\top$$

Substitute this back into the definition of $\tilde{v}_t^\top$ (using $e^{g_t} e^{G_{t-1}} = e^{G_t}$ and $e^{g_t} e^{G_{t-1} - G_j} = e^{G_t - G_j}$):
$$\tilde{v}_t^\top = \beta_t v_t^\top - \beta_t e^{G_t} k_t^\top S_0 - \sum_{j=1}^{t-1} \underbrace{\beta_t (k_t^\top k_j) e^{G_t - G_j}}_{L_{t,j}} \tilde{v}_j^\top$$

Move the summation over $\tilde{v}_j^\top$ to the left-hand side:
$$\tilde{v}_t^\top + \sum_{j=1}^{t-1} L_{t,j} \tilde{v}_j^\top = \beta_t v_t^\top - \big(\beta_t e^{G_t} k_t^\top\big) S_0$$

Stacking rows $t = 1, \dots, C$ into matrix form—where row $t$ of $V_{\text{new}} \in \mathbb{R}^{C \times D_v}$ is $\tilde{v}_t^\top$, and $L_c \in \mathbb{R}^{C \times C}$ is strictly lower-triangular ($L_{t,j}$ for $t > j$, and `0` for $t \le j$)—yields a lower-triangular linear system:
$$(I + L_c) V_{\text{new}} = (\beta_c \odot V_c) - \big((\beta_c \odot e^{G_c}) \odot K_c\big) S_0$$

Because the main diagonal of $L_c$ is all zeros, $I + L_c$ is a **unit lower-triangular matrix** (all `1.0` on the main diagonal), and its inverse
$$A_c = (I + L_c)^{-1}$$
is also strictly a **unit lower-triangular matrix with `1.0` on every diagonal entry**. Left-multiplying both sides by $A_c$ solves for all corrected values in the chunk:
$$V_{\text{new}} = \underbrace{A_c (\beta_c \odot V_c)}_{u_c} - \underbrace{A_c \big((\beta_c \odot e^{G_c}) \odot K_c\big)}_{w_c} S_0 = u_c - w_c S_0$$

Finally, substituting into the chunk-end state $S_C = e^{G_C} S_0 + \sum_{t=1}^C e^{G_C - G_t} k_t \tilde{v}_t^\top$ and letting $K_{\text{dec}}$ have row $t$ equal to $e^{G_C - G_t} k_t^\top$ gives the chunk-level state transition:
$$S_{c+1} = \underbrace{\big(e^{G_{\text{last}}} I - K_{\text{dec}}^\top w_c\big)}_{M_c} S_c + \underbrace{K_{\text{dec}}^\top u_c}_{U_c}$$

</details>

### Key Takeaways & the 4-Stage `fla` Pipeline

The WY reformulation packages 64 sequential updates into two core results:
1. Inside each chunk, we solve for a $64 \times 64$ **unit lower-triangular inverse $A_c = (I + L_c)^{-1}$** (whose 64 diagonal entries are algebraically exact `1.0`s), and use it to form auxiliary matrices $w_c$ and $u_c$;
2. The entire chunk's state transition reduces to a single block-level linear update $S_{c+1} = M_c S_c + U_c$, with chunk transition matrix $M_c = e^{G_{\text{last}}} I - K_{\text{dec}}^\top w_c$. In exact arithmetic, it inherits the same contraction bound:
   $$\sigma_{\max}(M_c) \le 1$$

In `fla/ops/gated_delta_rule/chunk.py`, the forward pass runs as four sequential stages:

```text
Inputs: q, k, v, g, beta
   │
   ▼  Step 1: chunk_local_cumsum
      Compute intra-chunk cumulative log-decay G_c
   │
   ▼  Step 2: chunk_gated_delta_rule_fwd_intra   (Intra-chunk WY preparation)
      Fused L_c → triangular solve A_c = (I + L_c)^{-1} → build w_c, u_c
   │
   ▼  Step 3: chunk_gated_delta_rule_fwd_h       (Inter-chunk state recurrence)
      Update chunk boundary state h and compute v_new = u_c - w_c @ h
   │
   ▼  Step 4: chunk_fwd_o                        (Output synthesis)
      Combine cross-chunk state readout with intra-chunk causal attention → o
```

During the backward pass (`chunk_gated_delta_rule_bwd`), `fla` reuses the saved $A_c$, recomputes $w_c, u_c$ on the fly via `recompute_w_u_fwd`, and backpropagates gradients `dh, dv` and `dq, dk, dw, dg`.

> **Upstream precision fix along the way**: While auditing `fla`, we spotted an accumulation bug in the shared backward kernel `fla/ops/common/chunk_o.py:273`—`b_dg_last += tl.sum(b_h * b_dh)` performed a `64 × 64 = 4096`-element multiply-reduce in input precision (BF16/FP16) before adding to the FP32 accumulator (even overflowing to `inf` in FP16). Changing that line to `tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))` improved single-chunk inner-product accuracy by 259,000× and cut end-to-end `dg` error by 2.3×–3.7× with virtually zero latency change (`-0.17% / +0.08%`). This fix and regression tests were submitted upstream as **[fla PR #1853](https://github.com/fla-org/flash-linear-attention/pull/1853)**.

---

## 3. What Happens When Gated DeltaNet Runs in FP8

To evaluate FP8 on real models and real data, we tested **`Qwen3.5-0.8B`** and **`Qwen3.5-2B`** (18 Gated DeltaNet layers, 288 GDN heads each) on 4× A800-80GB GPUs using **`FineWeb-Edu`** (`T = 4096`, $N_c = 64$ chunks). Using exact **FP64** as ground truth, we compared two precision setups:

* **BF16 (Official Baseline)**: The standard 16-bit floating-point precision used by default in the released models, serving as the normal-behavior control group;
* **FP8 (Dynamic Scaling)**: Because FP8 (E4M3 forward / E5M2 backward) has a narrow dynamic range with a maximum representable value of `448`, direct casting easily overflows or loses precision. Standard FP8 therefore computes a dynamic scale factor `scale = 448 / amax` from the maximum absolute value `amax` of each tensor (per-tensor scaling) or each `64 × 64` tile (2D block scaling), scales values up near `448` before casting to FP8, and divides by `scale` afterward to dequantize.

### 1. Single-Step Forward/Backward Audit: Contraction Broken, Exponential Blow-Up Without NaN

In just a single forward and backward pass at `T = 4096`, FP8 diverges from BF16 by many orders of magnitude:

| Model | Precision Scheme | Max Chunk Spectral Norm | 64-Chunk Product Scale | Max Output Error | Max Gradient Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Qwen3.5-0.8B | BF16 (Official Baseline) | 0.9995 | 10<sup>-0.04</sup> | 2.79 × 10<sup>-3</sup> | 3.63 × 10<sup>-2</sup> |
| Qwen3.5-0.8B | FP8 (Dynamic Scaling) | **2.2499** | **10<sup>14.38</sup>** | **2.02 × 10<sup>12</sup>** | **2.80 × 10<sup>12</sup>** |
| Qwen3.5-2B | BF16 (Official Baseline) | 0.9995 | 10<sup>-0.04</sup> | 2.99 × 10<sup>-3</sup> | 3.59 × 10<sup>-2</sup> |
| Qwen3.5-2B | FP8 (Dynamic Scaling) | **2.8520** | **10<sup>22.20</sup>** | **2.45 × 10<sup>20</sup>** | **1.98 × 10<sup>21</sup>** |

While BF16 strictly preserves $\sigma_{\max}(M_c) \le 0.9995 < 1$, dynamic-scaled FP8 breaks the contraction inequality, pushing the single-chunk spectral norm to `2.25–2.85`. Compounded across 64 chunks, the effective amplification reaches $10^{14} \sim 10^{22}$, producing $10^{12} \sim 10^{21}$ forward and gradient errors. At `T = 8192` (128 chunks), even finer-grained 2D block scaling reaches a spectral norm of `3.2576` on `0.8B` (128-chunk product $10^{37.07}$, 4/18 layers violating) and `1.91` on `2B` (4/18 layers violating).

Most dangerously, this divergence produces **zero `NaN`s**—the corrupted gradients are fed straight into the optimizer.

### 2. Real Continued Pretraining: Rapid Model Collapse

We ran multi-step AdamW continued pretraining on `FineWeb-Edu` (`T = 4096`, 65,536-token validation set). Beyond tracking validation PPL during training, we also switched the trained weights back to exact BF16 for evaluation to verify whether the weights themselves were permanently damaged:

* **`Qwen3.5-0.8B`**: The BF16 baseline stayed smooth at validation PPL `16.28` (peak grad norm `5.32`). Dynamic-scaled FP8 hit a $3.33 \times 10^{17}$ gradient spike, driving validation PPL to `45.29` (peaking at `253.98`), and remained degraded at `41.06` even when evaluated back in BF16—confirming weight corruption.
* **`Qwen3.5-2B`**: The BF16 baseline held steady at `13.21` (peak grad norm `3.71`). Dynamic-scaled FP8 collapsed completely: validation PPL blew up to `435,984`, BF16-evaluated PPL reached `484,539`, and peak gradient norm hit $3.58 \times 10^{18}$.

---

## 4. Isolating the Bug: A 2×2 Ablation Points Straight to WY

To pinpoint which part of Gated DeltaNet triggers the contraction violation and collapse, we split the operator into two independent paths for a 2×2 controlled ablation:
* **Intra-chunk WY path**: $L_c \to A_c = (I + L_c)^{-1} \to (w_c, k_{\text{dec}})$;
* **Inter-chunk state recurrence path**: $h_c, v_{\text{new}}, dh_c, dv_c$.

Using identical initial weights, data order, and AdamW hyperparameters, we reran continued pretraining on `FineWeb-Edu`:

| Model | Precision Config | Max Chunk Spectral Norm | Peak Grad Norm | Val PPL | BF16-Eval PPL |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Qwen3.5-0.8B | BF16 Baseline | 0.9996 | 5.32 | 16.28 | 16.28 |
| Qwen3.5-0.8B | Full FP8 (WY FP8 + Recurrence FP8) | 3.3586 | 3.33 × 10<sup>17</sup> | 45.29 | 41.06 |
| Qwen3.5-0.8B | Protect Recurrence Only (WY FP8 + Rec. FP32) | 3.4985 | 5.74 | 17.28 | 16.64 |
| Qwen3.5-0.8B | **Protect WY Only (WY FP32 + Rec. FP8)** | **0.9997** | **5.31** | **16.31** | **16.28** |
| Qwen3.5-2B | BF16 Baseline | 0.9995 | 3.71 | 13.21 | 13.21 |
| Qwen3.5-2B | Full FP8 (WY FP8 + Recurrence FP8) | 3.4308 | 3.58 × 10<sup>18</sup> | 435,984 | 484,539 |
| Qwen3.5-2B | Protect Recurrence Only (WY FP8 + Rec. FP32) | 2.6924 | 3.98 | 13.51 | 13.29 |
| Qwen3.5-2B | **Protect WY Only (WY FP32 + Rec. FP8)** | **0.9995** | **3.90** | **13.25** | **13.23** |

The ablation isolates the culprit cleanly:
* Promoting only the inter-chunk recurrence to FP32 does **not** fix contraction breaking: spectral norms still reach `2.69–3.50` (64-chunk product $10^{21.9} \sim 10^{27.2}$), and validation PPL still degrades;
* Conversely, **promoting only the WY path to high precision**—even while keeping `Q, K, V, dO` and the entire cross-chunk recurrence `h, dh, v_new, dv` in the coarsest per-tensor FP8—immediately eliminates all contraction violations (`0.9995–0.9997`). On `0.8B`, BF16-eval PPL recovers from `41.06` to `16.28` (matching the BF16 baseline); on `2B`, it recovers from `484,539` to `13.23` (virtually identical to the `13.21` baseline).

---

## 5. The WY Fix: Compute & Memory Overhead Analysis

The engineering fix is straightforward: keep the dominant linear projections, FFNs, and GDN's outer/recurrence paths in FP8, and **keep only the intra-chunk WY path ($L_c \to A_c=(I+L_c)^{-1} \to w_c, k_{\text{dec}}$) in high precision (FP32/BF16)**.

Both the compute and memory costs are negligible:

### 1. Compute Overhead: `< 1%` of Total FLOPs
The WY path only inverts one $64 \times 64$ lower-triangular matrix and forms $w_c, u_c$ per 64 tokens—less than 1% of network FLOPs compared to the projection GEMMs and FFNs. Moreover, inside `fla`'s fused `chunk_gated_delta_rule_fwd_intra` kernel, the triangular solve already executes in high precision in on-chip registers and SRAM, so preserving its precision barely affects end-to-end throughput.

### 2. Memory Overhead: Nearly Zero (Optionally Strictly `0 MB`)
Looking at how `fla` actually manages activations:
* **Temporary $w_c, u_c$ are never stored for backward**: `fla` frees them immediately after the forward pass and recomputes them via `recompute_w_u_fwd` during backward;
* **Only the small matrix $A_c$ crosses forward → backward**: its shape is `[B, T, H, 64]`, half the size of a single `K` or `V` tensor (`head_dim = 128`). For `Qwen3.5-0.8B / 2B` (`H = 16, T = 4096, B = 1`), one layer's `A_c` has `4.19M` elements: `4 MB` in FP8, `8 MB` in BF16 (`+4 MB`/layer), or `16 MB` in FP32 (`+12 MB`/layer)—tiny relative to full-model activations, weights, and optimizer states;
* **Strict `0 MB` extra memory option**: because $A_c$ accounts for `< 1%` FLOPs, memory-constrained setups can simply recompute $A_c$ from saved `k, beta, g` in the backward pass, reducing extra persistent memory to strictly `0 MB`.

---

## 6. Digging Deeper: Why Is BF16 Rock-Solid While FP8 Collapses?

At this point we have a `< 1%` FLOPs fix, but a deeper question remains: BF16 is also a low-precision format (only 7 mantissa bits)—why doesn't it suffer from the same instability?

### 1. Stress Test: BF16 Stays Stable All the Way from 4K to 128K

To check whether BF16 merely hides slower error accumulation at 4K, we pushed `Qwen3.5-0.8B` up to **`T = 128K` (2,048 consecutive chunks)** and ran 32K and 64K Needle-in-a-Haystack tests (at 10% depth):
* At `T = 128K`, official `fla` BF16 achieved PPL `15.591`, closely matching exact FP32 (`15.589`); mean absolute log-prob difference `mean|log_p_diff| = 0.0242`, essentially flat versus `0.0227` at `T = 4K`, with no length-dependent drift;
* Both 32K and 64K Needle-in-a-Haystack tests retrieved the exact target number `749281`.

BF16 maintains $\sigma_{\max}(M_c) \le 0.9996 < 1$ throughout, so rounding errors are continuously damped across chunks. Ordinary zero-mean rounding noise cannot push spectral norms monotonically up to `2.85–3.43` in just 64 chunks—FP8 must contain a **systematic one-sided bias**.

### 2. Tensor-by-Tensor Dissection: Non-Power-of-Two Scaling Corrupts the Diagonal `1.0`s

Comparing FP8 against FP64 element-by-element on **`L18`** (the first layer to diverge) revealed the exact trigger chain.

Recall the WY core matrix $A_c = (I + L_c)^{-1}$: as a $64 \times 64$ unit lower-triangular matrix, **all 64 entries on its main diagonal are algebraically exact `1.0`**. Those 64 exact `1.0`s are what maintain exact Householder cancellation and keep $\sigma_{\max}(M_c) \le 1$.

Under standard dynamic-scaled FP8 (`scale = 448.0 / amax`), quantizing $A_c$ triggers the following chain reaction:

1. In layer `L18`, a few off-diagonal entries of $A_c$ slightly exceed `1.0`, pulling the block/tensor maximum to:
   $$\mathrm{amax}(A_c) \approx 1.035$$
2. The protocol computes a real-valued scale factor:
   $$\mathrm{scale} = \frac{448.0}{1.035} \approx 432.85$$
3. After scaling, **all 64 exact `1.0`s** on the main diagonal map to:
   $$1.0 \times 432.85 = \mathbf{432.85}$$
4. Near the top of the FP8 `E4M3` grid (`[256, 448]`), the step size is `32`. The two largest representable values are **`416`** and **`448`**, whose round-to-nearest-even (RNE) midpoint is **`432`**.
5. Because `432.85 > 432`, **all 64 diagonal entries round upward in unison to `448`**. Dividing back by `scale` upon dequantization inflates the entire diagonal from `[1.0, 1.0, ..., 1.0]` to:
   $$\hat{A}_{ii} = \frac{448}{448 / 1.035} = \mathbf{1.035} \qquad (\forall\, i = 1, \dots, 64)$$

```text
Top of the FP8 E4M3 grid (step size = 32):
   ... ────── [416] ──────── | ──────── [448]
                         midpoint=432  ▲
                                       │
                  64 diagonal 1.0s × (448 / 1.035) = 432.85
                  All cross midpoint 432 and round UP to 448 together
                  After dequantization: diag(A) inflates from 1.000 → 1.035 (+3.5%)
```

This is no longer random noise that cancels out—it is a **coherent +3.5% one-sided inflation across the entire main diagonal**. It breaks the exact cancellation of the WY representation, pushes $\sigma_{\max}(M_c)$ above `1.0`, and explodes exponentially across $N_c$ chunks.

By contrast, **BF16 never suffers from this** because it is a native IEEE floating-point format whose implicit scaling is always a power of two: whether neighboring elements are `1.035` or much larger, **`1.0` (and every $2^k$) is always an exact zero-error grid point in BF16**, immune to shifts caused by another element's `amax`.

### 3. Proof by Counter-Experiment: Switching to Power-of-Two Scaling (OCP MXFP8)

This mechanism yields a sharp, testable prediction: the root cause is the **non-power-of-two real scale factor (`scale = 448 / amax`)** clashing with the unit diagonal `1.0`. If we keep the 8-bit `E4M3` format unchanged and switch only the scaling rule to **OCP MXFP8's power-of-two shared exponent scaling (E8M0 `pow2` scale)**:
$$\mathrm{scale} = 2^{\lfloor \log_2(448 / \mathrm{amax}) \rfloor}$$

When `amax = 1.035`, $\mathrm{scale} = 2^8 = 256$. All 64 diagonal `1.0`s scale to `256.0`, landing squarely on an exact `E4M3` grid point—so `diag(A)` dequantizes back to `1.000000` with zero error.

Re-testing on the worst-diverging layer (`Qwen3.5-0.8B`, `L18`):

| FP8 Scaling Protocol (Layer L18) | Dequantized Diagonal | Max Chunk Spectral Norm | 64-Chunk Product Scale | Outcome |
| :--- | :---: | :---: | :---: | :--- |
| Non-Power-of-Two (`448 / amax`) | 1.035 (uniformly inflated) | 2.25 / 3.26 | 10<sup>14.38</sup> / 10<sup>37.07</sup> | Contraction broken, exponential blow-up |
| **Power-of-Two (OCP MXFP8)** | **1.000 (exact)** | **0.9989** | **10<sup>-0.35</sup>** | **Contraction bound fully restored** |

Without adding a single bit of precision, merely switching from non-power-of-two to power-of-two scaling collapses the `2.25` ($10^{14.38}$) blow-up right back down to `0.9989` ($10^{-0.35}$).

---

## 7. Takeaways

Putting everything together, the compatibility between FP8 and Gated DeltaNet boils down to three conclusions:

1. **The real conflict is non-power-of-two dynamic FP8 scaling**: Chunkwise Gated DeltaNet's WY matrix $A_c = (I + L_c)^{-1}$ relies on an exact `1.0` main diagonal to maintain $\sigma_{\max}(M_c) \le 1$. Under `scale = 448 / amax`, a tiny off-diagonal overshoot pushes all 64 diagonal entries coherently upward to the next grid tick, triggering silent, NaN-free exponential collapse.
2. **Two complementary fixes**:
   * **Protocol level**: Use strict **power-of-two shared-exponent FP8 scaling (such as OCP MXFP8 / E8M0 block scaling)** so `1.0` and all powers of two round-trip with zero error;
   * **Operator level**: Inside existing FP8 pipelines, keep the **`< 1%` FLOPs** **WY path in high precision (FP32/BF16)** (with virtually zero memory overhead, or strictly `0 MB` via backward recomputation) to recover BF16-level training accuracy without sacrificing throughput.
3. **Residual errors & engineering practice**: Even after power-of-two scaling fixes contraction breaking, the decay-gate backward gradient `dg` still involves heavy cancellation between positive and negative terms, where 2–3 mantissa bits in E4M3/E5M2 can introduce per-head relative error on a few slow-decay heads (though without causing end-to-end collapse). This aligns with production framework choices—for instance, NVIDIA Transformer Engine 2.19/2.20 skips FP8 autocast on GDN recurrence layers by default. Pairing power-of-two FP8 on the dominant GEMMs with high-precision WY (`< 1%` compute) and accurate reductions (such as our zero-overhead `fla` fix in [PR #1853](https://github.com/fla-org/flash-linear-attention/pull/1853)) offers the best balance of speed and numerical stability.

---

## Citation

If you find this post helpful in your research or engineering work, please cite it as:

```bibtex
@misc{chen2026fp8gdn,
  title  = {Why FP8 Breaks Gated DeltaNet Training},
  author = {Chen, Xiangwei and Shi, Changlin},
  year   = {2026},
  month  = dec,
  url    = {https://onezero-harmony.github.io/posts/why-fp8-breaks-gated-deltanet/}
}
```
