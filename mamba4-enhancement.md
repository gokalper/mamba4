This specification is designed to be a standalone "brain" for an AI coder. It skips the fluff and focuses on the **mathematical delta** and **architectural shifts** required to move from the Mamba-3 code you have to a theoretical **Mamba-4**.

---

# Specification: Project Mamba-4 ("Aletheia")
**Objective:** Develop `mamba4.py` by evolving the Mamba-3 (MIMO + RoPE) architecture into a "State-Aware" recurrent model.
**Core Philosophy:** Shift from **Input-Dependent** gating to **State-Dependent** gating to close the "Reasoning Gap" with Transformers.

---

## Phase 1: State-Dependent Recurrent Gating (Priority: P0)
**Problem:** In Mamba-3, the "forgetting" factor ($\Delta$) and the "input" factor ($B$) are computed solely from the input token $x_t$. This makes the model "forgetful" during complex nested logic.
**Mamba-4 Enhancement:** The state update must be a function of the *current hidden state* $h_{t-1}$.

### Implementation Requirements:
* **Recurrent Gate ($G_r$):** Introduce a small, low-rank linear projection that takes the previous hidden state $h_{t-1}$ and generates a gating signal.
* **Modified Update Equation:** $$h_t = (A \cdot \sigma(G_r(h_{t-1})))h_{t-1} + Bx_t$$
* **Code Change:** Update the `step` function and the `mamba3_mimo` kernel to allow a "read-back" from the `ssm_state` before the update.
* **Goal:** Allow the model to "protect" its memory if the current state is high-value (e.g., in the middle of a code block), regardless of the next input token.



---

## Phase 2: 4th-Order RK4 Discretization (Priority: P1)
**Problem:** Trapezoidal discretization (2nd order) is a linear approximation of a curve. In long sequences, "State Drift" causes the model to lose fine-grained details.
**Mamba-4 Enhancement:** Replace the Trapezoidal rule with a **Runge-Kutta 4 (RK4)** method inside the SSM core.

### Implementation Requirements:
* **The Math:** Instead of two samples ($t$ and $t+1$), calculate four gradients ($k_1, k_2, k_3, k_4$) to define the step.
* **Kernel Integration:** Modify the `angle_dt` and `ADT` logic in the Triton/TileLang kernels.
* **Implicit Convolution:** The "BC-bias" from Mamba-3 should be expanded to accommodate the intermediate RK4 stages.
* **Goal:** Sharpen the "memory" snapshot, allowing for near-perfect reconstruction of data from 100k+ tokens ago.



---

## Phase 3: Dynamic Rank MIMO (Priority: P2)
**Problem:** Mamba-3 uses a fixed `mimo_rank` (e.g., 4) for every token. This wastes 75% of compute on simple tokens like whitespace or punctuation.
**Mamba-4 Enhancement:** Implement **Elastic MIMO Ranks**.

### Implementation Requirements:
* **Router Logic:** Add a "Rank Router" (a single linear layer) that outputs a probability distribution over the available ranks ($R=1$ to $R=4$).
* **Sparsity:** Use a Top-K selection mechanism. If the token is "simple," the kernel only executes Rank 1.
* **Kernel Change:** The `mamba3_mimo_combined` call must handle variable rank indices per token in a batch.
* **Goal:** Increase total throughput by 2x by only using "maximum intelligence" where the data density is high.

---

## Phase 4: Learnable Rotary Synthesis (Priority: P3)
**Problem:** Mamba-3 uses a static `rope_fraction`. This forces every head to use the same ratio of "rotational" vs. "decay" logic.
**Mamba-4 Enhancement:** **Soft-Switching Rotary Heads.**

### Implementation Requirements:
* **Parameter:** Change `self.rope_fraction` from a constant to an `nn.Parameter` of shape `(nheads)`.
* **Activation:** Use a Sigmoid to keep the fraction between $0.1$ and $0.9$.
* **Logic:** Allow the model to specialize: some heads become "Counters" (100% RoPE), while others become "Summarizers" (100% Decay).

---

## Technical Constraints for AI Developer:
1.  **Hardware Alignment:** All kernels must be optimized for **H100/H200** architectures using **TileLang** or **Triton**.
2.  **State Size:** Maintain the Mamba-3 memory footprint by using **Complex-Valued States** efficiently (Real + Imaginary interleaved).
3.  **Backward Compatibility:** `Mamba4` class should inherit or maintain the same API structure as `Mamba3` for drop-in testing in existing pipelines.

---

**Next Step for User:** I can generate the specific **Triton Kernel logic** for the **Phase 1 (State-Dependent Gating)** if you want to start the actual coding process now. Should I do that?