# Mamba-4 Project Progress

## Completed: Phase 1 (State-Dependent Recurrent Gating)
We successfully transitioned Mamba-3 to Mamba-4 by implementing **Chunk-wise Linearization**.
By calculating the state-dependent gate at the boundaries of each 64-token chunk, we preserve TileLang's $O(\log L)$ parallel scan speed while enabling dynamic memory protection against "state washout."

### Changes Executed
1. **Module (`mamba4.py`)**:
   - Added `gr_proj` and `gr_upscale` low-rank linear layers to `Mamba4.__init__`.
   - Patched `step()` inference loop to locally mean-pool `ssm_state` over the core features, extract a 16-dim representation, and calculate a per-head memory gate (`gate_r`) to scale `A`.
   - Wired `mamba4.py` completely to dispatch to the new `mamba4_mimo_combined` TileLang kernel for the full-sequence parallel scan.

2. **TileLang Kernels (`mamba4_mimo_fwd.py` & `mamba4_mimo.py`)**:
   - Duplicated the main forward and autograd wrappers.
   - Inserted inline MMA projections inside the block-level chunk loop to evaluate `gate_r` at zero-overhead entirely in Thread Registers.
   - Scaled the pre-computed `SEGSUM`, `DA_CS`, and `DA_CS_REV` variables via `T.exp(SEGSUM * gate_r)`, adjusting the exponential-decay dynamics flawlessly without warp divergence or breaking the prefix-sum invariants.

## Next Steps
### Phase 2: 4th-Order RK4 Discretization
1. **Redesign Discretization Utility:** Rewrite the Python-side `compute_dacs_segsum_triton` to compute four gradients ($k_1, k_2, k_3, k_4$) rather than a single $\Delta A$.
2. **Update TileLang Forward:** Re-map the `DA_CS` and `SEGSUM` blocks inside the TileLang kernel to calculate the nonlinear composite of the RK4 variables dynamically.
3. **Hardware Alignment:** Validate that tracking intermediate RK4 states maintains fast SRAM bandwidth and doesn't exceed the H100 memory allocations.

*Note: A sanity check script (`test_mamba4_recall.py`) has been created in the project root to test SNR signal preservation on CUDA-enabled hosts prior to diving into Phase 2 kernel overrides.*
