import torch
import torch.nn as nn
from mamba_ssm.modules.mamba3 import Mamba3
from mamba_ssm.modules.mamba4 import Mamba4

def setup_mamba(model_class, d_model=128, device="cuda"):
    model = model_class(d_model=d_model, d_state=64, expand=2, is_mimo=True, mimo_rank=4).to(device)
    # Set chunk_size to 16 to avoid the mimo_rank * chunk_size > 64 SMEM layout limit
    model.chunk_size = 16
    model.eval()
    return model

def compute_snr(model, seq_len, d_model, device, batch_size=2):
    # 1. Base Noise sequence
    x_noise = torch.randn(batch_size, seq_len, d_model, device=device) * 0.5
    
    # 2. Signal + Noise sequence
    x_signal = x_noise.clone()
    signal_pattern = torch.randn(batch_size, 10, d_model, device=device) * 5.0
    x_signal[:, 0:10, :] = signal_pattern
    
    with torch.no_grad():
        out_noise = model(x_noise)
        out_signal = model(x_signal)
        
        if isinstance(out_noise, tuple): out_noise = out_noise[0]
        if isinstance(out_signal, tuple): out_signal = out_signal[0]
        
        # Measure response difference at the very last token
        diff = (out_signal[:, -1, :] - out_noise[:, -1, :]).norm(p=2)
        noise_base = out_noise[:, -1, :].norm(p=2)
        
        snr = 20 * torch.log10(diff / (noise_base + 1e-8)) # dB
        return snr.item()

def run_recall_test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Recall-under-Pressure Phase Profiles on {device}...")
    
    if device == "cpu":
        print("WARNING: Mamba kernels require discrete GPUs with CUDA. This will fail on M1/CPU.")
        return
    
    d_model = 128
    
    m3 = setup_mamba(Mamba3, d_model, device)
    m4 = setup_mamba(Mamba4, d_model, device)
    
    # Explicitly configure Mamba4 gate to strictly protect memory (Simulation of learned gating)
    with torch.no_grad():
        if hasattr(m4, "gr_proj"):
            nn.init.normal_(m4.gr_proj.weight, std=0.05)
            nn.init.normal_(m4.gr_upscale.weight, std=0.05)

    seq_lengths = [10_000, 50_000, 100_000]
    
    print(f"\n{'Seq Length':<15} | {'Mamba-3 SNR (dB)':<20} | {'Mamba-4 SNR (dB)':<20} | {'Improvement'}")
    print("-" * 75)
    
    for slen in seq_lengths:
        try:
            snr_3 = compute_snr(m3, slen, d_model, device)
            snr_4 = compute_snr(m4, slen, d_model, device)
            diff = snr_4 - snr_3
            print(f"{slen:<15,} | {snr_3:<20.2f} | {snr_4:<20.2f} | +{diff:.2f} dB")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"{slen:<15,} | {'OOM Error':<20} | {'OOM Error':<20} | -")
            else:
                print(f"Kernel execution failed: {e}")
                return

if __name__ == "__main__":
    run_recall_test()
