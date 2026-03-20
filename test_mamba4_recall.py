import torch
import torch.nn as nn
import time
import math
from mamba_ssm.modules.mamba3 import Mamba3
from mamba_ssm.modules.mamba4 import Mamba4

def setup_mamba(model_class, d_model=128, device="cuda"):
    model = model_class(d_model=d_model, d_state=64, expand=2, is_mimo=True, mimo_rank=4).to(device)
    model.chunk_size = 16
    model.eval()
    return model

def compute_snr(model, seq_len, d_model, device, batch_size):
    x_noise = torch.randn(batch_size, seq_len, d_model, device=device) * 0.5
    x_signal = x_noise.clone()
    signal_pattern = torch.randn(batch_size, 10, d_model, device=device) * 5.0
    x_signal[:, 0:10, :] = signal_pattern
    
    input_signal_norm = signal_pattern.norm(p=2).item()
    
    with torch.no_grad():
        out_noise = model(x_noise)
        out_signal = model(x_signal)
        
        if isinstance(out_noise, tuple): out_noise = out_noise[0]
        if isinstance(out_signal, tuple): out_signal = out_signal[0]
        
        diff = (out_signal[:, -1, :] - out_noise[:, -1, :]).norm(p=2).item()
        snr_db = 20 * math.log10(diff / (input_signal_norm + 1e-8))
        return snr_db

def benchmark_throughput(model, seq_len, d_model, device, batch_size=4, iters=10):
    x = torch.randn(batch_size, seq_len, d_model, device=device) * 0.5
    
    with torch.no_grad():
        # Warmup
        for _ in range(3):
            _out = model(x)
        torch.cuda.synchronize()
        
        # Benchmark
        start_time = time.time()
        for _ in range(iters):
            _out = model(x)
        torch.cuda.synchronize()
        end_time = time.time()
        
        time_elapsed = (end_time - start_time) / iters
        tokens_per_sec = (batch_size * seq_len) / time_elapsed
        return tokens_per_sec

def run_recall_test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Mamba-3 vs Mamba-4 Evaluation Suite on {device}...")
    
    if device == "cpu":
        print("WARNING: Mamba kernels require GPUs with CUDA. CPU execution bypassed.")
        return
        
    print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    d_model = 128
    m3 = setup_mamba(Mamba3, d_model, device)
    m4 = setup_mamba(Mamba4, d_model, device)
    
    # Simulate High-Complexity State Detector Gate
    with torch.no_grad():
        if hasattr(m4, "gr_proj"):
            nn.init.normal_(m4.gr_proj.weight, std=0.05)
            nn.init.normal_(m4.gr_upscale.weight, std=0.05)

    print(f"\n--- Phase 1: Context Recall SNR ---")
    seq_lengths = [10_000, 50_000, 100_000]
    print(f"{'Seq Length':<12} | {'Batch':<5} | {'M3 SNR (dB)':<12} | {'M4 SNR (dB)':<12} | {'Imp'}")
    print("-" * 65)
    
    for slen in seq_lengths:
        bsz = 2 if slen < 50_000 else 1
        try:
            snr_3 = compute_snr(m3, slen, d_model, device, bsz)
            snr_4 = compute_snr(m4, slen, d_model, device, bsz)
            print(f"{slen:<12,} | {bsz:<5} | {snr_3:<12.2f} | {snr_4:<12.2f} | +{snr_4 - snr_3:.1f} dB")
        except RuntimeError as e:
            tag = "OOM" if "out of memory" in str(e).lower() else "ERR"
            print(f"{slen:<12,} | {bsz:<5} | {tag:<12} | {tag:<12} | -")
            torch.cuda.empty_cache()

    print(f"\n--- Phase 2: Throughput Benchmarks ---")
    tput_lengths = [1024, 4096, 16384]
    print(f"{'Seq Length':<12} | {'Batch':<5} | {'M3 Tok/s':<12} | {'M4 Tok/s':<12} | {'Ratio'}")
    print("-" * 65)
    
    for slen in tput_lengths:
        try:
            tps_3 = benchmark_throughput(m3, slen, d_model, device, batch_size=4)
            tps_4 = benchmark_throughput(m4, slen, d_model, device, batch_size=4)
            print(f"{slen:<12,} | 4     | {int(tps_3):<12,d} | {int(tps_4):<12,d} | {(tps_4/tps_3):.2f}x")
        except RuntimeError as e:
            tag = "OOM" if "out of memory" in str(e).lower() else "ERR"
            print(f"{slen:<12,} | 4     | {tag:<12} | {tag:<12} | -")
            torch.cuda.empty_cache()

if __name__ == "__main__":
    run_recall_test()
