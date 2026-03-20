import torch
import torch.nn as nn
from mamba_ssm.modules.mamba3 import Mamba3
from mamba_ssm.modules.mamba4 import Mamba4

def setup_mamba(model_class, d_model=128, device="cuda"):
    model = model_class(d_model=d_model, d_state=64, expand=2, is_mimo=True, mimo_rank=4).to(device)
    model.eval()
    return model

def run_recall_test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Recall-under-Pressure Test on {device}...")
    
    if device == "cpu":
        print("WARNING: Mamba kernels require discrete GPUs with CUDA. This will fail on M1/CPU.")
        print("Skipping kernel execution on CPU...")
        return
    
    d_model = 128
    seq_len = 1024
    batch_size = 2
    
    m3 = setup_mamba(Mamba3, d_model, device)
    m4 = setup_mamba(Mamba4, d_model, device)
    
    # Manually configure Mamba4 gate to strictly protect memory 
    # (In a real scenario, this is learned. We simulate a High-Complexity Detector here.)
    with torch.no_grad():
        if hasattr(m4, "gr_proj"):
            nn.init.normal_(m4.gr_proj.weight, std=0.05)
            nn.init.normal_(m4.gr_upscale.weight, std=0.05)

    # 1. Pattern (Tokens 0-10) -> Signal injected
    # 2. Noise (Tokens 11-1000) -> Gaussian disturbance
    # 3. Query (Tokens 1001-1024)
    x = torch.randn(batch_size, seq_len, d_model, device=device)
    signal = torch.randn(batch_size, 10, d_model, device=device) * 5.0
    noise = torch.randn(batch_size, 990, d_model, device=device) * 0.5
    
    x[:, 0:10, :] = signal
    x[:, 10:1000, :] = noise

    try:
        print("Testing Mamba-3...")
        out3 = m3(x)
        print("Mamba-3 Forward Pass: SUCCESS")
        
        print("Testing Mamba-4...")
        out4 = m4(x)
        print("Mamba-4 Forward Pass: SUCCESS")
        
        print("\nKernels executed successfully. Future evaluations will extract and compare")
        print("the SNR of ssm_state to verify Mamba-4's memory preservation capability.")
        
    except Exception as e:
        print(f"Kernel execution failed: {e}")

if __name__ == "__main__":
    run_recall_test()
