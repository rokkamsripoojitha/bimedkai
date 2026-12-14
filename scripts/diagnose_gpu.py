"""Comprehensive GPU, CUDA, VRAM, and dependency diagnostic script."""

import sys
import os
import platform
import psutil

def run_diagnostics() -> int:
    print("=" * 75)
    print("       BIOMEDICAL KG REASONING: GPU & ENVIRONMENT DIAGNOSTICS")
    print("=" * 75)

    # 1. Host and Python
    py_ver = platform.python_version()
    print(f"[1] Host & OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"    Python: {py_ver} ({sys.executable})")

    # 2. System RAM
    ram = psutil.virtual_memory()
    ram_total_gb = ram.total / (1024 ** 3)
    ram_avail_gb = ram.available / (1024 ** 3)
    print(f"[2] Host RAM: Total={ram_total_gb:.1f} GB, Available={ram_avail_gb:.1f} GB")

    # 3. Core Libraries
    print("\n[3] Core Machine Learning Libraries:")
    packages = [
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "faiss",
        "datasets",
        "networkx",
        "scipy",
        "sklearn",
        "numpy",
        "pandas",
    ]
    installed_pkgs = {}
    for pkg in packages:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            installed_pkgs[pkg] = ver
            print(f"    + {pkg:<15}: {ver}")
        except ImportError:
            installed_pkgs[pkg] = None
            print(f"    - {pkg:<15}: NOT INSTALLED")

    # 4. PyTorch & CUDA Diagnostics
    print("\n[4] PyTorch & CUDA Acceleration:")
    import torch
    cuda_avail = torch.cuda.is_available()
    print(f"    PyTorch Version: {torch.__version__}")
    print(f"    CUDA Built With: {torch.version.cuda}")
    print(f"    CUDA Available : {cuda_avail}")

    gpu_count = torch.cuda.device_count() if cuda_avail else 0
    print(f"    Device Count   : {gpu_count}")

    is_gpu_ready = False

    if cuda_avail and gpu_count > 0:
        for idx in range(gpu_count):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024 ** 3)
            bf16_sup = torch.cuda.is_bf16_supported() if hasattr(torch.cuda, "is_bf16_supported") else False
            print(f"    Device [{idx}]     : {props.name}")
            print(f"      Total VRAM   : {vram_gb:.2f} GB")
            print(f"      Compute Cap  : {props.major}.{props.minor}")
            print(f"      bfloat16 Sup : {bf16_sup}")

        # CUDA Tensor Allocation Test
        try:
            t = torch.zeros((1024, 1024), device="cuda:0")
            del t
            torch.cuda.empty_cache()
            print("    Allocation Test: SUCCESS (Allocated and freed 4MB tensor on cuda:0)")
            is_gpu_ready = True
        except Exception as e:
            print(f"    Allocation Test: FAILED ({str(e)})")
            is_gpu_ready = False
    else:
        print("    CUDA NOT AVAILABLE: Running in CPU mode.")

    # 5. Scientific Assessment & Recommendations
    print("\n[5] Target Experiment Assessment:")
    if is_gpu_ready:
        vram_primary = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        bnb_available = installed_pkgs.get("bitsandbytes") is not None

        if vram_primary >= 15.0:
            print("    STATUS: EXCELLENT (Full FP16/BF16 & 4-bit NF4 Supported)")
            print(f"    Primary GPU has {vram_primary:.1f} GB VRAM. BioMistral-7B can run unquantized (FP16/BF16) or 4-bit NF4.")
            print("    Recommended command:")
            print("      python scripts/run_experiments.py --sample-size 300 --quantization 4bit")
        elif vram_primary >= 7.5:
            if bnb_available:
                print("    STATUS: READY (4-bit NF4 Quantization Recommended)")
                print(f"    Primary GPU has {vram_primary:.1f} GB VRAM. 4-bit NF4 quantization uses ~5.5 GB VRAM.")
                print("    Recommended command:")
                print("      python scripts/run_experiments.py --sample-size 300 --quantization 4bit")
            else:
                print("    STATUS: ACTION REQUIRED")
                print("    GPU has sufficient VRAM for 4-bit NF4, but 'bitsandbytes' is not installed.")
                print("    Please install bitsandbytes: pip install bitsandbytes")
        else:
            print("    STATUS: LOW VRAM WARNING")
            print(f"    Primary GPU has {vram_primary:.1f} GB VRAM (< 7.5 GB).")
            print("    Recommend running with small batch size or CPU offload.")
    else:
        print("    STATUS: NO CUDA ACCELERATION DETECTED")
        print("    Genuine BioMistral-7B inference requires an NVIDIA GPU.")
        print("    Remediation steps for GPU machine:")
        print("      1. Ensure NVIDIA drivers are installed (`nvidia-smi`).")
        print("      2. Install CUDA PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cu121")
        print("      3. Install bitsandbytes: pip install bitsandbytes")

    print("=" * 75)
    return 0 if is_gpu_ready else 1


if __name__ == "__main__":
    exit_code = run_diagnostics()
    sys.exit(exit_code)
