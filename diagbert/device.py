from __future__ import annotations

import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_device() -> dict[str, object]:
    cuda = torch.cuda.is_available()
    info: dict[str, object] = {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": cuda,
        "device": "cpu",
        "gpu_name": None,
        "gpu_count": torch.cuda.device_count() if cuda else 0,
        "vram_gb": None,
    }
    if cuda:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["device"] = f"cuda:{idx}"
        info["gpu_name"] = torch.cuda.get_device_name(idx)
        info["vram_gb"] = round(props.total_memory / (1024**3), 1)
    return info


def print_device_report() -> dict[str, object]:
    info = describe_device()
    print(f"PyTorch        : {info['torch']}")
    print(f"CUDA 빌드      : {info['cuda_build']}")
    print(f"CUDA 사용 가능 : {info['cuda_available']}")
    print(f"디바이스       : {info['device']}")
    if info["gpu_name"]:
        print(f"GPU            : {info['gpu_name']}")
        print(f"VRAM           : {info['vram_gb']} GB")
        print(f"GPU 개수       : {info['gpu_count']}")
    else:
        print("GPU            : 없음 (CPU 모드)")
        print("힌트           : RTX 4070이 보이려면 CUDA용 torch를 설치하세요.")
        print("                 pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
    return info
