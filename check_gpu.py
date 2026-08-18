from diagbert.device import print_device_report


if __name__ == "__main__":
    print("=== 로컬 GPU 확인 ===")
    info = print_device_report()
    if info["cuda_available"]:
        print("\nRTX 4070이라면 여기서 GPU 이름이 보여야 합니다.")
        print("다음: python train.py")
        raise SystemExit(0)
    print("\nCUDA를 쓰지 못하고 있습니다. 장치 관리자에 4070이 있어도")
    print("CPU용 PyTorch가 설치되면 GPU가 안 잡힙니다. 가상환경을 켠 뒤 다시 설치하세요.")
    print("  pip uninstall -y torch torchvision torchaudio")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
    raise SystemExit(1)
