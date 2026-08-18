# 사고 진단코드 BERT 데모

사고내용과 사고유형코드로 진단코드를 예측하는 로컬 BERT 데모입니다.  
**RTX 4070이 있는 Windows PC**에서 학습·실행하도록 구성되어 있습니다.

입력: `사고내용` + `사고유형코드`  
출력: `진단코드` (상위 확률)

## 로컬 PC에서 실행

Cursor 웹 Cloud Agent가 아니라 **본인 PC의 Cursor 데스크톱**에서 이 폴더를 여세요.  
클라우드에서 실행하면 4070이 보이지 않습니다.

1. [Python 3.11 또는 3.12](https://www.python.org/downloads/) 설치 (`Add python.exe to PATH` 체크)
2. NVIDIA 드라이버가 장치 관리자에 RTX 4070로 보이면 됩니다. CUDA Toolkit을 따로 깔 필요는 없습니다.
3. 이 저장소를 연 뒤 PowerShell 또는 명령 프롬프트에서:

```bat
scripts\setup_windows.bat
scripts\train.bat
scripts\demo.bat
```

브라우저에서 Streamlit 데모가 열립니다.

수동 설치:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python check_gpu.py
python train.py
streamlit run app.py
```

`check_gpu.py` 결과 예:

```text
CUDA 사용 가능 : True
GPU            : NVIDIA GeForce RTX 4070
```

`False`이면 CPU용 torch가 설치된 것입니다. 아래를 다시 실행하세요.

```powershell
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

한 건만 예측:

```powershell
python predict.py --type-code 21 --text "신호 대기 중 후방 차량이 추돌하여 목이 크게 꺾였고 목 통증이 지속됨."
```

## 데이터

데모용 샘플은 `data/sample_accidents.csv` 입니다.

| 컬럼 | 설명 |
|---|---|
| 사고내용 | 자유 서술 |
| 사고유형코드 | 예: 21 추돌, 22 측면, 23 정면, 31 차대인 |
| 진단코드 | 예: S13.4 경추염좌 |

실제 데이터로 바꾸려면 같은 컬럼명으로 CSV를 만들고 학습하세요.

```powershell
python train.py --data 내데이터.csv --epochs 4 --batch-size 16
```

## 모델

- 베이스: `klue/bert-base` (한국어)
- 입력 형식: `[사고유형:{코드}] {사고내용}`
- 저장 위치: `models/diagbert/`
- RTX 4070 기준 샘플 학습은 보통 수 분 안입니다.

샘플 CSV는 패턴이 분명한 가상 사고입니다. 현업 정확도는 실제 청구 데이터로 다시 학습해야 합니다.
