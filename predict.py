from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from diagbert.config import MODEL_DIR, build_input_text
from diagbert.device import get_device, print_device_report


def load_predictor(model_dir: Path):
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            f"학습된 모델이 없습니다: {model_dir}\n먼저 실행하세요: python train.py"
        )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(get_device())
    model.eval()
    label_map_path = model_dir / "label_map.json"
    label_map = {}
    if label_map_path.exists():
        label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
    return tokenizer, model, label_map


def predict_topk(
    tokenizer,
    model,
    accident_type_code: str,
    description: str,
    label_map: dict,
    top_k: int = 5,
) -> list[dict]:
    device = next(model.parameters()).device
    text = build_input_text(accident_type_code, description)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[0]
    k = min(top_k, probs.shape[0])
    values, indices = torch.topk(probs, k=k)
    id2label = {int(k): v for k, v in (label_map.get("id2label") or {}).items()}
    names = label_map.get("label_names") or {}
    rows = []
    for score, idx in zip(values.tolist(), indices.tolist()):
        code = id2label.get(int(idx), str(idx))
        rows.append(
            {
                "진단코드": code,
                "진단명": names.get(code, code),
                "확률": float(score),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="진단코드 예측")
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--type-code", required=True, help="사고유형코드")
    parser.add_argument("--text", required=True, help="사고내용")
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print_device_report()
    tokenizer, model, label_map = load_predictor(args.model)
    rows = predict_topk(tokenizer, model, args.type_code, args.text, label_map, args.top_k)
    print(f"사고유형코드 : {args.type_code}")
    print(f"사고내용     : {args.text}")
    print("예측 결과")
    for i, row in enumerate(rows, start=1):
        print(f"  {i}. {row['진단코드']} {row['진단명']}  ({row['확률']*100:.1f}%)")


if __name__ == "__main__":
    main()
