from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from diagbert.config import (
    BASE_MODEL,
    BATCH_SIZE,
    DATA_PATH,
    EPOCHS,
    LEARNING_RATE,
    MODEL_DIR,
    SEED,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from diagbert.dataset import AccidentDataset, add_input_text, load_frame, split_frame
from diagbert.device import describe_device, get_device, print_device_report


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = batch[0].keys()
    return {key: torch.stack([item[key] for item in batch]) for key in keys}


def run_epoch(model, loader, device, optimizer=None, scheduler=None) -> tuple[float, list[int], list[int]]:
    train = optimizer is not None
    model.train(train)
    losses: list[float] = []
    preds: list[int] = []
    labels: list[int] = []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in tqdm(loader, leave=False):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            losses.append(float(loss.item()))
            pred = outputs.logits.argmax(dim=-1).detach().cpu().tolist()
            gold = batch["labels"].detach().cpu().tolist()
            preds.extend(pred)
            labels.extend(gold)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
    return float(np.mean(losses) if losses else 0.0), labels, preds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="사고내용·사고유형코드로 진단코드 BERT 학습")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-samples", type=int, default=0, help="스모크 테스트용 샘플 수 제한. 0이면 전체")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    print("=== GPU / 디바이스 ===")
    print_device_report()
    device = get_device()

    try:
        df = add_input_text(load_frame(args.data))
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    if args.max_samples and len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=args.seed).reset_index(drop=True)

    labels = sorted(df["진단코드"].unique().tolist())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    name_map = (
        df.drop_duplicates("진단코드")
        .set_index("진단코드")["진단명"]
        .to_dict()
    )
    df["label_id"] = df["진단코드"].map(label2id)
    train_df, val_df = split_frame(df, seed=args.seed)

    print(f"데이터        : {args.data}")
    print(f"학습/검증     : {len(train_df)} / {len(val_df)}")
    print(f"진단코드 수   : {len(labels)}")
    print(f"베이스 모델   : {args.base_model}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(labels),
        id2label={str(i): label for i, label in id2label.items()},
        label2id=label2id,
    )
    model.to(device)

    train_ds = AccidentDataset(train_df["input_text"].tolist(), train_df["label_id"].tolist(), tokenizer)
    val_ds = AccidentDataset(val_df["input_text"].tolist(), val_df["label_id"].tolist(), tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    history = []
    args.output.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**batch)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_losses.append(float(loss.item()))

        val_loss, y_true, y_pred = run_epoch(model, val_loader, device)
        acc = accuracy_score(y_true, y_pred) if y_true else 0.0
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) if y_true else 0.0
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses) if train_losses else 0.0),
            "val_loss": val_loss,
            "val_acc": acc,
            "val_macro_f1": f1,
        }
        history.append(row)
        print(
            f"epoch {epoch}: train_loss={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} acc={acc:.3f} macro_f1={f1:.3f}"
        )
        if f1 >= best_f1:
            best_f1 = f1
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "best_val_macro_f1": best_f1,
        "history": history,
        "last_report": report,
        "device": describe_device(),
        "base_model": args.base_model,
    }
    (args.output / "label_map.json").write_text(
        json.dumps(
            {
                "labels": labels,
                "label2id": label2id,
                "id2label": {str(i): label for i, label in id2label.items()},
                "label_names": {code: name_map.get(code, code) for code in labels},
                "type_names": (
                    df.drop_duplicates("사고유형코드")
                    .set_index("사고유형코드")["사고유형명"]
                    .to_dict()
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    pd.DataFrame(history).to_csv(args.output / "history.csv", index=False, encoding="utf-8-sig")
    print(f"저장 완료     : {args.output}")
    print(f"best macro F1 : {best_f1:.3f}")


if __name__ == "__main__":
    main()
