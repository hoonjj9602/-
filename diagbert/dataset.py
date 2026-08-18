from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from diagbert.config import MAX_LENGTH, REQUIRED_COLUMNS, SEED, VAL_RATIO, build_input_text


class AccidentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def _read_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"CSV 인코딩을 읽지 못했습니다: {path}") from last_error


def load_frame(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"학습 데이터가 없습니다: {path}\n"
            "샘플 CSV를 받은 뒤 data/ 아래에 두고 다시 실행하세요."
        )
    df = _read_csv(path)
    required = set(REQUIRED_COLUMNS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV에 필요한 컬럼이 없습니다: {sorted(missing)}")
    df = df.dropna(subset=["사고내용", "사고유형코드", "진단코드"]).copy()
    df["사고내용"] = df["사고내용"].astype(str).str.strip()
    df["사고유형코드"] = df["사고유형코드"].astype(str).str.strip()
    df["진단코드"] = df["진단코드"].astype(str).str.strip()
    if "진단명" not in df.columns:
        df["진단명"] = df["진단코드"]
    if "사고유형명" not in df.columns:
        df["사고유형명"] = df["사고유형코드"]
    df = df[df["사고내용"].str.len() > 0].reset_index(drop=True)
    if df.empty:
        raise ValueError("학습에 쓸 행이 없습니다.")
    return df


def add_input_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["input_text"] = [
        build_input_text(code, text) for code, text in zip(out["사고유형코드"], out["사고내용"])
    ]
    return out


def split_frame(df: pd.DataFrame, val_ratio: float = VAL_RATIO, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df["진단코드"].nunique() < 2 or len(df) < 10:
        return df.copy(), df.copy()
    counts = df["진단코드"].value_counts()
    stratify = df["진단코드"] if counts.min() >= 2 else None
    train_df, val_df = train_test_split(
        df,
        test_size=val_ratio,
        random_state=seed,
        stratify=stratify,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
