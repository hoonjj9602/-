from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from diagbert.config import build_input_text
from diagbert.dataset import add_input_text, load_frame, split_frame


def test_build_input_text():
    text = build_input_text("21", "후방 추돌로 목 통증이 발생함.")
    assert text.startswith("[사고유형:21]")
    assert "목 통증" in text


def test_load_frame_from_user_schema():
    with TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "train.csv"
        pd.DataFrame(
            {
                "사고내용": ["추돌 후 목 통증", "측면 충돌 후 어깨 통증"],
                "사고유형코드": ["21", "22"],
                "진단코드": ["S13.4", "S40.0"],
                "진단명": ["경추염좌", "어깨타박"],
            }
        ).to_csv(csv_path, index=False, encoding="utf-8-sig")
        df = add_input_text(load_frame(csv_path))
        train_df, val_df = split_frame(df)
        assert len(df) == 2
        assert {"사고내용", "사고유형코드", "진단코드"} <= set(df.columns)
        assert df["input_text"].str.contains(r"\[사고유형:", regex=True).all()
        assert len(train_df) + len(val_df) >= 2


def test_missing_data_raises():
    try:
        load_frame(Path("/tmp/does-not-exist-train.csv"))
    except FileNotFoundError:
        return
    raise AssertionError("missing CSV should raise FileNotFoundError")
