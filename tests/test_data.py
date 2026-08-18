from diagbert.config import build_input_text
from diagbert.dataset import add_input_text, load_frame, split_frame


def test_build_input_text():
    text = build_input_text("21", "후방 추돌로 목 통증이 발생함.")
    assert text.startswith("[사고유형:21]")
    assert "목 통증" in text


def test_sample_csv_loads():
    df = load_frame(__import__("diagbert.config", fromlist=["DATA_PATH"]).DATA_PATH)
    assert {"사고내용", "사고유형코드", "진단코드"} <= set(df.columns)
    assert df["진단코드"].nunique() >= 10
    assert len(df) >= 100
    df = add_input_text(df)
    train_df, val_df = split_frame(df)
    assert len(train_df) > 0 and len(val_df) > 0
    assert train_df["input_text"].str.contains(r"\[사고유형:", regex=True).all()
