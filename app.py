from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from diagbert.config import MODEL_DIR
from diagbert.device import describe_device
from predict import load_predictor, predict_topk

TYPE_OPTIONS = [
    ("21", "차대차-추돌"),
    ("22", "차대차-측면충돌"),
    ("23", "차대차-정면충돌"),
    ("11", "차량단독"),
    ("31", "차대인"),
    ("32", "차대이륜/자전거"),
    ("41", "후진접촉"),
]


@st.cache_resource(show_spinner="모델 로딩 중...")
def get_model(model_dir: str):
    return load_predictor(Path(model_dir))


def main() -> None:
    st.set_page_config(page_title="사고 진단코드 BERT 데모", page_icon="🚗", layout="centered")
    st.title("사고 진단코드 BERT 데모")
    st.caption("사고내용 + 사고유형코드 → 진단코드 예측 (로컬 GPU)")

    info = describe_device()
    if info["cuda_available"]:
        st.success(f"GPU 사용 중: {info['gpu_name']} ({info['vram_gb']} GB) / {info['torch']}")
    else:
        st.warning(f"CPU 모드입니다. CUDA 사용 가능: {info['cuda_available']} / torch {info['torch']}")

    model_dir = MODEL_DIR
    if not (model_dir / "config.json").exists():
        st.error("학습된 모델이 없습니다. 먼저 로컬에서 `python train.py` 를 실행하세요.")
        st.code("python check_gpu.py\npython train.py\nstreamlit run app.py")
        st.stop()

    tokenizer, model, label_map = get_model(str(model_dir))
    type_names = label_map.get("type_names") or {code: name for code, name in TYPE_OPTIONS}

    st.subheader("입력")
    type_keys = [code for code, _ in TYPE_OPTIONS]
    extra = [code for code in type_names.keys() if code not in type_keys]
    all_codes = type_keys + extra
    labels = [f"{code} · {type_names.get(code, code)}" for code in all_codes]
    selected = st.selectbox("사고유형코드", options=list(range(len(all_codes))), format_func=lambda i: labels[i])
    type_code = all_codes[selected]
    text = st.text_area(
        "사고내용",
        height=140,
        placeholder="예: 신호 대기 중 후방 차량이 추돌하여 목이 크게 꺾였고, 이후 목 통증과 두통이 지속됨.",
    )
    top_k = st.slider("상위 예측 개수", min_value=1, max_value=8, value=5)

    if st.button("진단코드 예측", type="primary", disabled=not text.strip()):
        rows = predict_topk(tokenizer, model, type_code, text, label_map, top_k)
        st.subheader("예측 결과")
        if not rows:
            st.info("예측 결과가 없습니다.")
            return
        top = rows[0]
        st.metric("1순위 진단코드", f"{top['진단코드']}  {top['진단명']}", f"{top['확률']*100:.1f}%")
        for row in rows:
            st.write(f"**{row['진단코드']}** {row['진단명']}")
            st.progress(min(max(row["확률"], 0.0), 1.0), text=f"{row['확률']*100:.1f}%")


if __name__ == "__main__":
    main()
