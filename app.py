from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "model.joblib"
load_dotenv(ROOT / ".env")


@st.cache_resource
def load_artifact() -> dict:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "모델 파일이 없습니다. 먼저 python clean.py와 python train.py를 실행하세요."
        )
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="따릉이 대여수준 예측", page_icon="🚲")
st.title("따릉이 대여수준 예측")
st.write("하루 조건을 입력하면 대여수준이 많음 또는 적음인지 분류합니다.")
st.caption(
    "한계: 학습에 사용한 자료는 서울시 실측 기록이 아닌 가상 자료입니다. "
    "입력된 여섯 조건만으로 분류하므로 실제 수요, 행사·공사·운영 중단을 반영하지 않습니다. "
    "학습 자료의 관측 범위를 벗어난 입력은 예측이 불안정할 수 있습니다."
)

try:
    artifact = load_artifact()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

known_categories = artifact["known_categories"]
numeric_defaults = artifact["numeric_defaults"]
numeric_ranges = artifact["numeric_ranges"]

with st.form("prediction_form"):
    left_column, right_column = st.columns(2)
    with left_column:
        weekday = st.selectbox("요일", known_categories["요일"])
        station_type = st.selectbox("대여소 유형", known_categories["대여소유형"])
        racks = st.number_input(
            "거치대 수",
            min_value=0,
            max_value=200,
            value=max(0, int(round(numeric_defaults["거치대수"]))),
            step=1,
        )
    with right_column:
        temperature = st.number_input(
            "기온 (°C)",
            min_value=-50.0,
            max_value=60.0,
            value=float(numeric_defaults["기온"]),
            step=0.5,
        )
        rainfall = st.number_input(
            "강수량",
            min_value=0.0,
            max_value=300.0,
            value=max(0.0, float(numeric_defaults["강수량"])),
            step=0.1,
        )
        wind = st.number_input(
            "풍속",
            min_value=0.0,
            max_value=100.0,
            value=max(0.0, float(numeric_defaults["풍속"])),
            step=0.1,
        )
    submitted = st.form_submit_button("예측하기")

if submitted:
    if racks <= 0 or temperature < -30 or temperature > 50:
        st.error("거치대 수는 1 이상이어야 하며 기온은 -30°C에서 50°C 사이여야 합니다.")
        st.stop()
    if rainfall < 0 or wind < 0:
        st.error("강수량과 풍속은 음수일 수 없습니다.")
        st.stop()

    numeric_inputs = {
        "거치대수": float(racks),
        "기온": float(temperature),
        "강수량": float(rainfall),
        "풍속": float(wind),
    }
    outside_training_range = []
    for column, value in numeric_inputs.items():
        feature_range = numeric_ranges.get(column)
        if feature_range and not feature_range["min"] <= value <= feature_range["max"]:
            outside_training_range.append(column)
    if outside_training_range:
        st.warning(
            "다음 입력은 학습 자료의 관측 범위를 벗어납니다: "
            + ", ".join(outside_training_range)
            + ". 예측 신뢰도가 낮을 수 있습니다."
        )

    sample = pd.DataFrame(
        [
            {
                "요일": weekday,
                "대여소유형": station_type,
                **numeric_inputs,
            }
        ],
        columns=artifact["feature_columns"],
    )
    prediction = artifact["model"].predict(sample)[0]
    st.subheader(f"예측 결과: {prediction}")
    if hasattr(artifact["model"], "predict_proba"):
        probabilities = artifact["model"].predict_proba(sample)[0]
        probability_by_class = dict(
            zip(artifact["model"].classes_, probabilities, strict=True)
        )
        st.write(
            "클래스별 모델 점수: "
            + ", ".join(
                f"{label} {probability_by_class[label]:.1%}"
                for label in artifact["class_labels"]
            )
        )
