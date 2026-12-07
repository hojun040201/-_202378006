from __future__ import annotations

import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "clean.csv"
RESULTS_DIR = ROOT / "results"
LOG_PATH = RESULTS_DIR / "train_log.txt"
MODEL_PATH = RESULTS_DIR / "model.joblib"
WRONG_PATH = RESULTS_DIR / "wrong_examples.csv"
SEED = 42
TEST_SIZE = 0.20
VALIDATION_SIZE_FROM_TRAINING = 0.25
FEATURE_COLUMNS = ["요일", "대여소유형", "거치대수", "기온", "강수량", "풍속"]
TARGET_COLUMN = "대여수준"
NUMERIC_COLUMNS = ["거치대수", "기온", "강수량", "풍속"]
CATEGORICAL_COLUMNS = ["요일", "대여소유형"]
CLASS_LABELS = ["적음", "많음"]


class Tee:
    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def build_pipeline(classifier: BaseEstimator) -> Pipeline:
    numeric_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    categorical_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("classifier", classifier),
        ]
    )


def make_models() -> dict[str, BaseEstimator]:
    return {
        "기준선(최빈값)": DummyClassifier(strategy="most_frequent"),
        "로지스틱 회귀": LogisticRegression(max_iter=1000, random_state=SEED),
        "신경망(32, 16)": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=5,
            max_iter=1600,
            random_state=SEED,
        ),
    }


def run_training() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            "정제 데이터가 없습니다. 먼저 python clean.py를 실행하세요."
        )

    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = sorted(set(required).difference(data.columns))
    if missing:
        raise ValueError(f"정제 데이터에 필요한 열이 없습니다: {', '.join(missing)}")
    if len(data) < 100:
        raise ValueError(f"학습 행이 100개보다 적습니다: {len(data)}")

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    train_validation_x, test_x, train_validation_y, test_y = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=target,
    )
    train_x, validation_x, train_y, validation_y = train_test_split(
        train_validation_x,
        train_validation_y,
        test_size=VALIDATION_SIZE_FROM_TRAINING,
        random_state=SEED,
        stratify=train_validation_y,
    )

    models = make_models()
    validation_scores: dict[str, float] = {}
    for name in ["로지스틱 회귀", "신경망(32, 16)"]:
        validation_model = build_pipeline(models[name])
        validation_model.fit(train_x, train_y)
        validation_scores[name] = accuracy_score(
            validation_y, validation_model.predict(validation_x)
        )

    selected_name = max(validation_scores, key=validation_scores.get)
    print("=== 따릉이 대여수준 분류 학습 ===")
    print(f"데이터 행 수: {len(data)}")
    print(
        "분할 행 수: "
        f"학습 {len(train_x)}, 검증 {len(validation_x)}, 테스트 {len(test_x)}"
    )
    print(f"random_state: {SEED}")
    print("전처리: 학습 자료에서만 결측 대체·표준화·원-핫 인코딩을 학습")
    print("모델 선택: 검증 정확도 기준 (동률이면 먼저 나온 로지스틱 회귀)")
    for name, score in validation_scores.items():
        print(f"검증 정확도 | {name}: {score:.3f}")
    print(f"앱에 사용할 모델: {selected_name}")
    print()
    print("최종 비교표 (모든 파이프라인을 학습+검증 자료로 다시 학습)")
    print(f"{'모델':<20} {'훈련 정확도':>12} {'테스트 정확도':>14}")

    fitted_models: dict[str, Pipeline] = {}
    metrics: dict[str, dict[str, float]] = {}
    for name, classifier in models.items():
        pipeline = build_pipeline(classifier)
        pipeline.fit(train_validation_x, train_validation_y)
        fitted_models[name] = pipeline
        training_accuracy = accuracy_score(
            train_validation_y, pipeline.predict(train_validation_x)
        )
        test_predictions = pipeline.predict(test_x)
        test_accuracy = accuracy_score(test_y, test_predictions)
        metrics[name] = {
            "training_accuracy": float(training_accuracy),
            "test_accuracy": float(test_accuracy),
            "validation_accuracy": float(
                validation_scores.get(name, float("nan"))
            ),
        }
        print(f"{name:<20} {training_accuracy:>12.3f} {test_accuracy:>14.3f}")

    selected_model = fitted_models[selected_name]
    test_predictions = selected_model.predict(test_x)
    matrix = confusion_matrix(test_y, test_predictions, labels=CLASS_LABELS)
    macro_f1 = f1_score(
        test_y, test_predictions, labels=CLASS_LABELS, average="macro"
    )
    print()
    print(f"선택 모델 테스트 macro-F1: {macro_f1:.3f}")
    print("혼동행렬 (행=실제, 열=예측; 순서=적음, 많음)")
    print(matrix)

    wrong_mask = test_y.to_numpy() != test_predictions
    wrong_examples = test_x.loc[wrong_mask].copy()
    wrong_examples.insert(0, "정제데이터행", wrong_examples.index + 2)
    wrong_examples["실제"] = test_y.loc[wrong_examples.index].to_numpy()
    wrong_examples["예측"] = test_predictions[wrong_mask]
    WRONG_PATH.parent.mkdir(parents=True, exist_ok=True)
    wrong_examples.to_csv(WRONG_PATH, index=False, encoding="utf-8-sig")

    numeric_defaults = {
        column: float(train_validation_x[column].median())
        for column in NUMERIC_COLUMNS
    }
    numeric_ranges = {
        column: {
            "min": float(train_validation_x[column].min()),
            "max": float(train_validation_x[column].max()),
        }
        for column in NUMERIC_COLUMNS
        if train_validation_x[column].notna().any()
    }
    artifact = {
        "model": selected_model,
        "selected_name": selected_name,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "class_labels": CLASS_LABELS,
        "known_categories": {
            column: sorted(train_validation_x[column].dropna().unique().tolist())
            for column in CATEGORICAL_COLUMNS
        },
        "numeric_defaults": numeric_defaults,
        "numeric_ranges": numeric_ranges,
        "metrics": metrics,
        "macro_f1": float(macro_f1),
        "random_state": SEED,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    print()
    print(f"틀린 사례 수: {len(wrong_examples)}")
    print(f"저장: {WRONG_PATH.relative_to(ROOT)}")
    print(f"저장: {MODEL_PATH.relative_to(ROOT)}")
    print(f"저장: {LOG_PATH.relative_to(ROOT)}")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as log_file:
        stdout_tee = Tee(sys.stdout, log_file)
        stderr_tee = Tee(sys.stderr, log_file)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            run_training()


if __name__ == "__main__":
    main()
