from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "raw" / "따릉이_B.csv"
OUTPUT_PATH = ROOT / "data" / "clean.csv"
RESULTS_DIR = ROOT / "results"
CLEAN_LOG_PATH = RESULTS_DIR / "clean.log"
FEATURE_COLUMNS = ["요일", "대여소유형", "거치대수", "기온", "강수량", "풍속"]
TARGET_COLUMN = "대여수준"
REQUIRED_COLUMNS = {
    "날짜",
    "요일",
    "대여소유형",
    "거치대수",
    "기온",
    "강수량",
    "풍속",
    "담당자연락처",
    "대여건수",
    TARGET_COLUMN,
}
ENGLISH_WEEKDAYS = {
    "Monday": "월",
    "Tuesday": "화",
    "Wednesday": "수",
    "Thursday": "목",
    "Friday": "금",
    "Saturday": "토",
    "Sunday": "일",
}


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


def clean_data(input_path: Path, output_path: Path) -> pd.DataFrame:
    if not input_path.is_file():
        raise FileNotFoundError(
            f"원본 CSV가 없습니다: {input_path}. raw/따릉이_B.csv에 원본을 두세요."
        )

    raw = pd.read_csv(input_path, encoding="utf-8-sig")
    missing_columns = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing_columns:
        raise ValueError(f"CSV에 필요한 열이 없습니다: {', '.join(missing_columns)}")

    original_rows = len(raw)
    duplicates_removed = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().copy()

    dates = pd.to_datetime(raw["날짜"], errors="coerce")
    invalid_dates = int(dates.isna().sum())
    valid_date_mask = dates.notna()
    raw = raw.loc[valid_date_mask].copy()
    dates = dates.loc[valid_date_mask]

    expected_weekdays = dates.dt.day_name().map(ENGLISH_WEEKDAYS)
    weekdays_rewritten = int(raw["요일"].astype(str).ne(expected_weekdays).sum())
    raw["요일"] = expected_weekdays

    temperature_text = raw["기온"].astype("string").str.strip()
    temperature_suffix_rows = int(temperature_text.str.endswith("도", na=False).sum())
    raw["기온"] = pd.to_numeric(
        temperature_text.str.replace(r"도$", "", regex=True), errors="coerce"
    )
    for column in ["거치대수", "강수량", "풍속"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    invalid_temperature_mask = raw["기온"].notna() & ~raw["기온"].between(-30, 50)
    invalid_temperature = int(invalid_temperature_mask.sum())
    missing_temperature = int(raw["기온"].isna().sum())
    raw.loc[invalid_temperature_mask, "기온"] = pd.NA

    invalid_racks_mask = raw["거치대수"].notna() & raw["거치대수"].le(0)
    invalid_racks = int(invalid_racks_mask.sum())
    missing_racks = int(raw["거치대수"].isna().sum())
    raw.loc[invalid_racks_mask, "거치대수"] = pd.NA

    invalid_rainfall = int((raw["강수량"].notna() & raw["강수량"].lt(0)).sum())
    raw.loc[raw["강수량"].lt(0), "강수량"] = pd.NA

    invalid_wind = int((raw["풍속"].notna() & raw["풍속"].lt(0)).sum())
    raw.loc[raw["풍속"].lt(0), "풍속"] = pd.NA
    missing_rainfall = int(raw["강수량"].isna().sum())

    valid_targets = raw[TARGET_COLUMN].isin(["많음", "적음"])
    invalid_targets = int((~valid_targets).sum())
    raw = raw.loc[valid_targets].copy()

    cleaned = raw[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("=== 따릉이 데이터 정제 ===")
    print(f"입력 행 수: {original_rows}")
    print(f"완전 중복 제거 행 수: {duplicates_removed}")
    print(f"날짜에서 요일을 다시 만든 행 수: {weekdays_rewritten}")
    print(f"날짜 오류로 제거한 행 수: {invalid_dates}")
    print(f"'도' 단위 표기가 있던 기온 행 수: {temperature_suffix_rows}")
    print(f"비현실적 기온을 결측으로 바꾼 행 수: {invalid_temperature}")
    print(f"기온 결측 수: {missing_temperature}")
    print(f"0 이하 거치대 수를 결측으로 바꾼 행 수: {invalid_racks}")
    print(f"거치대 수 결측 수: {missing_racks}")
    print(f"음수 강수량을 결측으로 바꾼 행 수: {invalid_rainfall}")
    print(f"음수 풍속을 결측으로 바꾼 행 수: {invalid_wind}")
    print(f"결측 강수량(학습 파이프라인에서 대체): {missing_rainfall}")
    print(f"잘못된 정답 행 수: {invalid_targets}")
    print("개인 연락처와 누출 가능성이 있는 대여건수 열은 입력에서 제외했습니다.")
    print(f"저장 행 수: {len(cleaned)}")
    print(f"저장 위치: {output_path.relative_to(ROOT)}")
    print(f"모델 입력 열: {', '.join(FEATURE_COLUMNS)}")
    print(f"정답 열: {TARGET_COLUMN}")
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="따릉이_B.csv를 정제합니다.")
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with CLEAN_LOG_PATH.open("w", encoding="utf-8") as log_file:
        stdout_tee = Tee(sys.stdout, log_file)
        stderr_tee = Tee(sys.stderr, log_file)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            clean_data(args.input, args.output)


if __name__ == "__main__":
    main()
