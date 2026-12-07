from __future__ import annotations

import argparse
import ast
import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
README_PATH = ROOT / "README.md"
AI_LOG_PATH = ROOT / "AI_LOG.md"
CLEAN_PATH = ROOT / "data" / "clean.csv"
TRAIN_LOG_PATH = ROOT / "results" / "train_log.txt"
WRONG_PATH = ROOT / "results" / "wrong_examples.csv"
PLACEHOLDER_MARKERS = ("[TODO]", "[TBD]", "채워 넣기", "작성 필요")
PERSONAL_COLUMN_MARKERS = (
    "이름",
    "학번",
    "연락처",
    "주소",
    "name",
    "student_id",
    "phone",
    "address",
    "email",
)


def check_readme() -> tuple[bool, str]:
    if not README_PATH.is_file():
        return False, "README.md가 없습니다."
    text = README_PATH.read_text(encoding="utf-8")
    has_problem = "넣으면" in text and "분류한다" in text
    has_placeholders = any(marker in text for marker in PLACEHOLDER_MARKERS)
    passed = has_problem and not has_placeholders
    return passed, "문제 문장·빈칸 표시 확인"


def check_data() -> tuple[bool, str]:
    if not CLEAN_PATH.is_file():
        return False, "data/clean.csv가 없습니다."
    with CLEAN_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        row_count = sum(1 for _ in csv.DictReader(file))
    return row_count >= 100, f"정제 데이터 {row_count}행"


def check_python_syntax() -> tuple[bool, str]:
    python_files = [
        path
        for path in ROOT.rglob("*.py")
        if ".venv" not in path.parts and "__pycache__" not in path.parts
    ]
    errors = []
    for path in python_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeDecodeError) as error:
            errors.append(f"{path.relative_to(ROOT)}: {error}")
    detail = f"Python 파일 {len(python_files)}개 문법 확인"
    if errors:
        detail += "; " + " | ".join(errors)
    return not errors, detail


def check_execution_evidence() -> tuple[bool, str]:
    required_paths = [
        ROOT / "train.py",
        ROOT / "clean.py",
        CLEAN_PATH,
        TRAIN_LOG_PATH,
    ]
    missing = [path.name for path in required_paths if not path.is_file()]
    if missing:
        return False, "필요 파일 없음: " + ", ".join(missing)
    log_time = TRAIN_LOG_PATH.stat().st_mtime_ns
    older = [
        path.name
        for path in required_paths[:-1]
        if log_time <= path.stat().st_mtime_ns
    ]
    if older:
        return False, "train_log.txt가 다음 파일보다 나중이 아닙니다: " + ", ".join(older)
    return True, "train_log.txt 생성 시각 확인"


def check_wrong_examples() -> tuple[bool, str]:
    return WRONG_PATH.is_file(), "results/wrong_examples.csv 존재 확인"


def check_secrets() -> tuple[bool, str]:
    assignment_pattern = re.compile(
        r"""(?im)^\s*[A-Za-z_][A-Za-z0-9_]*(?:api|secret|token|key)[A-Za-z0-9_]*\s*=\s*['"][^'"]+['"]"""
    )
    files = list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.md"))
    files = [path for path in files if ".venv" not in path.parts]
    exposed = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if assignment_pattern.search(text):
            exposed.append(path.relative_to(ROOT).as_posix())
    return not exposed, "비밀 값 대입문 확인" + (
        ": " + ", ".join(exposed) if exposed else ""
    )


def check_personal_data() -> tuple[bool, str]:
    if not CLEAN_PATH.is_file():
        return False, "정제 데이터가 없습니다."
    with CLEAN_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        rows = list(reader)
    personal_columns = [
        column
        for column in columns
        if any(marker in column.lower() for marker in PERSONAL_COLUMN_MARKERS)
    ]
    personal_value = re.compile(
        r"(?:\+?82[- ]?)?0\d{1,2}[- ]?\d{3,4}[- ]?\d{4}|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )
    matching_cells = [
        column
        for row in rows
        for column, value in row.items()
        if value and personal_value.search(value)
    ]
    passed = not personal_columns and not matching_cells
    detail = "개인정보 열·전화번호·이메일 확인"
    if personal_columns:
        detail += "; 의심 열: " + ", ".join(personal_columns)
    if matching_cells:
        detail += f"; 개인정보 형태 값 {len(matching_cells)}개"
    return passed, detail


def check_ai_log() -> tuple[bool, str]:
    if not AI_LOG_PATH.is_file():
        return False, "AI_LOG.md가 없습니다."
    text = AI_LOG_PATH.read_text(encoding="utf-8")
    has_placeholders = any(marker in text for marker in PLACEHOLDER_MARKERS)
    return not has_placeholders, "AI_LOG.md 빈칸 표시 확인"


def run_checks() -> list[tuple[str, bool, str]]:
    checks = [
        ("README", check_readme),
        ("데이터", check_data),
        ("코드 문법", check_python_syntax),
        ("실행 증거", check_execution_evidence),
        ("틀린 사례", check_wrong_examples),
        ("비밀키", check_secrets),
        ("개인정보", check_personal_data),
        ("AI 기록", check_ai_log),
    ]
    results = []
    for name, check in checks:
        passed, detail = check()
        results.append((name, passed, detail))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="기말 프로젝트 제출 전 점검")
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()

    results = run_checks()
    lines = []
    for name, passed, detail in results:
        status = "PASS" if passed else "FAIL"
        lines.append(f"{status} {name}: {detail}")
    failure_count = sum(1 for _, passed, _ in results if not passed)
    lines.append(f"FAIL {failure_count}개")
    report = "\n".join(lines)
    print(report)
    if args.output:
        output_path = args.output
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report + "\n", encoding="utf-8")
    return 1 if failure_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
