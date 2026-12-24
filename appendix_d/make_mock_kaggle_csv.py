"""모의 캐글 CSV를 만듦. 대회 데이터가 아님."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_TRAIN_PROMPT = 160
N_TEST_PROMPT = 12
MODELS = ("mock-gemma-small", "mock-llama-small", "mock-gemma-tiny")

# 학습 질문 160개. 검증 비율 0.25이면 검증 질문이 40개임
TOPICS = [
    "파이썬 리스트 뒤집기",
    "서울 하루 일정",
    "로그 손실",
    "엑셀 중복 행",
    "로컬 언어 모델",
    "공손한 이메일",
    "넘파이 배열 평균",
    "회의록 세 줄 요약",
    "깃 브랜치",
    "맞춤법 검사기",
    "CSV 빈 칸",
    "분류 확률",
    "발표 도입 문장",
    "캐글 코드 대회",
    "토큰 수",
    "검증 세트",
    "긴 응답",
    "두 모델 비교",
    "무승부 클래스",
    "로컬 경로",
    "같은 문항 비교",
    "작은 표본",
    "확률 합",
    "학습과 추론 분리",
    "임베딩 분류",
    "LoRA",
    "모의 데이터",
    "JSON 리스트",
    "위치 편향",
    "긴 답의 한계",
    "제출 횟수",
    "오프라인 모델 읽기",
    "판다스 결측",
    "딕셔너리 키",
    "함수 기본값",
    "클래스 상속",
    "파일 상대 경로",
    "가상 환경",
    "예외 처리",
    "리스트 컴프리헨션",
    "튜플과 리스트",
    "문자열 나누기",
    "집합 연산",
    "날짜 문자열",
]

ASKS = [
    "{topic} 방법을 알려줘",
    "{topic} 개념을 짧게 설명해 줘",
    "{topic} 설명을 초보에게 해 줘",
    "{topic}에서 자주 하는 실수를 말해 줘",
]

PROMPTS = [ask.format(topic=topic) for topic in TOPICS for ask in ASKS]

FILLERS = [
    "앞에서 적은 내용을 한 번 더 풀어 적음",
    "비슷한 예를 하나 더 보탬",
    "순서를 바꾸어 다시 말함",
    "초보가 헷갈릴 만한 점을 덧붙임",
    "짧게 확인할 항목을 하나 더 적음",
    "다른 말로 같은 뜻을 반복함",
]


def _json_list(turns: list) -> str:
    # JSON 리스트 모양 문자열로 바꿈
    return json.dumps(turns, ensure_ascii=False)


def _core(prompt: str, quality: str, rng: np.random.Generator) -> str:
    # 품질만 내용으로 구분하고 문장 뼈대 길이는 같게 둠
    if quality == "good":
        specifics = [
            "핵심 단계를 순서대로 적음",
            "바로 따라 할 예시를 하나 넣음",
            "확인할 기준을 분명히 적음",
        ]
        return f"{prompt}에 대한 답임. {rng.choice(specifics)}."
    if quality == "mid":
        generics = [
            "관련된 내용을 대략 말함",
            "일반적인 설명만 대충 적음",
            "자세한 예시는 이번에는 빼 둠",
        ]
        return f"{prompt}에 대한 답임. {rng.choice(generics)}."
    wrongs = [
        "질문과 다른 이야기로 넘어감",
        "잘 모르겠다는 말만 되풀이함",
        "핵심을 빼고 주변을 둘러댐",
    ]
    return f"{prompt}에 대한 답임. {rng.choice(wrongs)}."


def _shape_and_length(core: str, rng: np.random.Generator) -> str:
    # 문장 모양과 길이를 품질과 따로 고름
    n_extra = int(rng.integers(0, 6))
    extras = [str(x) for x in rng.choice(FILLERS, size=n_extra, replace=True)]
    shape = str(rng.choice(["plain", "two", "list", "note"]))
    if shape == "plain":
        parts = [core] + extras
        return " ".join(parts)
    if shape == "two":
        mid = extras[0] if extras else "이어서 한 줄을 더 적음"
        rest = extras[1:]
        text = f"{core} {mid}."
        if rest:
            text = text + " " + " ".join(rest)
        return text
    if shape == "list":
        items = [core] + extras
        return " / ".join(items)
    tail = " ".join(extras) if extras else "참고만 하면 됨"
    return f"{core} ({tail})"


def _answer(prompt: str, quality: str, rng: np.random.Generator) -> str:
    # 빈 응답은 품질과 상관없이 가끔 섞음
    if rng.random() < 0.04:
        return ""
    core = _core(prompt, quality, rng)
    return _shape_and_length(core, rng)


def _winner(qa: str, qb: str, rng: np.random.Generator) -> tuple[int, int, int]:
    rank = {"good": 2, "mid": 1, "bad": 0}
    sa, sb = rank[qa], rank[qb]
    # 품질이 같아도 가끔 한쪽을 고름
    noise = rng.normal(0, 0.15)
    diff = (sa - sb) + noise
    if abs(diff) < 0.35:
        return (0, 0, 1)
    # 아주 가끔 라벨을 뒤집음
    if rng.random() < 0.08:
        diff = -diff
    if diff > 0:
        return (1, 0, 0)
    return (0, 1, 0)


def _maybe_null_turns(text: str, rng: np.random.Generator) -> list:
    if text == "":
        return [None]
    if rng.random() < 0.12:
        return [text, None]
    if rng.random() < 0.18:
        cut = max(1, len(text) // 2)
        return [text[:cut], text[cut:]]
    return [text]


def _row(row_id: int, prompt: str, rng: np.random.Generator, with_label: bool) -> dict:
    model_a, model_b = rng.choice(MODELS, size=2, replace=False)
    qualities = np.array(["good", "mid", "bad"])
    qa = str(rng.choice(qualities, p=[0.40, 0.35, 0.25]))
    qb = str(rng.choice(qualities, p=[0.30, 0.40, 0.30]))
    prompt_turns = [prompt]
    if rng.random() < 0.2:
        prompt_turns = [prompt, "조금만 더 짧게 말해 줘"]
    if rng.random() < 0.08:
        prompt_turns = [prompt, None]
    resp_a = _answer(prompt, qa, rng)
    resp_b = _answer(prompt, qb, rng)
    out = {
        "id": row_id,
        "prompt": _json_list(prompt_turns),
        "response_a": _json_list(_maybe_null_turns(resp_a, rng)),
        "response_b": _json_list(_maybe_null_turns(resp_b, rng)),
    }
    if with_label:
        wa, wb, wt = _winner(qa, qb, rng)
        out["model_a"] = str(model_a)
        out["model_b"] = str(model_b)
        out["winner_model_a"] = wa
        out["winner_model_b"] = wb
        out["winner_tie"] = wt
    return out


def make_frames(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    if len(PROMPTS) < N_TRAIN_PROMPT + N_TEST_PROMPT:
        raise ValueError("질문 틀이 부족함")
    train_prompts = PROMPTS[:N_TRAIN_PROMPT]
    test_prompts = PROMPTS[N_TRAIN_PROMPT : N_TRAIN_PROMPT + N_TEST_PROMPT]
    train_rows = []
    row_id = 1000
    for prompt in train_prompts:
        # 같은 prompt를 여러 행에 넣음
        n_rep = 3 if rng.random() < 0.7 else 2
        for _ in range(n_rep):
            train_rows.append(_row(row_id, prompt, rng, with_label=True))
            row_id += 1
    test_rows = []
    for i, prompt in enumerate(test_prompts):
        n_rep = 2 if i < 6 else 1
        for _ in range(n_rep):
            test_rows.append(_row(row_id, prompt, rng, with_label=False))
            row_id += 1
    train = pd.DataFrame(train_rows)
    test = pd.DataFrame(test_rows)
    sample = pd.DataFrame(
        {
            "id": test["id"],
            "winner_model_a": 1 / 3,
            "winner_model_b": 1 / 3,
            "winner_tie": 1 / 3,
        }
    )
    train_cols = [
        "id",
        "model_a",
        "model_b",
        "prompt",
        "response_a",
        "response_b",
        "winner_model_a",
        "winner_model_b",
        "winner_tie",
    ]
    test_cols = ["id", "prompt", "response_a", "response_b"]
    return train[train_cols], test[test_cols], sample


def write_mock_csv(out_dir: Path, seed: int = SEED) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test, sample = make_frames(seed)
    paths = {
        "train": out_dir / "mock_train.csv",
        "test": out_dir / "mock_test.csv",
        "sample": out_dir / "mock_sample_submission.csv",
    }
    train.to_csv(paths["train"], index=False)
    test.to_csv(paths["test"], index=False)
    sample.to_csv(paths["sample"], index=False)
    return paths


def main() -> None:
    here = Path(__file__).resolve().parent
    out_dir = here / "data"
    paths = write_mock_csv(out_dir)
    train = pd.read_csv(paths["train"])
    test = pd.read_csv(paths["test"])
    print("모의 데이터임. 대회 데이터가 아님")
    print("저장 폴더 data")
    print("mock_train 행 수", len(train))
    print("mock_test 행 수", len(test))
    print("칸", list(train.columns))
    print("학습 질문 수", N_TRAIN_PROMPT)
    print("테스트 질문 수", N_TEST_PROMPT)


if __name__ == "__main__":
    main()
