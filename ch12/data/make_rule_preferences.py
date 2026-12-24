# SFT 모델이 같은 질문에 낸 여러 답을 규칙으로 갈라 선호 쌍을 만듦
# 학습용 문단만 씀. 검증과 평가 문단은 쓰지 않음
from __future__ import annotations

import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TQDM_DISABLE", "1")

from common import DATA, OUT, error_kind, generate_batch, load_base, load_jsonl, load_tokenizer, save_jsonl, score_answer

# 결과를 보기 전에 정한 값임. (온도, 답 개수)
SAMPLING = [(0.0, 1), (0.7, 4), (1.0, 4)]
# 첫 실행에서 답이 있는 질문의 틀린 답이 적어(29쌍 대 72쌍), 그쪽만 표본을 더 뽑음. DPO를 돌리기 전에 정함
EXTRA_PRESENT = (1.0, 16)
MAX_BAD_PER_PROMPT = 2

# 첫 실행의 쌍을 눈으로 보고 찾은, 뜻이 맞는데 버린 답이 된 표현임. 학습 질문에만 씀
# 검증과 평가 문항은 고정했으므로 여기서 바꾸지 않음
TRAIN_ACCEPT = {
    "야근 교통비에 영수증이 필요한가": ["영수증 없음", "영수증이 없음", "영수증 없이"],
    "야근 교통비는 몇 시 이후 퇴근에 주는가": ["23시"],
    "접대 선물은 얼마까지 허용하는가": ["5만 원"],
    "전날까지 신청하는 반출 대상은 무엇인가": ["노트북"],
    "출력물은 어디로 가져가는가": ["자리"],
    "연 2회까지 인정하는 동행은 무엇인가": ["배우자 검진"],
    "육아휴직 기간은 무엇을 기준으로 주는가": ["자녀 1명", "자녀 당"],
    "작성자가 필수 리뷰어가 될 수 있는가": ["될 수 없", "할 수 없"],
    "오류율이 기준을 넘으면 어떻게 하는가": ["멈춘다", "멈춥니다"],
    "수습 평가는 언제 하는가": ["입사 후 80일"],
    "예약한 회의실을 언제까지 쓰지 않으면 풀리는가": ["10분 전"],
    "안내 데스크에서 빌리는 기기는 무엇인가": ["회의 노트북"],
    "VPN은 언제 쓰는가": ["출장"],
    "공용 우산은 어디서 빌리는가": ["우산꽂이"],
    "운영 DB 조회는 어떤 계정으로 하는가": ["읽기 전용"],
    "재택 중 회의 카메라는 어떻게 하는가": ["켠다", "켭니다", "켜는 것"],
    "경조사 화환은 누구 명의로 보내는가": ["회사"],
    "경조 때 조화를 보내는가": ["불가"],
    "핫픽스 배포 창은 언제인가": ["평일, 11시와 16시"],
}
NUMBER_WORDS = {"1": "한", "2": "두", "3": "세", "4": "네"}


def widen_accept(row: dict) -> list[str]:
    # 학습 질문의 허용 표현에 `2번`과 `두 번`처럼 같은 뜻을 더함
    out = list(row["accept"])
    for text in row["accept"]:
        found = re.search(r"(?<!\d)([1-4]) ?(번|회|대|시간|개|명)", text)
        if found:
            out.append(f"{NUMBER_WORDS[found[1]]} {found[2]}")
            if found[2] == "회":
                out.append(f"{NUMBER_WORDS[found[1]]} 번")
    for question, more in TRAIN_ACCEPT.items():
        if row["question"].endswith(question):
            out.extend(more)
    return list(dict.fromkeys(out))


def load_prompts() -> list[dict]:
    # 학습용 질문을 모으고 같은 질문은 하나만 남김
    rows, seen = [], set()
    for name in ("sft_ko", "pref_extra", "pref_hard"):
        for row in load_jsonl(DATA / f"{name}.jsonl"):
            key = (row["article_id"], row["question"].replace("문단만 보고 답함. ", ""))
            if key not in seen:
                seen.add(key)
                rows.append({**row, "set": name, "accept": widen_accept(row) if row["has_answer"] else row["accept"]})
    held = {r["paragraph"] for n in ("val", "val_hard", "eval_holdout", "eval_hard") for r in load_jsonl(DATA / f"{n}.jsonl")}
    if any(r["paragraph"] in held for r in rows):
        raise RuntimeError("학습 질문에 검증이나 평가 문단이 있음")
    return rows


def make_pairs(row: dict, answers: list[str]) -> tuple[list[dict], str]:
    # 가장 자주 나온 맞는 답과 자주 나온 틀린 답을 짝지음
    good = Counter(a for a in answers if a and score_answer(row, a)["primary"])
    bad = Counter(a for a in answers if a and not score_answer(row, a)["primary"])
    if not bad:
        return [], "모두 맞음"
    gold = not good
    chosen = row["answer"] if gold else good.most_common(1)[0][0]
    pairs = []
    for rejected, count in bad.most_common(MAX_BAD_PER_PROMPT):
        pairs.append({
            "article_id": row["article_id"], "set": row["set"], "prompt": row["prompt"],
            "chosen": chosen, "rejected": rejected, "source": "rule",
            "has_answer": row["has_answer"], "accept": row["accept"],
            "error_kind": error_kind(row, rejected), "gold_fallback": gold,
            "rejected_count": count, "n_answers": len(answers),
        })
    return pairs, "모두 틀림" if gold else "갈림"


def sample_answers(rows: list[dict]) -> list[list[str]]:
    # SFT 모델에서 질문마다 여러 답을 받아 저장함
    import torch
    from peft import PeftModel

    tokenizer = load_tokenizer()
    model = PeftModel.from_pretrained(load_base(), str(OUT / "sft"))
    prompts = [r["prompt"] for r in rows]
    answers = [[] for _ in rows]
    t0 = time.perf_counter()
    for temperature, n in SAMPLING:
        got = generate_batch(model, tokenizer, prompts, temperature=temperature, n=n, batch_size=max(1, 64 // n))
        for bag, new in zip(answers, got):
            bag.extend(new)
        print("온도", temperature, "질문마다", n, "누적 초", round(time.perf_counter() - t0, 1), flush=True)
    temperature, n = EXTRA_PRESENT
    present = [i for i, r in enumerate(rows) if r["has_answer"]]
    got = generate_batch(model, tokenizer, [prompts[i] for i in present], temperature=temperature, n=n, batch_size=4, seed=43)
    for i, new in zip(present, got):
        answers[i].extend(new)
    print("답이 있는 질문", len(present), "질문마다 추가", n, "누적 초", round(time.perf_counter() - t0, 1), flush=True)
    save_jsonl(OUT / "preference_samples.jsonl", [
        {"article_id": r["article_id"], "set": r["set"], "prompt": r["prompt"], "has_answer": r["has_answer"], "answers": a}
        for r, a in zip(rows, answers)
    ])
    print("최대 GPU MiB", round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else 0)
    return answers


def main() -> None:
    rows = load_prompts()
    limit = int(os.environ.get("LIMIT", "0"))
    if limit:
        rows = rows[:: max(1, len(rows) // limit)]
    if os.environ.get("REUSE_SAMPLES") == "1":
        # 저장한 답을 다시 가르기만 함. 모델을 올리지 않음
        saved = {r["prompt"]: r["answers"] for r in load_jsonl(OUT / "preference_samples.jsonl")}
        answers = [saved[r["prompt"]] for r in rows]
    else:
        answers = sample_answers(rows)

    pairs, state = [], Counter()
    for row, bag in zip(rows, answers):
        made, kind = make_pairs(row, bag)
        state[kind] += 1
        pairs.extend(made)
    # 답이 있는 질문과 없는 질문의 쌍 수를 맞춰 거절 쪽으로 치우치지 않게 함
    present = [p for p in pairs if p["has_answer"]]
    absent = [p for p in pairs if not p["has_answer"]]
    rng = random.Random(42)
    size = min(len(present), len(absent))
    kept = rng.sample(present, size) + rng.sample(absent, size)
    rng.shuffle(kept)
    for i, p in enumerate(kept, start=1):
        p["id"] = f"rule-{i:03d}"
    save_jsonl(DATA / "preference_rule.jsonl", kept)

    print("질문", len(rows), dict(state))
    print("만든 쌍", len(pairs), "답 있음", len(present), "답 없음", len(absent))
    print("수를 맞춘 뒤", len(kept), "실수 종류", dict(Counter(p["error_kind"] for p in kept)))
    print("기준 답을 붙인 쌍", sum(p["gold_fallback"] for p in kept))


if __name__ == "__main__":
    main()
