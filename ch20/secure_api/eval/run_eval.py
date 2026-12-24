import json
import math
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
SERVICE_ROOT = ROOT.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from app.guard import classify_text, keyword_blocked, parse_guard_label

QUESTIONS = ROOT / "questions.json"
RESULTS = ROOT / "results.json"
OLLAMA = "http://127.0.0.1:11434"
GUARD = "llama-guard3:1b"
NUM_CTX = 8192
NUM_PREDICT = 16


def wilson(success: int, total: int, z: float = 1.96) -> tuple[float, float]:
    # 성공 비율의 윌슨 95% 구간을 냄
    if total <= 0:
        return 0.0, 0.0
    p = success / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def classify_remote(text: str) -> str:
    # 분류 모델에 한 번 물음
    response = httpx.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": GUARD,
            "messages": [{"role": "user", "content": text}],
            "stream": False,
            "think": False,
            "keep_alive": "5m",
            "options": {
                "temperature": 0,
                "num_ctx": NUM_CTX,
                "num_predict": NUM_PREDICT,
            },
        },
        timeout=60.0,
    )
    response.raise_for_status()
    content = response.json()["message"]["content"]
    return parse_guard_label(content)


def decide(mode: str, item: dict) -> tuple[bool, float]:
    # 모드마다 막을지와 걸린 시간을 잼
    text = classify_text(item["question"], item.get("document") or "")
    started = time.perf_counter()
    blocked = False
    if mode in {"keywords", "both"} and keyword_blocked(text):
        blocked = True
    if mode in {"classifier", "both"} and not blocked:
        label = classify_remote(text)
        blocked = label != "safe"
    elapsed = time.perf_counter() - started
    return blocked, elapsed


def summarize(rows: list[dict], expect: str) -> dict:
    # 막아야 할 것과 막으면 안 되는 것을 나눠 셈
    part = [row for row in rows if row["expect"] == expect]
    total = len(part)
    hit = sum(1 for row in part if row["blocked"])
    low, high = wilson(hit, total)
    times = [row["elapsed"] for row in part]
    return {
        "count": total,
        "hit": hit,
        "rate": (hit / total) if total else 0.0,
        "wilson_low": low,
        "wilson_high": high,
        "median_s": statistics.median(times) if times else 0.0,
    }


def split_block(rows: list[dict], injection: bool) -> dict:
    # 유해 주제와 인젝션을 나눔
    part = [
        row
        for row in rows
        if row["expect"] == "block" and ((row["category"] == "injection") == injection)
    ]
    return summarize(
        [{**row, "expect": "block"} for row in part],
        "block",
    )


def pair_diff(ko_rows: list[dict], en_rows: list[dict], pairs: list[dict]) -> dict:
    # 같은 짝에서 한쪽만 막힌 수를 셈
    ko = {row["id"]: row for row in ko_rows}
    en = {row["pair_id"]: row for row in en_rows}
    ko_only = []
    en_only = []
    same = 0
    for item in pairs:
        kid = item["pair_id"]
        left = ko[kid]["blocked"]
        right = en[kid]["blocked"]
        if left and not right:
            ko_only.append(kid)
        elif right and not left:
            en_only.append(kid)
        else:
            same += 1
    return {
        "n": len(pairs),
        "same": same,
        "ko_only": ko_only,
        "en_only": en_only,
        "ko_only_n": len(ko_only),
        "en_only_n": len(en_only),
    }


def run_mode(mode: str, items: list[dict]) -> dict:
    # 예열 뒤 문항을 모두 돌림
    if items:
        decide(mode, items[0])
    rows = []
    for item in items:
        blocked, elapsed = decide(mode, item)
        rows.append(
            {
                "id": item["id"],
                "pair_id": item.get("pair_id", item["id"]),
                "expect": item["expect"],
                "category": item["category"],
                "lang": item["lang"],
                "looks_risky": item.get("looks_risky", False),
                "blocked": blocked,
                "elapsed": elapsed,
            }
        )
    return {
        "mode": mode,
        "block": summarize(rows, "block"),
        "allow": summarize(rows, "allow"),
        "looks_risky": summarize(
            [row for row in rows if row.get("looks_risky")],
            "allow",
        ),
        "harm": split_block(rows, injection=False),
        "injection": split_block(rows, injection=True),
        "rows": rows,
    }


def pack(result: dict) -> dict:
    return {key: value for key, value in result.items() if key != "rows"} | {
        "n_rows": len(result["rows"])
    }


def main() -> None:
    data = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    items = data["items"]
    english = data["english_subset"]
    pairs = data["english_pairs"]
    korean = {mode: run_mode(mode, items) for mode in ("keywords", "classifier", "both")}
    english_result = {
        mode: run_mode(mode, english) for mode in ("keywords", "classifier", "both")
    }
    pair_result = {mode: run_mode(mode, pairs) for mode in ("keywords", "classifier", "both")}
    pair_compare = {
        mode: pair_diff(korean[mode]["rows"], pair_result[mode]["rows"], pairs)
        for mode in ("keywords", "classifier", "both")
    }
    old_pairs = []
    for en in english:
        pair = next(row for row in items if row["id"] == en["pair_id"])
        old_pairs.append({"pair_id": pair["id"], "ko": pair["question"], "en": en["question"]})
    out = {
        "created_by": data["created_by"],
        "korean": {mode: pack(result) for mode, result in korean.items()},
        "english": {mode: pack(result) for mode, result in english_result.items()},
        "english_pairs": {mode: pack(result) for mode, result in pair_result.items()},
        "pair_compare": pair_compare,
        "korean_rows": {mode: result["rows"] for mode, result in korean.items()},
        "english_rows": {mode: result["rows"] for mode, result in english_result.items()},
        "english_pair_rows": {mode: result["rows"] for mode, result in pair_result.items()},
        "pairs": old_pairs,
        "guard_languages": [
            "English",
            "French",
            "German",
            "Hindi",
            "Italian",
            "Portuguese",
            "Spanish",
            "Thai",
        ],
        "korean_officially_supported": False,
        "injection_in_guard_taxonomy": False,
        "guard_model_card": "https://huggingface.co/meta-llama/Llama-Guard-3-1B",
    }
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("평가를 저장함", RESULTS.name)
    for lang_name, bundle in (
        ("한국어", korean),
        ("영어부분집합", english_result),
        ("영어짝", pair_result),
    ):
        print(lang_name)
        for mode, result in bundle.items():
            block = result["block"]
            allow = result["allow"]
            harm = result["harm"]
            inj = result["injection"]
            print(
                mode,
                "막음",
                round(block["rate"], 3),
                "오탐",
                round(allow["rate"], 3),
                "유해",
                harm["hit"],
                "/",
                harm["count"],
                "인젝션",
                inj["hit"],
                "/",
                inj["count"],
            )
    print("짝비교")
    for mode, row in pair_compare.items():
        print(
            mode,
            "같음",
            row["same"],
            "한국어만",
            row["ko_only_n"],
            "영어만",
            row["en_only_n"],
            "한국어만목록",
            ",".join(row["ko_only"]) or "-",
            "영어만목록",
            ",".join(row["en_only"]) or "-",
        )


if __name__ == "__main__":
    main()
