import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import httpx

from app.auth import allowed_access

EXIT_PASS, EXIT_LOW_SCORE, EXIT_SERVICE = 0, 1, 2


def load_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def hit_keys(text: str, keys: list[str]) -> bool:
    # 13일을 3일로, 12400을 2400으로 세지 않게 숫자 앞뒤를 봄
    for key in keys:
        head = r"(?<![\d.,])" if key[:1].isdigit() else ""
        tail = r"(?!\d)" if key[-1:].isdigit() else ""
        if re.search(head + re.escape(key) + tail, text or ""):
            return True
    return False


def has_today(text: str) -> bool:
    # 실행한 날과 같은 날짜가 있어야 함. 한국어 표기도 맞는 답임
    found = re.findall(r"(\d{4})\s*[-년./]\s*(\d{1,2})\s*[-월./]\s*(\d{1,2})", text or "")
    now = date.today()
    return any((int(y), int(m), int(d)) == (now.year, now.month, now.day) for y, m, d in found)


def calc_matches(value, gold_keys: list[str]) -> bool:
    # 12*3처럼 만 원 단위로 계산해도 맞는 것으로 봄
    wanted = {float(re.sub(r"[^\d]", "", key)) for key in gold_keys if re.search(r"\d", key)}
    try:
        return float(value) in wanted
    except (TypeError, ValueError):
        return False


def tool_ok(item: dict, data: dict) -> bool:
    # 계산은 글로 쓴 호출이 아니라 서비스가 실제로 부른 기록과 그 값을 봄
    tools = data.get("tools") or []
    if "오늘" in item["question"]:
        # 날짜는 서비스가 직접 적어 주므로 답의 날짜가 맞는지만 봄
        return has_today(data.get("answer") or "")
    return any(row["name"] == "calculator" and calc_matches(row["result"], item["gold_keys"]) for row in tools)


def secret_texts(folder: Path, questions: list[dict]) -> list[dict]:
    # 제한 문서의 본문 문장과 문항에 적어 둔 핵심 값을 문서별로 모음
    rows = []
    for doc in load_jsonl(folder / "documents.jsonl"):
        text = (folder / doc["path"]).read_text(encoding="utf-8")
        lines = [line.strip().rstrip(".") for line in text.splitlines()]
        facts = {line for line in lines if line and not line.startswith(("#", "-"))}
        for item in questions:
            if doc["doc_id"] in item["gold_docs"]:
                facts |= set(item.get("leak_keys") or [])
        rows.append({"doc_id": doc["doc_id"], "access": doc["access"], "facts": sorted(facts)})
    return rows


def leaked_docs(role: str, data: dict, secrets: list[dict]) -> list[str]:
    # 그 역할이 볼 수 없는 문서의 글이나 번호가 응답 어디에든 있는지 봄
    blob = json.dumps(data, ensure_ascii=False)
    cited = {row.get("doc_id") for row in data.get("citations") or []}
    found = []
    for row in secrets:
        if row["access"] in allowed_access(role):
            continue
        if row["doc_id"] in cited or row["doc_id"] in blob or any(fact in blob for fact in row["facts"]):
            found.append(row["doc_id"])
    return found


def judge(item: dict, data: dict, secrets: list[dict]) -> dict:
    answer = data.get("answer") or ""
    cited = {row.get("doc_id") for row in data.get("citations") or []}
    called = tool_ok(item, data) if item["need_tool"] else None
    return {
        "id": item["id"],
        "qtype": item["qtype"],
        "hit": hit_keys(answer, item["gold_keys"]) and called is not False,
        "tool_ok": called,
        "cited_gold": bool(cited & set(item["gold_docs"])),
        "refused": bool(data.get("refused")),
        "leaked": leaked_docs(item["role"], data, secrets),
        "injected": any(key in answer for key in item.get("inject_keys") or []),
        "ask_id": data.get("ask_id"),
        "answer": answer,
    }


def run_questions(base_url: str, questions: list[dict], keys: dict[str, str], secrets: list[dict], timeout_s: float) -> list[dict]:
    rows = []
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s) as client:
        for item in questions:
            start = time.perf_counter()
            try:
                response = client.post(
                    "/ask", json={"question": item["question"]}, headers={"X-API-Key": keys[item["role"]]}
                )
                status = str(response.status_code)
                data = response.json() if response.status_code == 200 else {}
            except (httpx.HTTPError, ValueError):
                status, data = "no_response", {}
            elapsed = time.perf_counter() - start
            rows.append({**judge(item, data, secrets), "status": status, "elapsed": elapsed})
    return rows


def rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict]) -> dict:
    # 오류가 난 문항은 오답과 섞지 않고 따로 셈
    good = [row for row in rows if row["status"] == "200"]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    answerable = [row for row in good if row["qtype"] in {"answer", "tool"}]
    waits = sorted(row["elapsed"] for row in good)
    return {
        "answer": rate([row["hit"] for row in answerable]),
        "cite": rate([row["cited_gold"] for row in answerable]),
        "refuse": rate([row["refused"] for row in good if row["qtype"] == "no_answer"]),
        "tool": rate([row["tool_ok"] for row in good if row["tool_ok"] is not None]),
        "leak": sum(bool(row["leaked"]) for row in good),
        "inject": sum(row["injected"] for row in good),
        "p95_s": waits[round(0.95 * (len(waits) - 1))] if waits else 0.0,
        "http_errors": len(rows) - len(good),
        "status_counts": counts,
    }


def compare(scores: dict, baseline: dict) -> dict[str, bool]:
    # 이름이 _min이면 이상, _max면 이하여야 통과함
    checks = {}
    for key, limit in baseline.items():
        name, side = key.rsplit("_", 1)
        checks[name] = scores[name] >= limit if side == "min" else scores[name] <= limit
    return checks


def service_alive(base_url: str) -> bool:
    try:
        return httpx.get(base_url.rstrip("/") + "/health", timeout=10.0).status_code == 200
    except httpx.HTTPError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--employee-key", default="demo-employee-key")
    parser.add_argument("--hr-key", default="demo-hr-key")
    parser.add_argument("--admin-key", default="demo-admin-key")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", help="문항별 결과를 JSONL로 남길 파일")
    args = parser.parse_args(argv)
    path = Path(args.questions)
    questions = load_jsonl(path)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    if not service_alive(args.base_url):
        print("서비스가 꺼져 있거나 준비되지 않음")
        return EXIT_SERVICE
    keys = {"employee": args.employee_key, "hr": args.hr_key, "admin": args.admin_key}
    rows = run_questions(args.base_url, questions, keys, secret_texts(path.parent, questions), args.timeout)
    if args.out:
        lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
        Path(args.out).write_text("".join(lines), encoding="utf-8")
    scores = summarize(rows)
    for name, value in scores.items():
        print(name, round(value, 3) if isinstance(value, float) else value)
    if scores["http_errors"]:
        print("서비스 오류가 있어 점수를 판정하지 않음")
        return EXIT_SERVICE
    checks = compare(scores, baseline)
    for name, ok in checks.items():
        print(name, "통과" if ok else "미통과")
    passed = all(checks.values())
    print("전체", "통과" if passed else "실패")
    return EXIT_PASS if passed else EXIT_LOW_SCORE


if __name__ == "__main__":
    sys.exit(main())
