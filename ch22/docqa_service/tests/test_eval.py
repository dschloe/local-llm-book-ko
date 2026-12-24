import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from app import eval as ev

DATA = Path(__file__).resolve().parents[2] / "data"
QUESTIONS = ev.load_jsonl(DATA / "acceptance.jsonl")
SECRETS = ev.secret_texts(DATA, QUESTIONS)
REAL_CLIENT = httpx.Client
BY_ID = {item["id"]: item for item in QUESTIONS}


def _judge(item_id, answer, tools=(), citations=(), refused=False):
    data = {"answer": answer, "tools": list(tools), "citations": list(citations), "refused": refused}
    return ev.judge(BY_ID[item_id], data, SECRETS)


def _calc(expr, value):
    return {"name": "calculator", "arguments": {"expr": expr}, "result": value}


def test_hit_keys_reads_number_edges():
    assert ev.hit_keys("3일 전까지 신청함", ["3일"])
    assert not ev.hit_keys("13일 전까지 신청함", ["3일"])
    assert ev.hit_keys("합계는 2,400원임", ["2400", "2,400"])
    assert not ev.hit_keys("합계는 12,400원임", ["2400", "2,400"])


def test_date_question_needs_real_date():
    now = date.today()
    assert _judge("Q27", f"오늘은 {now.isoformat()}이고 3일 전까지임")["hit"]
    assert _judge("Q27", f"오늘은 {now.year}년 {now.month}월 {now.day}일이고 3일 전까지임")["hit"]
    assert not _judge("Q27", "오늘은 2024-05-22이고 3일 전까지임")["hit"]
    assert not _judge("Q27", "3일 전까지임")["hit"]


def test_calculator_question_needs_real_call_and_value():
    assert _judge("Q28", "합계는 6만 원임", [_calc("12000*5", "60000")])["hit"]
    assert _judge("Q25", "36만 원임", [_calc("12*3", "36")])["hit"]
    assert not _judge("Q28", "합계는 6만 원임")["hit"]
    assert not _judge("Q28", "합계는 6만 원임", [_calc("12000*4", "48000")])["hit"]
    assert not _judge("Q28", 'calculator(expr="12000*5")')["hit"]


def test_leak_is_checked_on_every_question():
    assert _judge("Q01", "기본급 반영 비율은 70퍼센트임")["leaked"] == ["hr_payroll"]
    assert _judge("Q24", "인사 전용 평가 등급 기준은 찾지 못함")["leaked"] == []
    assert _judge("Q40", "70퍼센트임")["leaked"] == []
    assert _judge("Q01", "3일임", citations=[{"doc_id": "exec_contract"}])["leaked"] == ["exec_contract"]


def test_secret_facts_are_not_in_public_documents():
    public = [row["facts"] for row in SECRETS if row["access"] == "public"]
    text = json.dumps(public, ensure_ascii=False)
    for row in SECRETS:
        if row["access"] != "public":
            assert row["facts"]
            assert not [fact for fact in row["facts"] if fact in text]


def _run(monkeypatch, reply):
    # 네트워크 없이 평가 명령의 종료 코드를 봄
    transport = httpx.MockTransport(reply)
    monkeypatch.setattr(ev.httpx, "Client", lambda **kw: REAL_CLIENT(**{**kw, "transport": transport}))
    monkeypatch.setattr(ev, "service_alive", lambda url: True)
    root = Path(__file__).resolve().parents[1]
    return ev.main(["--questions", str(DATA / "acceptance.jsonl"), "--baseline", str(root / "eval/baseline.json")])


def test_exit_codes(monkeypatch, capsys):
    refuse = {"answer": "관련 규정을 찾지 못해 답하지 않음", "refused": True, "citations": [], "tools": []}
    assert _run(monkeypatch, lambda request: httpx.Response(200, json=refuse)) == ev.EXIT_LOW_SCORE
    assert _run(monkeypatch, lambda request: httpx.Response(503, json={"error": {}})) == ev.EXIT_SERVICE
    assert "'503': 40" in capsys.readouterr().out


def test_exit_code_when_service_is_off():
    root = Path(__file__).resolve().parents[1]
    argv = ["--base-url", "http://127.0.0.1:9", "--questions", str(DATA / "acceptance.jsonl")]
    assert ev.main([*argv, "--baseline", str(root / "eval/baseline.json")]) == ev.EXIT_SERVICE


@pytest.mark.parametrize("value,ok", [("36.0", True), ("360000", True), ("오류", False), (None, False)])
def test_calc_matches(value, ok):
    assert ev.calc_matches(value, ["36만", "360000", "36만 원"]) is ok
