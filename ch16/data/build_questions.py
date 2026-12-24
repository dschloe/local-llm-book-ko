"""정답 문자 범위를 찾아 questions.jsonl을 만듦."""

import json
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "policy_docs"
OUT = ROOT / "questions.jsonl"

HEADER_RE = re.compile(r"^#?\s*다온테크 내부문서")
FOOTER_RE = re.compile(r"^다온테크 (인사팀|재무팀|정보보안팀|준법팀)")


def extract_raw(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n".join(pages)
    return path.read_text(encoding="utf-8-sig")


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    kept = []
    blank = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if HEADER_RE.match(stripped) or FOOTER_RE.match(stripped):
            continue
        if stripped.startswith("## "):
            stripped = stripped[3:]
        elif stripped.startswith("# "):
            stripped = stripped[2:]
        if stripped == "":
            blank += 1
            if blank <= 1:
                kept.append("")
            continue
        blank = 0
        kept.append(stripped)
    return "\n".join(kept).strip() + "\n"


def load_cleaned():
    rows = {}
    for path in sorted(DOCS.iterdir()):
        if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        rows[path.stem] = clean_text(extract_raw(path))
    return rows


def find_span(cleaned, doc_id, phrase):
    text = cleaned[doc_id]
    start = text.find(phrase)
    if start < 0:
        raise ValueError(f"{doc_id}에서 구절을 찾지 못함: {phrase}")
    if text.find(phrase, start + 1) >= 0:
        raise ValueError(f"{doc_id}에서 구절이 두 번 나옴: {phrase}")
    return {"doc_id": doc_id, "start": start, "end": start + len(phrase), "text": phrase}


# golds: 사실마다 답이 되는 위치 목록. 하나라도 조각에 전부 들어가면 그 사실을 찾은 것으로 봄
QUESTIONS = [
    {"id": "Q01", "question": "연차휴가는 사용 예정일 며칠 전까지 신청하나", "qtype": "그대로 묻기", "keywords": ["3일"],
     "golds": [[("hr_leave", "사용 예정일 3일 전까지")]]},
    {"id": "Q02", "question": "병가는 연 최대 며칠까지 쓸 수 있나", "qtype": "그대로 묻기", "keywords": ["30일"],
     "golds": [[("hr_leave", "연 최대 30일까지")]]},
    {"id": "Q03", "question": "재택근무는 주 몇 회까지 가능한가", "qtype": "그대로 묻기", "keywords": ["2회"],
     "golds": [[("hr_worktime", "주 2회까지")]]},
    {"id": "Q04", "question": "국내출장은 출발 며칠 전까지 신청하나", "qtype": "그대로 묻기", "keywords": ["2일"],
     "golds": [[("hr_travel", "국내출장은 출발 2일 전까지"), ("hr_travel", "국내 당일 | 출발 2일 전"), ("hr_travel", "국내 숙박 | 출발 2일 전")]]},
    {"id": "Q05", "question": "국내 출장 숙박비 한도는 얼마인가", "qtype": "그대로 묻기", "keywords": ["12만"],
     "golds": [[("fin_expense", "국내 출장 숙박비 한도는 1박 12만 원이다"), ("fin_expense", "국내 숙박 | 12만 원")]]},
    {"id": "Q06", "question": "회사 노트북 반출 기간은 최대 며칠인가", "qtype": "그대로 묻기", "keywords": ["14일"],
     "golds": [[("sec_device", "반출 기간은 최대 14일")]]},
    {"id": "Q07", "question": "비밀번호는 몇 글자 이상이어야 하나", "qtype": "그대로 묻기", "keywords": ["12글자"],
     "golds": [[("it_account", "12글자 이상이어야 한다"), ("it_account", "비밀번호 길이 | 12글자 이상")]]},
    {"id": "Q08", "question": "자기계발비는 연 얼마를 지원하나", "qtype": "그대로 묻기", "keywords": ["40만"],
     "golds": [[("welfare", "자기계발비 40만 원"), ("welfare", "자기계발비 | 연 40만 원")]]},
    {"id": "Q09", "question": "거래처 선물은 얼마를 넘기면 신고하나", "qtype": "그대로 묻기", "keywords": ["5만"],
     "golds": [[("ethics", "5만 원을 넘기면")]]},
    {"id": "Q10", "question": "고객 상담 기록은 몇 년 보관하나", "qtype": "그대로 묻기", "keywords": ["3년"],
     "golds": [[("privacy", "고객 상담 기록은 3년 보관"), ("privacy", "고객 상담 기록 | 3년")]]},
    {"id": "Q11", "question": "50만 원 이하 구매는 누구 승인만으로 진행하나", "qtype": "그대로 묻기", "keywords": ["팀장"],
     "golds": [[("procurement", "팀장 승인만으로 진행한다"), ("procurement", "50만 원 이하 | 팀장 승인")]]},
    {"id": "Q12", "question": "본인 결혼 경조사 휴가는 며칠인가", "qtype": "그대로 묻기", "keywords": ["5일"],
     "golds": [[("hr_leave", "본인 결혼 | 5일")]]},
    {"id": "Q13", "question": "개인 사정으로 하루 쉬려면 며칠 전에 알려야 하나", "qtype": "바꿔 말하기", "keywords": ["3일"],
     "golds": [[("hr_leave", "사용 예정일 3일 전까지")]]},
    {"id": "Q14", "question": "몸이 아파 사흘을 넘겨 결근하면 무엇을 내야 하나", "qtype": "바꿔 말하기", "keywords": ["진단서"],
     "golds": [[("hr_leave", "연속 3일을 넘기면 진단서")]]},
    {"id": "Q15", "question": "집에서 일할 때 연락이 닿아야 하는 시간대는 언제인가", "qtype": "바꿔 말하기", "keywords": ["10시", "16시"],
     "golds": [[("hr_worktime", "코어타임 10시부터 16시까지")]]},
    {"id": "Q16", "question": "지방으로 하루 다녀오는 일은 언제까지 올려야 하나", "qtype": "바꿔 말하기", "keywords": ["2일"],
     "golds": [[("hr_travel", "국내출장은 출발 2일 전까지"), ("hr_travel", "국내 당일 | 출발 2일 전"), ("hr_travel", "국내 숙박 | 출발 2일 전")]]},
    {"id": "Q17", "question": "밤늦게 귀가하면 이동 비용을 받을 수 있나", "qtype": "바꿔 말하기", "keywords": ["택시", "10시"],
     "golds": [[("fin_expense", "밤 10시 이후 귀가하는 경우 택시비"), ("fin_expense", "심야 택시 | 실비")]]},
    {"id": "Q18", "question": "지급받은 기기를 거처로 가져가려면 어디에 올리나", "qtype": "바꿔 말하기", "keywords": ["세이프박스"],
     "golds": [[("sec_device", "세이프박스 반출 신청")]]},
    {"id": "Q19", "question": "편지함에 들어갈 때 손안의 기기로 한 번 더 확인해야 하나", "qtype": "바꿔 말하기", "keywords": ["휴대전화"],
     "golds": [[("it_account", "메일 로그인 때 휴대전화 인증을 켠다")]]},
    {"id": "Q20", "question": "접속 암호는 얼마나 자주 바꾸나", "qtype": "바꿔 말하기", "keywords": ["90일"],
     "golds": [[("it_account", "비밀번호는 90일마다 바꾼다"), ("it_account", "변경 주기 | 90일")]]},
    {"id": "Q21", "question": "서른이 넘은 직원의 병원 검사는 몇 해에 한 번인가", "qtype": "바꿔 말하기", "keywords": ["2년"],
     "golds": [[("welfare", "2년에 한 번 회사 지정 병원"), ("welfare", "건강검진 | 2년 1회")]]},
    {"id": "Q22", "question": "바깥 업체에서 온 선물을 얼마를 넘기면 알려야 하나", "qtype": "바꿔 말하기", "keywords": ["5만"],
     "golds": [[("ethics", "5만 원을 넘기면")]]},
    {"id": "Q23", "question": "손님과 나눈 대화 기록은 얼마 동안 가지고 있나", "qtype": "바꿔 말하기", "keywords": ["3년"],
     "golds": [[("privacy", "고객 상담 기록은 3년 보관"), ("privacy", "고객 상담 기록 | 3년")]]},
    {"id": "Q24", "question": "작은 금액의 물건을 살 때 가격 비교 서류가 필요한가", "qtype": "바꿔 말하기", "keywords": ["팀장"],
     "golds": [[("procurement", "팀장 승인만으로 진행한다"), ("procurement", "50만 원 이하 | 팀장 승인")]]},
    {"id": "Q25", "question": "직원이 혼인할 때 회사에서 주는 돈은 얼마인가", "qtype": "바꿔 말하기", "keywords": ["50만"],
     "golds": [[("welfare", "본인 결혼 지원금은 50만 원"), ("welfare", "본인 결혼 지원금 | 50만 원")]]},
    {"id": "Q26", "question": "어린 자녀를 돌보느라 일을 쉬는 기간의 상한은 얼마인가", "qtype": "바꿔 말하기", "keywords": ["1년"],
     "golds": [[("hr_leave", "최대 1년의 육아휴직")]]},
    {"id": "Q27", "question": "국내에서 하룻밤 묵는 일로 나가면 신청 기한과 잠자리 비용 한도는 얼마인가", "qtype": "두 문서가 필요한 질문", "keywords": ["2일", "12만"],
     "golds": [
         [("hr_travel", "국내출장은 출발 2일 전까지"), ("hr_travel", "국내 당일 | 출발 2일 전"), ("hr_travel", "국내 숙박 | 출발 2일 전")],
         [("fin_expense", "국내 출장 숙박비 한도는 1박 12만 원이다"), ("fin_expense", "국내 숙박 | 12만 원")],
     ]},
    {"id": "Q28", "question": "본인이 결혼할 때 쉬는 날 수와 회사에서 주는 돈은 얼마인가", "qtype": "두 문서가 필요한 질문", "keywords": ["5일", "50만"],
     "golds": [
         [("hr_leave", "본인 결혼 | 5일")],
         [("welfare", "본인 결혼 지원금은 50만 원"), ("welfare", "본인 결혼 지원금 | 50만 원")],
     ]},
    {"id": "Q29", "question": "집에서 일할 수 있는 횟수와 그때 써야 하는 기기는 무엇인가", "qtype": "두 문서가 필요한 질문", "keywords": ["2회", "노트북"],
     "golds": [
         [("hr_worktime", "재택근무는 주 2회까지")],
         [("hr_worktime", "재택 중 회사 노트북만 업무에 쓴다"), ("sec_device", "회사 노트북을 집으로 가져가려면")],
     ]},
    {"id": "Q30", "question": "해외로 나가기 전 교육과 메일 접속 때 추가 확인 수단은 무엇인가", "qtype": "두 문서가 필요한 질문", "keywords": ["보안 교육", "휴대전화"],
     "golds": [
         [("hr_travel", "출국 전 보안 교육을 이수해야 한다")],
         [("it_account", "메일 로그인 때 휴대전화 인증을 켠다")],
     ]},
    {"id": "Q31", "question": "출장에서 돌아온 뒤 보고서와 비용 서류는 각각 며칠 안에 내나", "qtype": "두 문서가 필요한 질문", "keywords": ["5일"],
     "golds": [
         [("hr_travel", "출장 보고서는 귀환 후 5일 안에 올린다"), ("hr_travel", "국내 당일 | 출발 2일 전 | 귀환 후 5일"), ("hr_travel", "국내 숙박 | 출발 2일 전 | 귀환 후 5일"), ("hr_travel", "해외 | 출발 14일 전 | 귀환 후 5일")],
         [("fin_expense", "귀환 또는 사용일로부터 5일 안에 정산한다"), ("fin_expense", "국내 숙박 | 12만 원 | 5일"), ("fin_expense", "해외 숙박 | 25만 원 | 5일")],
     ]},
    {"id": "Q32", "question": "접속 암호 변경 주기와 기기 반출 가능 기간은 각각 얼마인가", "qtype": "두 문서가 필요한 질문", "keywords": ["90일", "14일"],
     "golds": [
         [("it_account", "비밀번호는 90일마다 바꾼다"), ("it_account", "변경 주기 | 90일")],
         [("sec_device", "반출 기간은 최대 14일")],
     ]},
    {"id": "Q33", "question": "상담 기록 보관 기간과 이동식 저장장치 사용 금지는 어떻게 되어 있나", "qtype": "두 문서가 필요한 질문", "keywords": ["3년", "USB"],
     "golds": [
         [("privacy", "고객 상담 기록은 3년 보관"), ("privacy", "고객 상담 기록 | 3년")],
         [("sec_device", "USB와 외장 디스크로 업무 파일을 복사하지 않는다")],
     ]},
    {"id": "Q34", "question": "큰 금액 구매의 심의 절차와 거래처 선물 신고 기준은 무엇인가", "qtype": "두 문서가 필요한 질문", "keywords": ["구매위원회", "5만"],
     "golds": [
         [("procurement", "견적 3곳과 구매위원회 심의를 받는다"), ("procurement", "500만 원 초과 | 견적 3곳과 구매위원회")],
         [("ethics", "5만 원을 넘기면")],
     ]},
    {"id": "Q35", "question": "주차 지원금은 한 달에 얼마인가", "qtype": "문서에 답이 없는 질문", "keywords": [], "golds": []},
    {"id": "Q36", "question": "해외 이주 수당 지급 기준은 무엇인가", "qtype": "문서에 답이 없는 질문", "keywords": [], "golds": []},
    {"id": "Q37", "question": "반려동물 간호 휴가는 며칠인가", "qtype": "문서에 답이 없는 질문", "keywords": [], "golds": []},
    {"id": "Q38", "question": "사내 카페 운영 시간은 언제인가", "qtype": "문서에 답이 없는 질문", "keywords": [], "golds": []},
    {"id": "Q39", "question": "스톡옵션은 몇 주를 주나", "qtype": "문서에 답이 없는 질문", "keywords": [], "golds": []},
    {"id": "Q40", "question": "통근버스는 어느 노선으로 다니나", "qtype": "문서에 답이 없는 질문", "keywords": [], "golds": []},
    {"id": "Q41", "question": "야간 근로 수당 배율은 얼마인가", "qtype": "문서에 답이 없는 질문", "keywords": [], "golds": []},
    {"id": "Q42", "question": "자녀 학자금 지원 한도는 얼마인가", "qtype": "문서에 답이 없는 질문", "keywords": [], "golds": []},
]


def main():
    cleaned = load_cleaned()
    print("문서", sorted(cleaned))
    rows = []
    for item in QUESTIONS:
        groups = []
        flat = []
        for group in item["golds"]:
            spans = [find_span(cleaned, doc_id, phrase) for doc_id, phrase in group]
            groups.append(spans)
            flat.extend(spans)
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "qtype": item["qtype"],
                "keywords": item["keywords"],
                "gold_groups": groups,
                "gold_spans": flat,
            }
        )
    with OUT.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("질문", len(rows))
    types = {}
    for row in rows:
        types[row["qtype"]] = types.get(row["qtype"], 0) + 1
    print("유형", types)


if __name__ == "__main__":
    main()
