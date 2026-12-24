"""다온테크 규정 PDF를 만듦. 글자가 추출되게 글꼴을 넣음."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "policy_docs"


def find_font():
    # 시스템 한글 글꼴을 찾음
    for name in ["Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
        found = font_manager.findfont(name, fallback_to_default=False)
        if found and Path(found).is_file() and "DejaVu" not in found:
            return font_manager.FontProperties(fname=found)
    raise FileNotFoundError("한글 글꼴을 찾지 못함")


def wrap_line(text, width=42):
    # 한 줄이 길면 자름
    if len(text) <= width:
        return [text]
    lines = []
    buf = text
    while len(buf) > width:
        lines.append(buf[:width])
        buf = buf[width:]
    if buf:
        lines.append(buf)
    return lines


def draw_page(pdf, font, header, footer, lines):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    y = 0.95
    fig.text(0.08, y, header, fontproperties=font, fontsize=9)
    y -= 0.04
    for raw in lines:
        for line in wrap_line(raw):
            fig.text(0.08, y, line, fontproperties=font, fontsize=10)
            y -= 0.028
            if y < 0.08:
                break
    fig.text(0.08, 0.04, footer, fontproperties=font, fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def write_pdf(path, font, header, footer, pages):
    with PdfPages(path) as pdf:
        for lines in pages:
            draw_page(pdf, font, header, footer, lines)


def main():
    font = find_font()
    OUT.mkdir(parents=True, exist_ok=True)

    travel_pages = [
        [
            "다온테크 출장규정",
            "문서번호 DT-HR-008",
            "시행일 2026-01-01",
            "담당 인사팀",
            "",
            "제1조 목적",
            "이 규정은 국내외 출장 신청과 보고 절차를 정한다.",
            "",
            "제2조 국내출장",
            "국내출장은 출발 2일 전까지 다온ERP에서 출장 신청을 한다.",
            "당일 귀환이면 교통편만 적고, 숙박이면 숙소 지역을 적는다.",
            "출장 보고서는 귀환 후 5일 안에 올린다.",
            "",
            "제3조 해외출장",
            "해외출장은 출발 14일 전까지 신청한다.",
            "출국 전 보안 교육을 이수해야 한다.",
            "여권 사본과 항공 일정을 인사팀에 제출한다.",
        ],
        [
            "제4조 출장 구분",
            "출장 종류와 신청 기한은 아래 표와 같다.",
            "",
            "구분 | 신청 기한 | 보고 기한",
            "국내 당일 | 출발 2일 전 | 귀환 후 5일",
            "국내 숙박 | 출발 2일 전 | 귀환 후 5일",
            "해외 | 출발 14일 전 | 귀환 후 5일",
            "",
            "제5조 동행",
            "같은 부서 2인 이상이 같은 출장을 가면 대표 1인이 신청한다.",
            "외부 인원이 동행하면 정보보안팀 확인을 받는다.",
        ],
    ]
    write_pdf(
        OUT / "hr_travel.pdf",
        font,
        "다온테크 내부문서 | 출장규정 | 대외비",
        "다온테크 인사팀 | 출장규정 | 대외비",
        travel_pages,
    )

    account_pages = [
        [
            "다온테크 계정규정",
            "문서번호 DT-SEC-026",
            "시행일 2026-01-15",
            "담당 정보보안팀",
            "",
            "제1조 목적",
            "이 규정은 회사 계정과 인증 수단의 관리 기준을 정한다.",
            "",
            "제2조 비밀번호",
            "비밀번호는 12글자 이상이어야 한다.",
            "비밀번호는 90일마다 바꾼다.",
            "이전에 쓴 비밀번호 5개는 다시 쓰지 않는다.",
            "",
            "제3조 다중 인증",
            "메일 로그인 때 휴대전화 인증을 켠다.",
            "게이트키퍼 앱으로 일회용 번호를 받는다.",
        ],
        [
            "제4조 계정 잠금",
            "비밀번호를 5회 틀리면 계정이 30분 잠긴다.",
            "잠금이 반복되면 정보보안팀에 본인 확인을 요청한다.",
            "",
            "제5조 권한",
            "퇴사와 부서 이동 때 권한을 당일 회수한다.",
            "공유 계정은 만들지 않는다.",
            "",
            "구분 | 기준",
            "비밀번호 길이 | 12글자 이상",
            "변경 주기 | 90일",
            "잠금 | 5회 실패 시 30분",
        ],
    ]
    write_pdf(
        OUT / "it_account.pdf",
        font,
        "다온테크 내부문서 | 계정규정 | 대외비",
        "다온테크 정보보안팀 | 계정규정 | 대외비",
        account_pages,
    )

    buy_pages = [
        [
            "다온테크 구매규정",
            "문서번호 DT-FN-070",
            "시행일 2026-03-01",
            "담당 재무팀",
            "",
            "제1조 목적",
            "이 규정은 물품과 용역 구매 절차를 정한다.",
            "",
            "제2조 소액 구매",
            "50만 원 이하 구매는 팀장 승인만으로 진행한다.",
            "법인카드로 결제하고 영수증을 5일 안에 올린다.",
            "",
            "제3조 일반 구매",
            "50만 원을 넘고 500만 원 이하이면 견적 2곳을 받는다.",
            "재무팀 검토 뒤 발주한다.",
        ],
        [
            "제4조 고액 구매",
            "500만 원을 넘기면 견적 3곳과 구매위원회 심의를 받는다.",
            "계약서는 준법팀 확인을 거친다.",
            "",
            "제5조 검수",
            "납품 뒤 7일 안에 검수한다.",
            "하자가 있으면 대금을 보류한다.",
            "",
            "금액 | 절차",
            "50만 원 이하 | 팀장 승인",
            "50만 원 초과 500만 원 이하 | 견적 2곳",
            "500만 원 초과 | 견적 3곳과 구매위원회",
        ],
    ]
    write_pdf(
        OUT / "procurement.pdf",
        font,
        "다온테크 내부문서 | 구매규정 | 대외비",
        "다온테크 재무팀 | 구매규정 | 대외비",
        buy_pages,
    )
    print("PDF 3개를 만듦")


if __name__ == "__main__":
    main()
