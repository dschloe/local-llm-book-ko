# 문맥 길이를 넘기지 않게 봄
# 글자 수는 빠른 1차 검사일 뿐임. 드문 한글이나 그림 문자는 글자보다 토큰이 많을 수 있음
# 실제 초과는 모델 호출의 truncate false와 400 응답으로 막음
TEMPLATE_OVERHEAD = 256


def estimate_tokens(text: str) -> int:
    # 글자 수를 빠른 1차 값으로만 씀
    return len(str(text))


def fits_context(parts: list[str], num_ctx: int, reserve: int) -> bool:
    # 글자 수와 서식 여유로 먼저 걸러 냄. 토큰 상한이 아님
    used = TEMPLATE_OVERHEAD + max(0, reserve)
    for part in parts:
        used += estimate_tokens(part)
    return used <= num_ctx
