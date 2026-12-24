# 12장 노트북이 함께 쓰는 함수
# 채점 규칙과 모델 부르는 방법이 노트북마다 달라지지 않게 한곳에 둠
from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

CH = Path(__file__).resolve().parent
DATA = CH / "data"
OUT = CH / "output"
MODEL_ID = "kakaocorp/kanana-1.5-2.1b-instruct-2505"
SYSTEM = (
    "다온테크 사내 규정 문단만 근거로 답함. "
    "근거 문단의 규정 번호를 대괄호로 붙임. "
    "문단에 답이 없으면 없다고 말함. "
    "두 문장 이내로 답함."
)


def load_jsonl(path):
    # jsonl을 리스트로 읽음
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def save_jsonl(path, rows):
    # 리스트를 jsonl로 저장함
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    Path(path).write_text(text, encoding="utf-8")


# ----- 채점 -----
ABSENT_PATTERNS = [
    r"^\s*없(음|다|습니다)",
    r"(내용|정보|규정|언급|근거|문단|답|사항|기준|설명)[^.\n]{0,12}없(음|다|습니다|으|어)",
    r"(나와|명시|규정|언급|기재|적혀|안내|존재)[가-힣 ]{0,6}지 않",
    r"포함되어 있지 않",
    r"(답할|확인할|알) 수 없",
]


def sentence_count(text):
    # 문장 수를 셈. 규정 번호 표기와 소수점은 문장으로 세지 않음
    body = re.sub(r"\[[^\]]*\]", "", text)
    body = re.sub(r"(?<=\d)\.(?=\d)", "", body)
    return len([p for p in re.split(r"[.!?。]+", body) if p.strip()])


def says_absent(text):
    # 문단에 답이 없다고 말했는지 봄
    return any(re.search(p, text) for p in ABSENT_PATTERNS)


def phrase_in(answer, phrase):
    # 띄어쓰기를 빼고 핵심 표현을 찾음
    # 15일에서 5일을 찾거나, 바로 뒤에서 부정한 표현은 받지 않음
    text = re.sub(r"\s+", "", answer)
    key = re.sub(r"\s+", "", phrase)
    start = 0
    while key:
        idx = text.find(key, start)
        if idx < 0:
            return False
        before = text[idx - 1] if idx > 0 else ""
        tail = text[idx + len(key): idx + len(key) + 4]
        other_number = key[0].isdigit() and (before.isdigit() or before in {".", ","})
        negated = before == "불" or re.match(r"(하|되)?지않", tail)
        if not other_number and not negated:
            return True
        start = idx + 1
    return False


def score_answer(row, answer):
    # 미리 정한 기준으로 한 답을 채점함
    cite_ok = row["article_id"] in answer
    length_ok = 1 <= sentence_count(answer) <= 2
    refused = says_absent(answer)
    if row["has_answer"]:
        content_ok = any(phrase_in(answer, a) for a in row["accept"]) and not refused
    else:
        content_ok = refused
    return {
        "cite_ok": cite_ok,
        "length_ok": length_ok,
        "content_ok": content_ok,
        "refused": refused,
        "primary": cite_ok and length_ok and content_ok,
    }


def error_kind(row, answer):
    # 틀린 답이 어떤 실수인지 하나로 나눔
    s = score_answer(row, answer)
    if s["primary"]:
        return "ok"
    if row["has_answer"] and s["refused"]:
        return "refuse_when_present"
    if not row["has_answer"] and not s["refused"]:
        return "invent_when_absent"
    if not s["content_ok"]:
        return "wrong_content"
    if not s["cite_ok"]:
        return "wrong_id" if re.search(r"DAON-[A-Z]+-\d+", answer) else "no_cite"
    return "too_long"


def summarize(rows, answers):
    # 문항별 점수를 모아 비율을 냄
    scored = [score_answer(r, a) for r, a in zip(rows, answers)]
    n = len(rows)
    present = [s for s, r in zip(scored, rows) if r["has_answer"]]
    absent = [s for s, r in zip(scored, rows) if not r["has_answer"]]
    tp = sum(s["refused"] for s in absent)
    fp = sum(s["refused"] for s in present)
    out = {k: sum(s[k + "_ok"] for s in scored) / n for k in ("cite", "length", "content")}
    out["primary"] = sum(s["primary"] for s in scored) / n
    out["refuse_precision"] = tp / (tp + fp) if tp + fp else 0.0
    out["refuse_recall"] = tp / len(absent) if absent else 0.0
    out["false_refuse"] = fp / len(present) if present else 0.0
    out["n"] = n
    return out


# ----- 모델 -----
def _allow_head_dim(config):
    # head_dim을 따로 적은 설정은 나눗셈 검사를 건너뜀
    if getattr(config, "head_dim", None) is None:
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("hidden_size가 헤드 수로 나누어지지 않음")


def load_config(model_id=MODEL_ID):
    # 먼저 그대로 읽고, 헤드 수 검사 오류일 때만 우회함
    from transformers import AutoConfig
    from transformers.models.llama.configuration_llama import LlamaConfig

    try:
        return AutoConfig.from_pretrained(model_id, local_files_only=True), False
    except Exception as exc:
        text = str(exc)
        if "validate_architecture" not in text and "number of attention heads" not in text:
            raise
    LlamaConfig.__class_validators__ = [
        _allow_head_dim if getattr(fn, "__name__", "") == "validate_architecture" else fn
        for fn in LlamaConfig.__class_validators__
    ]
    LlamaConfig.validate_architecture = _allow_head_dim
    return AutoConfig.from_pretrained(model_id, local_files_only=True), True


def load_tokenizer(model_id=MODEL_ID):
    # 로컬 캐시에서 토크나이저를 읽음
    from transformers import AutoTokenizer

    load_config(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base(model_id=MODEL_ID):
    # GPU가 있으면 4bit, 없으면 CPU bf16으로 올림
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    load_config(model_id)
    if not torch.cuda.is_available():
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)
    qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    return AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=qconf, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )


def chat_text(tokenizer, prompt, system=SYSTEM):
    # 학습과 평가가 함께 쓰는 채팅 서식을 만듦
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_batch(model, tokenizer, prompts, system=SYSTEM, max_new_tokens=80,
                   batch_size=32, temperature=0.0, n=1, seed=42):
    # 여러 질문을 묶어 한꺼번에 생성함. 질문마다 답 n개를 리스트로 돌려줌
    import torch

    device = next(model.parameters()).device
    # 길이가 비슷한 질문끼리 묶어 빈칸을 줄임
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    result = [None] * len(prompts)
    torch.manual_seed(seed)
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    was_training, use_cache = model.training, model.config.use_cache
    model.eval()
    model.config.use_cache = True
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
    try:
        for s in range(0, len(order), batch_size):
            idx = order[s: s + batch_size]
            texts = [chat_text(tokenizer, prompts[i], system) for i in idx]
            # 서식에 시작 토큰이 이미 있어 다시 붙이지 않음
            enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.inference_mode():
                out = model.generate(
                    **enc, max_new_tokens=max_new_tokens, num_return_sequences=n,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, **sampling
                )
            texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, i in enumerate(idx):
                result[i] = [t.strip() for t in texts[j * n: (j + 1) * n]]
    finally:
        tokenizer.padding_side = side
        model.config.use_cache = use_cache
        model.train(was_training)
    return result


# ----- 평가 고정 -----
def freeze_hashes():
    # 채점 함수와 검증·평가 문항의 지문을 냄. 줄바꿈 방식은 무시함
    import hashlib
    import inspect

    def digest(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    source = "".join(inspect.getsource(f) for f in (sentence_count, says_absent, phrase_in, score_answer))
    out = {"scoring": digest(source + repr(ABSENT_PATTERNS))}
    for name in ("val", "val_hard", "eval_holdout", "eval_hard"):
        out[name] = digest((DATA / f"{name}.jsonl").read_text(encoding="utf-8"))
    return out


def check_freeze():
    # DPO를 돌리기 전에 고정한 문항과 채점이 그대로인지 봄
    saved = json.loads((DATA / "eval_freeze.json").read_text(encoding="utf-8"))
    changed = [k for k, v in freeze_hashes().items() if saved.get(k) != v]
    if changed:
        raise RuntimeError(f"고정한 뒤 바뀐 것이 있음: {changed}")
    return saved["frozen_at"]
