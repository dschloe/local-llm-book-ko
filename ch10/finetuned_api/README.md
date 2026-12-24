# finetuned_api

transformers와 PEFT로 다온테크 분류 어댑터를 직접 서빙하는 FastAPI 서비스임.

## 실행

```text
cd ch10/finetuned_api
uv sync
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- `uv run uvicorn app.main:app`은 기본으로 `127.0.0.1`에만 열림
- 설정은 환경 변수 또는 `.env`로 바꿈. 예시는 `.env.example`에 있음
- 허브 캐시가 기본 위치가 아니면 `HF_HUB_CACHE`를 정함
- 어댑터는 `ch10_03` 실행 뒤 `ADAPTER_DIR`에 있어야 함. 없거나 폴더가 아니면 기동을 멈춤
- GPU가 있으면 4bit가 기본이고, GPU가 없으면 CPU bf16으로 올림
- 모델 없이 시험할 때는 `FAKE_GENERATOR=1`을 씀

서버를 끄려면 실행한 터미널에서 Ctrl+C를 누름.

## 환경 변수

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `MODEL_ID` | `kakaocorp/kanana-1.5-2.1b-instruct-2505` | 베이스 모델 |
| `ADAPTER_DIR` | `../output/qlora_adapter` | LoRA 어댑터 폴더 |
| `DEVICE` | `auto` | `auto`, `cuda`, `cpu` |
| `LOAD_IN_4BIT` | `1` | GPU일 때 4bit 로드 |
| `MAX_NEW_TOKENS` | `80` | 요청에 max_tokens가 없을 때 씀 |
| `TIMEOUT_S` | `60` | 생성 제한 시간. 넘으면 504 또는 스트림 오류 |
| `WAIT_S` | `5` | 생성 자리를 기다리는 시간. 넘으면 429 |
| `FAKE_GENERATOR` | `0` | 1이면 모델 없이 가짜 생성기를 씀 |
| `DEFAULT_TEMPERATURE` | `0` | 요청에 temperature가 없을 때 씀 |
| `MAX_PROMPT_CHARS` | `4096` | 대화 전체 글자 수 상한. 넘으면 400 |
| `HF_HUB_CACHE` | 없음 | 허브 캐시 루트. 코드에 경로를 적지 않음 |

실행 시점에는 인터넷에 접속하지 않음. 모델은 미리 받아 둠.

## 예시 요청

상태 확인:

```text
curl http://127.0.0.1:8000/health
```

일반 채팅:

```text
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"system\",\"content\":\"다온테크 사내 문의 분류기임. JSON만 답함. 키는 담당부서, 긴급도, 처리기한임.\"},{\"role\":\"user\",\"content\":\"VPN이 아침부터 끊겨 업무가 멈춤\"}],\"temperature\":0,\"max_tokens\":80}"
```

스트리밍:

```text
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"VPN이 안 됨\"}],\"temperature\":0,\"max_tokens\":32,\"stream\":true}"
```

어댑터 끄기:

```text
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"VPN이 안 됨\"}],\"adapter\":false,\"temperature\":0,\"max_tokens\":80}"
```

어댑터 켜고 끄기 비교:

```text
curl http://127.0.0.1:8000/v1/adapter/compare -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"system\",\"content\":\"다온테크 사내 문의 분류기임. JSON만 답함. 키는 담당부서, 긴급도, 처리기한임.\"},{\"role\":\"user\",\"content\":\"VPN이 안 됨\"}]}"
```

Python 예시:

```python
import httpx

r = httpx.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "messages": [{"role": "user", "content": "VPN이 안 됨"}],
        "temperature": 0,
        "max_tokens": 80,
        "adapter": True,
    },
    timeout=60.0,
)
print(r.status_code)
print(r.json()["choices"][0]["message"]["content"])
```

## 파일

- `app/main.py`: 요청 처리와 자리 관리
- `app/streaming.py`: 스트림이 끝나거나 끊길 때 생성기와 자리를 함께 정리함
- `app/generate.py`: 생성 스레드, 제한 시간, 가짜 생성기
- `app/adapter.py`, `app/loader.py`: 어댑터 켜고 끄기, 모델 적재
- `app/schemas.py`, `app/settings.py`, `app/errors.py`: 입력 검사, 설정, 오류 본문

## 동작

- `POST /v1/chat/completions`: 일반 응답과 SSE 스트리밍
- `POST /v1/adapter/compare`: 같은 질문에 어댑터 켠 답과 끈 답을 돌려줌
- `GET /health`: 모델 또는 가짜 생성기가 준비되면 200. `adapter`에 어댑터 적재 여부를 넣음
- GPU 생성은 한 번에 하나만 돌고, 기다리다 `WAIT_S`를 넘기면 429
- 앞 생성이 끝난 뒤에만 다음 요청이 어댑터를 바꿈
- 클라이언트가 끊으면 생성을 멈춤. 비교 요청도 같음
- 응답이 시작되기 전이나 스트림 중간에 끊겨도 생성이 끝나면 자리를 돌려줌
- 잘못된 입력은 400, 생성 시간 초과는 504
- 최대 길이에 걸리면 `finish_reason`은 `length`임
- 어댑터가 없으면 `/v1/adapter/compare`는 400
- 오류 본문에 내부 경로와 스택을 넣지 않음

## 시험

모델 없이 가짜 생성기로 실행함.

```text
cd ch10/finetuned_api
uv sync
uv run pytest -q
```
