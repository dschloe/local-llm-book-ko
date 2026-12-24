# chat_api

OpenAI 호환 `/v1/chat/completions`를 받아 로컬 업스트림에 넘기는 FastAPI 서비스임. 기본 업스트림은 Ollama임.

## 실행

```text
cd ch14/chat_api
uv sync
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- `uv run uvicorn app.main:app`은 기본으로 `127.0.0.1`에만 열림
- 설정은 환경 변수 또는 `.env`로 바꿈. 예시는 `.env.example`에 있음
- 비밀값은 코드에 넣지 않음

서버를 끄려면 실행한 터미널에서 Ctrl+C를 누름.

## 환경 변수

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI 호환 업스트림 주소 |
| `MODEL` | `gemma4:e4b-it-qat` | 요청에 model이 없을 때 씀 |
| `TIMEOUT_S` | `60` | 업스트림 제한 시간(초) |
| `RETRY_COUNT` | `1` | 시간 초과·연결 실패 때 다시 시도하는 횟수 |
| `MAX_CONCURRENCY` | `4` | 동시에 업스트림으로 보내는 요청 수 |
| `CACHE_MAX_SIZE` | `128` | 응답 캐시 최대 개수 |
| `CACHE_TTL_S` | `300` | 캐시 만료 시간(초) |
| `KEEP_ALIVE` | `5m` | 모델 유지 시간 |
| `DEFAULT_TEMPERATURE` | `0` | 요청에 temperature가 없을 때 씀 |
| `DEFAULT_SEED` | `42` | 요청에 seed가 없을 때 씀 |

Ollama가 이미 켜져 있어야 함. 모델은 미리 받아 둠.

문맥 창 크기는 이 서비스가 정하지 않음. Ollama 서버의 `OLLAMA_CONTEXT_LENGTH`나 모델의 Modelfile `PARAMETER num_ctx`로 정함. OpenAI 호환 `/v1`은 `options.num_ctx`를 받지 않음.

```text
ollama pull gemma4:e4b-it-qat
```

모델을 내리려면 다음을 실행함. 다른 실습과 GPU를 같이 쓰면 내리지 않아도 됨.

```text
ollama stop gemma4:e4b-it-qat
```

## 예시 요청

상태 확인:

```text
curl http://127.0.0.1:8000/health
```

일반 채팅:

```text
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"한 단어로만 답함: 한국의 수도\"}],\"temperature\":0,\"max_tokens\":16}"
```

스트리밍:

```text
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"한 문장으로 답함: 물은 왜 필요한가\"}],\"temperature\":0,\"max_tokens\":32,\"stream\":true}"
```

구조화 출력:

```text
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"한국의 수도를 JSON으로만 답함\"}],\"temperature\":0,\"max_tokens\":64,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"capital\",\"schema\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"country\":{\"type\":\"string\"}},\"required\":[\"city\",\"country\"],\"additionalProperties\":false}}}}"
```

Python 예시:

```python
import httpx

r = httpx.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "messages": [{"role": "user", "content": "한 단어로만 답함: 한국의 수도"}],
        "temperature": 0,
        "max_tokens": 16,
    },
    timeout=60.0,
)
print(r.status_code)
print(r.json()["choices"][0]["message"]["content"])
```

## 동작

- `POST /v1/chat/completions`: 일반 응답과 SSE 스트리밍
- `GET /health`: 업스트림 `/models`를 확인함. 꺼져 있으면 503
- `temperature`가 0일 때만 응답을 캐시함. 크기와 만료 시간이 있음
- `response_format`의 JSON 스키마를 검사하고, 실패하면 틀린 답과 짧은 오류 설명을 붙여 한 번 다시 요청함
- 업스트림이 꺼져 있으면 503, 시간 초과면 504, 잘못된 입력이면 400, 동시 요청이 가득 차면 429
- 업스트림이 200이어도 JSON이 아니면 502
- 스트리밍은 첫 조각을 받은 뒤에 HTTP 응답을 시작함. 그 전에 실패하면 502, 503, 504를 돌려줌
- 스트리밍 조각을 보낸 뒤에는 같은 요청을 다시 보내지 않음
- 응답과 로그에 내부 오류 내용과 프롬프트 전문을 남기지 않음
- 클라이언트가 끊으면 업스트림 요청도 끊음

## 시험

모델 없이 가짜 업스트림으로 실행함.

```text
cd ch14/chat_api
uv sync
uv run pytest -q
```
