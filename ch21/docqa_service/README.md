# docqa_service

다온테크 규정 문서를 찾아 답하는 FastAPI 서비스임. 생성과 임베딩은 설정의 `BASE_URL` 아래 `/v1`을 부름.

## 실행

```text
cd ch21/docqa_service
uv sync
copy .env.example .env
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- API 키가 없으면 서비스가 열린 채로 뜨지 않음
- 키는 평문으로 비교하지 않고 해시로 비교함
- 설정은 환경 변수 또는 `.env`로 바꿈
- 비밀값은 코드에 넣지 않음. `.env.example`의 키는 실습용 예시임

서버를 끄려면 실행한 터미널에서 Ctrl+C를 누름.

## 환경 변수

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI 호환 업스트림 |
| `MODEL` | `gemma4:e4b-it-qat` | 생성 모델 |
| `EMBED_MODEL` | `embeddinggemma-2:270m` | 임베딩 모델 |
| `GUARD_MODEL` | `llama-guard3:1b` | 입출력 가드 |
| `API_KEYS` | 없음 | `키:역할` 목록. 역할은 employee, hr, finance, security, admin |
| `DATA_DIR` | `data_store` | SQLite와 Qdrant 로컬 저장 위치 |
| `SOURCE_DIR` | `../data` | 처음 기동 때 넣을 문서 폴더 |
| `GUARD_ENABLED` | `1` | 가드 호출 여부 |
| `TOP_K` | `4` | 모델에게 보여 줄 문단 수 |
| `MAX_TOKENS` | `256` | 답 하나의 최대 토큰 수 |
| `KEEP_ALIVE` | `30m` | 쓴 모델을 메모리에 남겨 두는 시간. `0`이면 답마다 내렸다 올려 답이 열 배쯤 느려짐 |
| `WARM_UP` | `1` | 켤 때 답변 모델을 먼저 올릴지 여부 |
| `FEEDBACK_KEEP_DAYS` | `30` | 질문, 답, 피드백 보관 일수 |

Ollama가 이미 켜져 있어야 함. 모델은 미리 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
ollama pull embeddinggemma-2:270m
ollama pull llama-guard3:1b
```

## 예시 요청

상태 확인:

```text
curl http://127.0.0.1:8000/health
```

문서 목록:

```text
curl http://127.0.0.1:8000/documents -H "X-API-Key: demo-employee-key"
```

질의:

```text
curl http://127.0.0.1:8000/ask -H "Content-Type: application/json" -H "X-API-Key: demo-employee-key" -d "{\"question\":\"연차 신청은 며칠 전까지인가\"}"
```

스트리밍:

```text
curl http://127.0.0.1:8000/ask -H "Content-Type: application/json" -H "X-API-Key: demo-employee-key" -d "{\"question\":\"연차 신청은 며칠 전까지인가\",\"stream\":true}"
```

피드백:

```text
curl http://127.0.0.1:8000/feedback -H "Content-Type: application/json" -H "X-API-Key: demo-employee-key" -d "{\"ask_id\":\"여기에_ask_id\",\"vote\":\"up\"}"
```

감사 로그 검증:

```text
curl http://127.0.0.1:8000/audit/verify -H "X-API-Key: demo-admin-key"
```

## 동작

- `GET /health`, `GET/POST /documents`, `DELETE /documents/{doc_id}`, `POST /ask`, `POST /feedback`, `GET /audit/verify`
- `/ask`는 일반 JSON과 SSE를 받음
- 스트리밍은 답을 다 만들어 출력 가드를 마친 뒤 조각으로 나누어 보냄. 출력 검사를 거치지 않은 글을 내보내지 않으려는 것이며, 첫 글자가 빨라지지는 않음
- 분류 모델이 꺼지거나 답이 `safe` 한 줄이 아니면 막음. 분류 모델 장애는 503임
- 검색 단계에서 역할이 볼 수 없는 문서를 뺌
- 모델에게 보여 준 문서는 인용하지 않았어도 모두 권한과 판을 기억함. 답을 내보내기 직전, 캐시에 넣기 직전, 캐시에서 꺼낼 때 다시 보고 하나라도 바뀌었으면 거절 문구로 바꿈. 이때 `status`는 `stale`임
- 근거 번호는 한 질문 안에서 이어서 매기고 이미 보여 준 문단은 같은 번호를 다시 씀. 답에 적힌 번호의 문서만 인용으로 냄
- 보여 준 문서도 도구가 낸 값도 없으면 근거가 없는 답이라 거절함
- `tools`에는 도구 이름, 가린 인자, 검색은 문서 번호, 계산은 값만 냄. 문서 원문은 싣지 않음. 거절하거나 막은 답에는 도구 기록과 인용을 싣지 않음
- 401, 403, 429는 미들웨어 한 곳에서 감사 로그에 남김. `/audit/verify`는 관리자만 보며 끝 해시가 다르면 잘린 로그로 봄
- 질문과 답은 개인정보를 가려 저장하고 `FEEDBACK_KEEP_DAYS`가 지나면 피드백과 함께 지움. 피드백은 그 질문을 한 키만 남길 수 있음
- 생성 요청에 `"truncate": false`를 넣고, `MAX_TOKENS`에 걸려 잘리면 `truncated`를 참으로 냄
- 저장은 SQLite와 Qdrant 로컬 모드임
- 색인에 쓴 임베딩 모델과 청킹 설정이 다르면 다시 넣기를 거절함
- BM25 점수가 0인 문단은 순위에서 뺌

## 시험

모델 없이 가짜 업스트림으로 실행함.

```text
cd ch21/docqa_service
uv sync
uv run pytest -q
```
