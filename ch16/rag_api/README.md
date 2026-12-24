# rag_api

다온테크 규정 문서를 적재하고 검색·답변을 돌려주는 FastAPI 서비스임. 생성과 임베딩은 설정의 `BASE_URL`로 OpenAI 호환 `/v1`을 부름. 재순위화는 서비스 안에서 돌리고 끌 수 있음.

## 실행

```text
cd ch16/rag_api
uv sync
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- `uv run uvicorn app.main:app`은 기본으로 `127.0.0.1`에만 열림
- 설정은 환경 변수 또는 `.env`로 바꿈. 예시는 `.env.example`에 있음
- 비밀값은 코드에 넣지 않음
- 재순위화를 켜려면 `HF_HUB_CACHE`에 허브 캐시 경로를 넣고 `RERANK_ENABLED=true`로 둠
- 재순위화 기본 장치는 CPU임. GPU는 `RERANK_DEVICE=cuda`

서버를 끄려면 실행한 터미널에서 Ctrl+C를 누름.

## 환경 변수

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI 호환 업스트림 주소 |
| `CHAT_MODEL` | `gemma4:e4b-it-qat` | 생성 모델 |
| `EMBED_MODEL` | `embeddinggemma-2:270m` | 임베딩 모델 |
| `TIMEOUT_S` | `60` | 업스트림 제한 시간(초) |
| `RETRY_COUNT` | `1` | 시간 초과·연결 실패 때 다시 시도하는 횟수 |
| `MAX_CONCURRENCY` | `2` | `/ask`, `/search` 각각의 동시 요청 수. 적재와 삭제는 한 번에 하나만 함 |
| `MAX_UPLOAD_BYTES` | `2000000` | 파일 하나 최대 크기 |
| `MAX_FILES` | `20` | 한 요청의 파일 개수 상한 |
| `MAX_TOTAL_UPLOAD_BYTES` | `8000000` | 한 요청의 파일 합계 크기 상한 |
| `MAX_PDF_PAGES` | `50` | PDF 쪽수 상한 |
| `MAX_CHUNK_CHARS` | `800` | 조각 최대 글자 수 |
| `EMBED_BATCH_SIZE` | `16` | 임베딩을 나눠 요청하는 크기 |
| `CACHE_THRESHOLD` | `0.92` | 시맨틱 캐시 유사도 임계값 |
| `CACHE_MAX_ITEMS` | `32` | 시맨틱 캐시 개수 상한 |
| `MAX_TOKENS` | `512` | 생성 최대 토큰 수 |
| `RERANK_ENABLED` | `false` | 재순위화 기본값 |
| `RERANK_DEVICE` | `cpu` | `cpu` 또는 `cuda` |
| `HF_HUB_CACHE` | 없음 | 재순위화 모델 캐시 경로 |

Ollama가 이미 켜져 있어야 함. 모델은 미리 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
ollama pull embeddinggemma-2:270m
```

## 예시 요청

상태 확인:

```text
curl http://127.0.0.1:8000/health
```

문서 적재:

```text
curl -F "files=@../data/policy_docs/hr_leave.md" -F "files=@../data/policy_docs/hr_worktime.txt" http://127.0.0.1:8000/documents
```

문서 목록과 삭제:

```text
curl http://127.0.0.1:8000/documents
curl -X DELETE http://127.0.0.1:8000/documents/hr_worktime.txt
```

검색·답변 JSON은 Python으로 보냄. Windows 셸에서 curl의 따옴표가 깨지기 쉬움.

```python
import httpx

base = "http://127.0.0.1:8000"
print(httpx.post(f"{base}/search", json={"query": "연차휴가는 며칠 전에 신청하나", "top_k": 5}, timeout=60.0).json())
r = httpx.post(f"{base}/ask", json={"question": "연차휴가는 며칠 전에 신청하나"}, timeout=60.0)
print(r.status_code)
print(r.json()["answer"])
print(r.json()["citations"])
with httpx.stream("POST", f"{base}/ask", json={"question": "연차휴가는 며칠 전에 신청하나", "stream": True, "use_cache": False}, timeout=60.0) as response:
    for line in response.iter_lines():
        print(line)
```

## 동작

- `POST /documents`: `.md`, `.txt`, `.pdf`만 받음. 파일 이름에 경로가 있으면 거절함. 올린 파일만 바꾸고 나머지 문서는 둠. `a.md`와 `a.txt`는 다른 문서로 봄. 바뀐 문서만 임베딩함
- `GET /documents`: 저장된 파일 이름과 조각 수를 돌려줌
- `DELETE /documents/{이름}`: 그 파일만 지움. 남은 조각의 벡터를 그대로 써서 색인을 다시 만듦. 임베딩 서버가 꺼져 있어도 지울 수 있음
- 적재와 삭제는 한 번에 하나만 함. 대기 시간이 넘으면 429. 새 색인이 다 만들어진 뒤에만 문서 목록과 색인을 함께 바꿈
- 파일 크기는 다 읽기 전에 확인함. 빈 글, 글자 없는 PDF, 한도를 넘긴 파일·쪽수는 400
- 조항이 길면 `MAX_CHUNK_CHARS`로 나눔. 줄 처음의 `제N조`만 조항 경계로 봄
- 텍스트는 `utf-8-sig`로 읽어 BOM이 있어도 머리말을 지움
- `POST /search`: 하이브리드 검색. `use_rerank`로 재순위화를 켜고 끔. 재순위화가 꺼져 있는데 `use_rerank=true`이면 400
- `POST /ask`: 일반 응답과 SSE 스트리밍. 인용을 붙임. `/v1/chat/completions`에는 `reasoning_effort`를 `none`으로 넣고 `max_tokens`를 넣음
- 같은 질문을 `/v1/chat/completions`에 보낸 값: 값 없음은 출력 토큰 128, 생각 글 496자, 답 0자. `think: false`도 출력 토큰 128, 생각 글 496자, 답 0자. `reasoning_effort: "none"`은 출력 토큰 12, 생각 글 0자, 답 22자
- 모델이 `[1, 2]`나 `[1,2]`처럼 번호를 묶어 써도 `[1][2]`로 읽음
- 검색과 답변은 요청을 시작할 때 잡은 색인을 끝까지 씀
- 시맨틱 캐시는 기본으로 꺼져 있음. 쓰려면 요청에 `"use_cache": true`를 넣음
- 캐시를 켜도 유사도만으로 돌려주지 않음. 질문의 단어와 숫자가 같고, `top_k`와 `use_rerank`가 같을 때만 씀
- 이 장의 임베딩에서 `"국내 출장 숙박비 한도는"`와 `"해외 출장 숙박비 한도는"`의 유사도는 0.943, `"본인 결혼 휴가"`와 `"자녀 결혼 휴가"`는 0.928이었음. 답은 각각 12만 원/25만 원, 5일/1일임. 기본 임계값 0.92보다 높음. 16.4 표에서 임계값 0.92의 맞은 적중은 0건, 틀린 적중은 3건임. 추가 확인을 넣으면 맞은 적중과 틀린 적중이 모두 0이라 사실상 같은 질문만 다시 쓰는 캐시임
- 답을 만드는 동안 문서가 바뀌면 색인 판 번호가 달라져 그 답을 캐시에 넣지 않음. 문서가 바뀌면 캐시를 비움
- 모델이 없는 근거 번호를 쓰면 응답에서 걸러 냄
- 거절은 답 전체가 `문서에서 답을 찾지 못함`일 때만으로 봄. 일부만 거절 문구가 있으면 맞은 부분을 남김
- `finish_reason`이 `length`이면 답이 잘렸다고 알림
- 스트리밍은 걸러지기 전의 번호가 먼저 나감. 마지막 묶음이 확정본이고 화면은 그것으로 바꿔야 함
- 업스트림 스트림이 `[DONE]` 없이 끝나면 502로 알림
- `GET /health`: 업스트림 `/models`를 확인함. 꺼져 있으면 503. 재순위화를 켰는데 모델이 없으면 503
- 업스트림이 꺼져 있으면 503, 시간 초과면 504, 잘못된 입력이면 400, 동시 요청이 가득 차면 429
- 오류 응답에 내부 경로나 스택을 넣지 않음
- 임베딩 개수, 순서, 차원이 조각과 다르면 502

16.2는 공개 데이터 AutoRAGRetrieval로 검색을 비교함. 서비스 기본 경로에는 넣지 않음. allganize 평가셋은 쓰지 않음.

## 시험

모델 없이 가짜 업스트림으로 실행함.

```text
cd ch16/rag_api
uv sync
uv run pytest -q
```
