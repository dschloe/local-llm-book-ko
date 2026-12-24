# feedback_api

SFT 모델을 4bit로 올려 규정 질문에 답하고, 응답 두 개를 비교해 SQLite에 저장하는 서비스임.

## 실행

```text
cd ch12/feedback_api
uv sync
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- `uv run uvicorn app.main:app`은 기본으로 `127.0.0.1`에만 열림
- 설정은 환경 변수 또는 `.env`로 바꿈. 예시는 `.env.example`에 있음
- 모델 캐시 위치는 `HF_HUB_CACHE`로 정함. 코드에 개인 경로를 넣지 않음
- 어댑터는 `ADAPTER_DIR` 아래 폴더 이름만 씀. 기본 폴더는 `ch12/output`임

서버를 끄려면 실행한 터미널에서 Ctrl+C를 누름.

시험만 할 때는 모델 없이 가짜 엔진을 씀.

```text
cd ch12/feedback_api
uv sync
uv run pytest -q
```

모은 비교를 학습 형식으로 내보내려면 다음을 실행함.

```text
cd ch12/feedback_api
uv run python -m app.export_prefs --db output/feedback.sqlite --out output/collected_preferences.jsonl
```

## 환경 변수

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `MODEL_ID` | `kakaocorp/kanana-1.5-2.1b-instruct-2505` | 로컬 캐시에서 읽을 모델 |
| `LOAD_IN_4BIT` | `1` | 4bit로 올림 |
| `MAX_NEW_TOKENS` | `80` | 생성 길이 |
| `TEMPERATURE_A` | `0.2` | 비교 응답 A의 온도 |
| `TEMPERATURE_B` | `0.8` | 비교 응답 B의 온도 |
| `SEED` | `42` | 생성 시드 |
| `DB_PATH` | `output/feedback.sqlite` | SQLite 파일 |
| `ADAPTER_DIR` | `../output` | 등록 어댑터 폴더 |
| `DEFAULT_ADAPTER` | `sft` | 처음 올릴 어댑터. 없으면 `base` |
| `FAKE_ENGINE` | `0` | 1이면 모델 없이 가짜 응답 |
| `MAX_GENERATE_QUEUE` | `16` | 생성을 기다리는 요청 상한. 넘으면 429 |

## 예시 요청

상태 확인:

```text
curl http://127.0.0.1:8000/health
```

한 응답:

```text
curl http://127.0.0.1:8000/generate -H "Content-Type: application/json" -d "{\"prompt\":\"규정 번호: DAON-HR-01\\n문단: 연차는 15일임.\\n질문: 연차는 며칠인가\",\"adapter\":\"sft\"}"
```

두 응답 비교:

```text
curl http://127.0.0.1:8000/compare -H "Content-Type: application/json" -d "{\"prompt\":\"규정 번호: DAON-HR-01\\n문단: 연차는 15일임.\\n질문: 연차는 며칠인가\",\"adapter\":\"sft\"}"
```

선택 저장:

```text
curl http://127.0.0.1:8000/compare/choice -H "Content-Type: application/json" -d "{\"compare_id\":1,\"picked\":\"left\",\"source\":\"human\"}"
```

비슷함 또는 둘 다 나쁨:

```text
curl http://127.0.0.1:8000/compare/choice -H "Content-Type: application/json" -d "{\"compare_id\":1,\"picked\":\"similar\",\"source\":\"human\"}"
curl http://127.0.0.1:8000/compare/choice -H "Content-Type: application/json" -d "{\"compare_id\":1,\"picked\":\"both_bad\",\"source\":\"human\"}"
```

좋아요:

```text
curl http://127.0.0.1:8000/feedback -H "Content-Type: application/json" -d "{\"response_id\":1,\"vote\":\"like\"}"
```

학습 형식으로 내보내기:

```text
curl http://127.0.0.1:8000/export/preferences
```

어댑터 목록과 교체:

```text
curl http://127.0.0.1:8000/adapters
curl http://127.0.0.1:8000/adapters -H "Content-Type: application/json" -d "{\"name\":\"sft\"}"
```

화면: 브라우저에서 `http://127.0.0.1:8000/` 을 염.

## 동작

- `/generate` 한 응답을 만들고 `response_id`를 줌
- `/compare` 응답 두 개를 만들고 왼쪽·오른쪽을 무작위로 바꿈. 원래 자리(`a`/`b`), 응답 번호, 어댑터·설정을 함께 저장함
- `/compare/choice` 비교 하나에 선택 하나만 둠. 다시 고르면 고친 값으로 바꾸고 고친 횟수(`revisions`)를 셈. `similar`와 `both_bad`도 받음
- `/feedback` 응답 번호만 받아 저장된 글과 어댑터·설정으로 좋아요·싫어요를 남김
- `/export/preferences` 고른 비교를 `prompt`, `chosen`, `rejected`, `source`로 냄. 두 글이 같거나 비슷함·둘 다 나쁨은 뺌
- `/adapters` 등록된 이름만 보여 주고 바꿈. 경로 문자열은 받지 않음
- 어댑터 교체와 생성은 같은 잠금을 써서 섞이지 않음. 교체가 실패하면 이전 이름과 모델로 되돌림
- 생성 대기 요청이 상한을 넘으면 429를 냄
- 화면은 `textContent`로 글을 넣어 HTML을 실행하지 않음
- 오류 본문은 `error.message`와 `error.type`만 줌
