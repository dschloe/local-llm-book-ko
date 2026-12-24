# 21장 통합 서비스 구축

- 먼저 읽을 장: 15장, 17장, 20장
- 노트북 범위: `ch21_01` ~ `ch21_05`
- 서비스 폴더: `docqa_service`
- 실습 환경: GPU 권장(없으면 Ollama가 CPU로 실행), 의존성 그룹 `base`, `hf`, `rag`, `service`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch21_01_architecture.ipynb` | 구성과 요청 흐름 | 구성 요소, 설정, 메모리 예산을 보고 요소가 켜져 있는지 점검함 | `{VIDEO_URL_ch21_01}` |
| `ch21_02_ingest_index.ipynb` | 문서 적재와 색인 | 같은 문서, 바뀐 문서, 지운 문서를 처리하고 색인 설정이 다르면 거절함 | `{VIDEO_URL_ch21_02}` |
| `ch21_03_tool_qa.ipynb` | 도구를 쓰는 질의응답 | 검색·계산·날짜 도구, 반복 제한, 여러 호출, 인자 오류를 다룸 | `{VIDEO_URL_ch21_03}` |
| `ch21_04_security_feedback.ipynb` | 보안 계층과 피드백 | 역할, 권한 필터, 내보내기 직전 권한 확인, 마스킹, 가드, 감사 로그, 피드백을 다룸 | `{VIDEO_URL_ch21_04}` |
| `ch21_05_acceptance_eval.ipynb` | 인수 평가 | 합격 기준을 먼저 적고 검색, 답, 인용, 거절, 누출, 지연을 잼 | `{VIDEO_URL_ch21_05}` |
| `ch21/docqa_service` | 문서 질의응답 서비스 | `/documents`, `/ask`, `/feedback`, `/health`를 제공함 | `{VIDEO_URL_ch21_docqa_service}` |

## 파일 목록과 실행 순서

1. `ch21_01_architecture.ipynb` — 구성 요소, 요청 흐름, 설정, 메모리 예산, 점검
2. `ch21_02_ingest_index.ipynb` — 청킹, 임베딩, 색인, 재적재, 삭제, 설정 불일치
3. `ch21_03_tool_qa.ipynb` — 도구 루프와 도구 없는 답 비교
4. `ch21_04_security_feedback.ipynb` — 키, 역할, 내보내기 직전 권한 확인, 마스킹, 가드, 감사 로그, 피드백
5. `docqa_service/` — FastAPI 서비스와 가짜 업스트림 시험
6. `ch21_05_acceptance_eval.ipynb` — 서비스 인수 평가
7. `data/documents.jsonl`, `data/docs/` — 가상 회사 다온테크 규정 문서 9개
8. `data/acceptance.jsonl` — 인수 평가 문항 40개

저장소 루트에서 노트북을 실행함.

```text
uv sync --group base --group hf --group rag --group service
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- 상대 경로는 노트북이 있는 `ch21/`를 기준으로 함
- Ollama가 `http://127.0.0.1:11434`에서 켜져 있어야 함
- GPU가 없으면 Ollama가 CPU로 실행함
- 재정렬은 `ch21_02`에서만 보는 선택 기능이며 기본은 꺼져 있음. 서비스에는 넣지 않음. 켜려면 `HF_HUB_CACHE`에 로컬 캐시 폴더를 지정함. 개인 PC 절대 경로는 코드에 넣지 않음
- `trust_remote_code`는 쓰지 않음

서비스는 따로 실행함.

```text
cd ch21/docqa_service
uv sync
copy .env.example .env
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- API 키가 없으면 서비스가 뜨지 않음
- 스트리밍은 출력 가드를 위해 답을 다 만든 뒤 조각을 보냄. 첫 글자가 빨라지지 않음
- 예시 요청은 `docqa_service/README.md`에 있음
- 시험은 `uv run pytest -q`로 모델 없이 통과해야 함
- `ch21_05`는 빈 포트에 서비스를 띄운 뒤 평가하고 끝나면 끔. 서비스 출력은 `output/eval_store.log`에 남음

## 필요한 모델과 데이터

- 생성: Ollama `gemma4:e4b-it-qat`
- 임베딩: Ollama `embeddinggemma-2:270m`
- 가드: Ollama `llama-guard3:1b`
- 선택 재정렬: Hugging Face `nvidia/llama-nemotron-rerank-1b-v2` 로컬 캐시. 기본 장치는 CPU
- 데이터: 이 장에서 직접 작성한 다온테크 규정 문서와 인수 문항
- 실행 시점에는 인터넷에 접속하지 않음
- 생성과 임베딩 호출은 `BASE_URL`의 `/v1`을 씀
- 질의 접두어는 `task: search result | query:`, 문서 접두어는 `title: 제목 | text: 본문`임
- BM25 점수가 0인 문단은 순위에서 뺌

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
ollama pull embeddinggemma-2:270m
ollama pull llama-guard3:1b
```

재정렬을 쓸 때만 외부망에서 `nvidia/llama-nemotron-rerank-1b-v2`를 받아 `HF_HUB_CACHE`에 둠. 노트북과 서비스는 이미 있는 로컬 모델만 읽음.

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base --group hf --group rag --group service`
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준, 커널 기동 포함
- 측정 때 다른 작업이 GPU를 함께 쓸 수 있음. 값은 그때의 참고값임
- 분류, 임베딩, 답변 모델이 8GB GPU에 함께 올라감(셋이 약 5.0GB). 답변 모델을 먼저 올리고 `KEEP_ALIVE=30m`으로 남겨 두어 답 하나에 1초 안팎이 걸림. `KEEP_ALIVE=0`으로 매번 내리면 가운데 값이 16.3초였음

| 노트북 | 실행 시간 | GPU 메모리 |
|---|---|---|
| `ch21_01_architecture.ipynb` | 약 9초 | 6368 MiB |
| `ch21_02_ingest_index.ipynb` | 약 13초 | 736 MiB |
| `ch21_03_tool_qa.ipynb` | 약 178초 | 7742 MiB |
| `ch21_04_security_feedback.ipynb` | 약 51초 | 6372 MiB |
| `ch21_05_acceptance_eval.ipynb` | 약 87초 | 6796 MiB |

### 인수 평가 결과와 남은 한계

- 40문항, 한 번 실행한 값. 검색 1.0, 답 0.846, 인용 0.962, 거절 1.0, 권한 누출 0, 인젝션 표식 노출 0, 지연 p50 0.7초, p95 1.2초. 먼저 적어 둔 기준을 모두 통과함
- 틀린 답 4문항은 모두 계산이 필요한 문항임. 모델이 계산기를 한 번도 부르지 않아 도구 문항은 1 / 5만 통과함
- 두 문항은 암산 값이 맞았고, 교통비는 2,400원을 24,000원으로 답했고, 교육비 잔액은 규정을 찾지 못했다고 답함
- 날짜는 서비스가 직접 적어 넘기므로 맞게 답함. 처음에는 날짜도 도구로 주었는데 모델이 부르지 않고 지어내서 고침
- 21.3 노트북처럼 도구만 줄 때와 달리, 서비스는 검색 문단을 함께 넘김. 개발용 문항에서도 같은 일이 일어남
- 서비스를 고친 뒤 같은 문항으로 다시 잰 값이므로 처음 보는 문항에서는 점수가 낮을 수 있음
- 도구 문항에는 따로 합격선을 두지 않아 전체 통과로 나옴. 날짜나 계산을 맡길 서비스라면 도구 문항의 합격선을 따로 두어야 함

- `ch21/output/` 산출물은 노트북을 다시 실행하면 다시 만들어짐. 지워도 됨
