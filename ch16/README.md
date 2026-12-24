# 16장 RAG

- 먼저 읽을 장: 15장
- 노트북 범위: `ch16_01` ~ `ch16_04`
- 서비스 폴더: `rag_api`
- 실습 환경: `ch16_01`은 GPU 불필요. `ch16_02`~`ch16_04`와 서비스는 GPU 권장(없으면 CPU). 의존성 그룹 `base`, `hf`, `rag`, `service`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch16_01_parse_chunk.ipynb` | 파싱과 청킹 | 형식별 파싱과 세 가지 청킹을 같은 질문으로 비교함 | `{VIDEO_URL_ch16_01}` |
| `ch16_02_hybrid_rerank.ipynb` | 하이브리드와 재순위화 | 재순위화 모델을 직접 만들고 검색 방법을 비교함 | `{VIDEO_URL_ch16_02}` |
| `ch16_03_citation_eval.ipynb` | 인용과 평가 | 근거 번호 답, 인용 검사, 거절, 지표를 직접 셈 | `{VIDEO_URL_ch16_03}` |
| `ch16_04_semantic_cache.ipynb` | 시맨틱 캐시 | 질문 임베딩 캐시의 맞은 적중과 틀린 적중을 봄 | `{VIDEO_URL_ch16_04}` |
| `ch16/rag_api` | RAG API 서비스 | 문서 적재, 검색, 인용 답변, 스트리밍을 다룸 | `{VIDEO_URL_ch16_rag_api}` |

## 파일 목록과 실행 순서

1. `data/make_pdfs.py` — 규정 PDF를 만듦. 이미 `data/policy_docs/`에 PDF가 있음
2. `data/policy_docs/` — 다온테크 규정 문서 10개
3. `data/build_questions.py` — 정답 문자 범위를 찾아 `questions.jsonl`을 만듦
4. `data/questions.jsonl` — 정답 문자 범위가 붙은 질문 42개
5. `data/read_autorag.py` — AutoRAGRetrieval parquet를 읽음
6. `ch16_01_parse_chunk.ipynb` — 파싱, 정리, 청킹 비교
7. `ch16_02_hybrid_rerank.ipynb` — 하이브리드 검색과 재순위화
8. `ch16_03_citation_eval.ipynb` — 인용 답과 평가
9. `ch16_04_semantic_cache.ipynb` — 시맨틱 캐시
10. `rag_api/` — FastAPI 서비스와 가짜 업스트림 시험

노트북은 `ch16/`에서 실행함. 의존성 설치는 저장소 루트에서 함.

```text
uv sync --group base --group hf --group rag --group service
cd ch16
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- 상대 경로는 노트북이 있는 `ch16/`를 기준으로 함
- `ch16_02`와 재순위화를 켠 서비스는 환경 변수 `HF_HUB_CACHE`에 허브 캐시 경로를 넣음
- `ch16_02`의 AutoRAGRetrieval 비교는 환경 변수 `AUTORAG_DIR`에 데이터 폴더를 넣음. 예: `mteb__AutoRAGRetrieval` 폴더 또는 그 상위 `datasets` 폴더
- Ollama가 [로컬 API](http://127.0.0.1:11434)에서 켜져 있어야 함
- `ch16/output/`는 다시 만들 수 있는 산출물 자리임

서비스는 따로 실행함.

```text
cd ch16/rag_api
uv sync
uv run uvicorn app.main:app
```

## 필요한 모델과 데이터

- 생성: Ollama `gemma4:e4b-it-qat`
- 임베딩: Ollama `embeddinggemma-2:270m`
- 재순위화: Hugging Face `nvidia/llama-nemotron-rerank-1b-v2`
- 데이터: 이 장에서 직접 작성한 규정 문서와 질문
- 공개 데이터: AutoRAGRetrieval. 라이선스 MIT. 질문 114개, 문서 720개, 정답 연결 114개. 제목은 모두 비어 있음
- 실행 시점에는 외부 인터넷에 접속하지 않음
- 임베딩 접두어는 질의 `task: search result | query:`, 문서 `title: 제목 | text: 본문`임. 제목이 없으면 `title: none`을 씀. 근거는 [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)
- 재순위화 입력은 `question:{질문} \n \n passage:{문단}`임. 근거는 [nvidia/llama-nemotron-rerank-1b-v2](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2)
- allganize RAG 평가셋은 문서 PDF가 승인되지 않아 쓰지 않음
- AutoRAGRetrieval 원문은 저장소에 복사하지 않음

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
ollama pull embeddinggemma-2:270m
```

재순위화 모델은 허브에서 받아 캐시에 둠. 실행 PC에서는 `HF_HUB_CACHE`로 그 캐시 경로를 가리키고 `local_files_only`로 읽음.

```text
uv run hf download nvidia/llama-nemotron-rerank-1b-v2
```

AutoRAGRetrieval은 [데이터 카드](https://huggingface.co/datasets/mteb/AutoRAGRetrieval)에서 받아 둠. 실행 PC에서는 `AUTORAG_DIR`로 그 폴더를 가리킴.

## 실행 시간과 GPU 메모리

RTX 4060 8GB, Ollama와 로컬 재순위화 캐시로 Restart & Run All 한 값임. GPU 메모리는 실행 중 `nvidia-smi` 사용량의 최댓값임.

| 노트북 | 실행 시간 | GPU 최대 사용량 | 저장된 결과 |
|---|---|---|---|
| `ch16_01_parse_chunk.ipynb` | 26초 | 쓰지 않음 | 답 있는 34문항 BM25 recall@5: 고정 0.765, 문단 0.765, 조항 0.765. 맞은 수 26. 평균 문맥 형태소 181.8 / 128.3 / 102.9. 조각 37 / 49 / 60. PDF 세 개는 문단 조각이 문서당 1개. PDF를 빼면 recall@5 0.773 / 0.818 / 0.818, 문항 22 |
| `ch16_02_hybrid_rerank.ipynb` | 272초 | 3564 MiB | 장치 CUDA, bfloat16. 빠진·남는 가중치 0. 카드 예시 점수 20.875 / -23.125 / -0.2949, 순위 같음. 후보 20. 규정 34문항 recall@5: 벡터만 0.971(33), 하이브리드 0.912(31), 재순위화 1.0(34). recall@1 0.676 / 0.588 / 0.765. MRR 0.796 / 0.742 / 0.873. 재순위화 질문당 중앙값 461.9 ms. AutoRAG 114문항 recall@5: 벡터만 0.930(106), 하이브리드 0.974(111), 재순위화 0.930(106) |
| `ch16_03_citation_eval.ipynb` | 55초 | 4776 MiB | 생각 기능 끔. 문맥 재현율 0.971, 정답 포함 0.912, 인용 정밀도 1.0, 인용 재현율 1.0, 거절 정밀도 0.8, 거절 재현율 1.0. 인용 채점 32문항. 검색 실패 1, 생성 실패 2. Q32 검색 통과. `[1, 2]`와 `[1,2]`를 `[1, 2]`로 읽음 |
| `ch16_04_semantic_cache.ipynb` | 21초 | 625 MiB | 쌍 32개. 국내·해외 숙박비 유사도 0.943, 본인·자녀 결혼 휴가 0.928. 임계값 0.80 / 0.85 / 0.90 / 0.92 / 0.95에서 임계값만 맞은 적중 12 / 8 / 5 / 0 / 0, 틀린 적중 8 / 6 / 3 / 3 / 0. 추가 확인을 넣으면 맞은 적중과 틀린 적중이 모두 0. 사실상 같은 질문만 다시 쓰는 캐시임 |

- `ch16_02`는 GPU 여유가 2800 MiB 미만이면 CPU로 재순위화함. 저장된 실행은 CUDA임
- 문항이 적어 일반적인 우열로 보지 않음
- 16.4 임계값 0.92에서 맞은 적중 0, 틀린 적중 3임. 틀린 적중이 없는 0.95는 맞은 적중도 0이라, 이 모델과 질문에서는 임계값만으로 쓸 수 없음
- 16.4에서 추가 확인을 넣으면 모든 임계값에서 맞은 적중과 틀린 적중이 0임. 단어와 숫자가 모두 같아야 하므로 사실상 같은 질문만 다시 쓰는 캐시임
- 서비스 시험은 `rag_api`에서 `uv run pytest -q`로 40개 통과함
- 서비스에서 실제 모델로 적재, 질문, 문서 교체, 삭제를 확인함. CPU 재순위 검색 3회의 중앙값은 14.833초임
- `/v1/chat/completions`에서 같은 질문의 출력 토큰은 값 없음 128, `think: false` 128, `reasoning_effort: "none"` 12임. 생각 글은 각각 496자, 496자, 0자임
