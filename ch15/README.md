# 15장 벡터 검색과 벡터 DB

- 먼저 읽을 장: 3장
- 노트북 범위: `ch15_01` ~ `ch15_04`
- 서비스 폴더: 없음
- 실습 환경: `ch15_01`, `ch15_02`는 GPU 불필요. `ch15_03`, `ch15_04`는 GPU 권장(없으면 Ollama가 CPU로 임베딩). 의존성 그룹 `base`와 `rag`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch15_01_ann_hnsw.ipynb` | 전수 검색과 HNSW | NumPy 전수 검색과 작은 HNSW의 재현율·시간을 비교함 | `{VIDEO_URL_ch15_01}` |
| `ch15_02_faiss.ipynb` | FAISS 색인 | IndexFlatIP와 IndexHNSWFlat, efSearch, 저장과 재로드를 익힘 | `{VIDEO_URL_ch15_02}` |
| `ch15_03_qdrant_local.ipynb` | Qdrant 로컬 모드 | path 저장, payload, 필터, 다시 열기를 실습함 | `{VIDEO_URL_ch15_03}` |
| `ch15_04_hybrid_bm25_rrf.ipynb` | BM25와 RRF 하이브리드 | 형태소 BM25와 벡터 검색을 합치고 지표를 비교함 | `{VIDEO_URL_ch15_04}` |

## 파일 목록과 실행 순서

1. `ch15_01_ann_hnsw.ipynb` — 전수 검색, HNSW 계층 탐색, 규모와 efSearch 측정
2. `ch15_02_faiss.ipynb` — FAISS 전수·HNSW 비교, 정규화와 내적, 색인 저장
3. `ch15_03_qdrant_local.ipynb` — Qdrant 로컬 컬렉션, 필터, 재개방
4. `ch15_04_hybrid_bm25_rrf.ipynb` — BM25, 벡터 검색, RRF, 부서 필터
5. `data/regulations.jsonl` — 가상 회사 다온테크 사내 규정 문단 60개
6. `data/questions.jsonl` — 정답 문단이 붙은 질문 42개

저장소 루트에서 실행함.

```text
uv sync --group base --group rag
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- 상대 경로는 노트북이 있는 `ch15/`를 기준으로 함
- `ch15_03`, `ch15_04`는 Ollama가 [로컬 API](http://127.0.0.1:11434)에서 켜져 있어야 함
- `ch15/output/`의 FAISS 색인과 Qdrant 파일은 노트북이 다시 만듦. 지워도 됨

## 필요한 모델과 데이터

- `ch15_01`, `ch15_02`: 노트북 안에서 만든 난수 벡터
- `ch15_03`, `ch15_04`: Ollama `embeddinggemma-2:270m`
- 데이터: 이 장에서 직접 작성한 `data/regulations.jsonl`, `data/questions.jsonl`
- 실행 시점에는 외부 인터넷에 접속하지 않음
- 임베딩 호출은 [Ollama embed API](http://127.0.0.1:11434/api/embed) 이고 `keep_alive`는 `"5m"`임
- 질의 접두어는 `task: search result | query:`, 문서 접두어는 `title: 제목 | text: 본문`임. 근거는 [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)
- `ch15_04`는 BM25와 벡터가 같은 글을 보도록 문서 제목 앞에 규정 번호를 넣음
- 노트북은 모델을 내리는 셀을 두지 않음. 실습이 끝나면 아래처럼 내림

```text
ollama stop embeddinggemma-2:270m
```

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
ollama pull embeddinggemma-2:270m
```

모델 파일을 실행 PC의 Ollama 저장소로 옮기거나, 같은 이름으로 다시 등록함. GPU가 없으면 Ollama가 CPU로 임베딩함.

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, Python 3.13, RTX 4060 8GB, `uv sync --group base --group rag`
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준. 커널 기동 시간을 포함함
- 이번 측정은 다른 배치가 GPU를 쓰지 않을 때 이 장만 다시 잼
- CPU 경로는 `embeddinggemma-2:270m`을 CPU에 올린 복사본으로 잼. 수업용 노트북 코드는 GPU 기본값을 유지함

| 노트북 | 실행 시간 | GPU 메모리 |
|---|---|---|
| `ch15_01_ann_hnsw.ipynb` | 약 25초 | 노트북은 GPU를 쓰지 않음 |
| `ch15_02_faiss.ipynb` | 약 20초 | 노트북은 GPU를 쓰지 않음 |
| `ch15_03_qdrant_local.ipynb` | GPU 약 18초, CPU 약 27초 | GPU 실행 전 178 MiB, 최고 659 MiB. CPU 실행 중 모델은 100% CPU |
| `ch15_04_hybrid_bm25_rrf.ipynb` | GPU 약 17초, CPU 약 28초 | GPU 실행 전 178 MiB, 최고 659 MiB. CPU 실행 중 모델은 100% CPU |

- `ch15_01` 이번 실행: 문서 2000개에서 평균 방문 359.3, 전수 비교 2000. 전수 검색 시간이 더 짧았음. efSearch 10→64에서 재현율@10 0.663→0.980
- `ch15_02` 이번 실행: 문서 8000개에서 efSearch 8의 recall@10은 0.460, 128은 0.988. 검색 초는 예열 뒤 중앙값이며 0.001초 안팎에서 일부 구간이 뒤집힘
- `ch15_04` 이번 실행: 질문 42개, 필터 없음. recall@5는 벡터 0.952, BM25 0.952, RRF 0.976. MRR은 벡터 0.915, BM25 0.879, RRF 0.883. Q34는 벡터만 상위 5개에 정답을 넣고 RRF는 넣지 못함. Q38은 0점 문단을 뺀 뒤 RRF가 상위 5개에 정답을 넣음. 작은 표본임
