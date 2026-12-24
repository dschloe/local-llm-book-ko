# 3장 임베딩과 유사도

- 먼저 읽을 장: 2장
- 노트북 범위: ch03_01 ~ ch03_04
- 서비스 폴더: 없음
- 실습 환경: GPU 권장, 의존성 그룹 base. GPU가 없으면 Ollama가 CPU로 임베딩함

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| ch03_01_word_vectors.ipynb | 단어 벡터 | 공기행렬과 SVD로 가까운 단어를 봄 | {VIDEO_URL_ch03_01} |
| ch03_02_cosine_similarity.ipynb | 코사인·내적·L2 | 세 지표를 직접 계산하고 차이를 비교함 | {VIDEO_URL_ch03_02} |
| ch03_03_sentence_embedding.ipynb | 문장 임베딩 검색 | 두 임베딩 모델로 한국어 문장 검색을 비교함 | {VIDEO_URL_ch03_03} |
| ch03_04_matryoshka.ipynb | Matryoshka 차원 축소 | 앞차원을 잘라 검색 품질 변화를 봄 | {VIDEO_URL_ch03_04} |

## 파일 목록과 실행 순서

1. `ch03_01_word_vectors.ipynb`
2. `ch03_02_cosine_similarity.ipynb`
3. `ch03_03_sentence_embedding.ipynb`
4. `ch03_04_matryoshka.ipynb`

저장소 루트에서 아래를 실행함.

```
uv sync --group base
uv run jupyter lab
```

각 노트북은 Restart & Run All로 위에서부터 실행함. `ch03_03`, `ch03_04`는 Ollama가 켜져 있어야 함.

## 필요한 모델과 데이터

- `ch03_01`, `ch03_02`: 노트북 안에 직접 작성한 문장과 벡터
- `ch03_03`: Ollama `embeddinggemma:latest`, `embeddinggemma-2:270m`
- `ch03_04`: Ollama `embeddinggemma-2:270m`
- 내려받기 절차(폐쇄망에 넣기 전, 인터넷이 되는 준비 PC에서 수행)
  1. Ollama를 설치함
  2. `ollama pull embeddinggemma:latest`
  3. `ollama pull embeddinggemma-2:270m`
  4. 모델 파일을 실행 PC의 Ollama 저장소로 옮기거나, 같은 이름으로 다시 등록함
- 실행 시점에는 외부 인터넷에 접속하지 않음. 호출은 `http://127.0.0.1:11434/api/embed` 이고 `keep_alive`는 0임
- EmbeddingGemma 2 Matryoshka 지원 근거: [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, Python 3.13, RTX 4060 8GB
- `uv run jupyter nbconvert --to notebook --execute --inplace` 기준
- GPU가 없으면 `ch03_03`, `ch03_04`가 CPU로 더 오래 걸림. CPU 경로는 이번에 따로 재지 않음
- ch03_01: 약 10초, GPU 미사용
- ch03_02: 약 8초, GPU 미사용
- ch03_03: 약 32~78초
- ch03_04: 약 27~75초
- 실행이 끝나면 `keep_alive` 0으로 임베딩 모델을 내림
- 이번 재실행의 GPU 최대 사용량은 측정 직전에 다른 모델이 올라가 있어 임베딩 단독 값으로 적지 않음
