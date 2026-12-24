# 부록 D 캐글로 검증하는 LLM 분류 파인튜닝

- 먼저 읽을 장: 10장, 11장
- 노트북 범위: `appendix_d_01` ~ `appendix_d_03`
- 서비스 폴더: 없음
- 실습 환경: GPU 권장(없으면 CPU와 Ollama CPU 경로), 의존성 그룹 `base`·`hf`·`finetune`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `appendix_d_01_baseline.ipynb` | 대회 구조와 TF-IDF 베이스라인 | 3클래스 log loss, JSON 풀기, 응답 A·B TF-IDF 분류를 함 | `{VIDEO_URL_appendix_d_01}` |
| `appendix_d_02_embedding.ipynb` | 임베딩으로 선호 분류하기 | 같은 절차와 5겹 검증에서 임베딩 분류와 TF-IDF를 비교함 | `{VIDEO_URL_appendix_d_02}` |
| `appendix_d_03_lora_submit.ipynb` | LoRA 분류 헤드와 제출 파일 | 작은 모델에 분류 헤드와 LoRA를 붙이고 어댑터를 다시 불러 제출 파일을 검사함 | `{VIDEO_URL_appendix_d_03}` |

## 파일 목록과 실행 순서

1. `make_mock_kaggle_csv.py` — 대회와 같은 칸의 모의 CSV를 만듦
2. `appendix_d_01_baseline.ipynb` — 대회 구조, log loss, TF-IDF 베이스라인
3. `appendix_d_02_embedding.ipynb` — EmbeddingGemma 2 임베딩 분류
4. `appendix_d_03_lora_submit.ipynb` — LoRA 분류 헤드, 헤드 시작 비교, 설정 고르기, 어댑터 재로딩, 제출 파일 검사

이 부록은 인터넷이 필요한 캐글 실습을 포함하므로 책의 폐쇄망 전제 밖임.

저장소 루트에서 실행함.

```text
uv sync --group base --group hf --group finetune
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- VS Code에서는 `.venv`의 Python 3.13을 커널로 고름
- `/kaggle/input/llm-classification-finetuning/` 이 있으면 대회 데이터를 씀
- 없으면 노트북이 `data/mock_train.csv`, `data/mock_test.csv`, `data/mock_sample_submission.csv`를 만듦
- 모의 데이터 점수는 대회 점수가 아님
- `appendix_d_02`는 로컬 Ollama가 `http://127.0.0.1:11434`에서 켜져 있어야 함
- 캐글에서는 Ollama를 쓰지 않음. 대안은 `appendix_d_02`에 적음
- 캐글 로그인, 규칙 동의, 데이터 내려받기, 제출은 독자가 직접 함

모의 CSV만 다시 만들 때:

```text
uv run python appendix_d/make_mock_kaggle_csv.py
```

## 필요한 모델과 데이터

- 모델
  - `appendix_d_02`: Ollama `embeddinggemma-2:270m`
  - `appendix_d_03`: Hugging Face `unsloth/gemma-3-270m-it` 로컬 캐시
- 데이터: 대회 CSV 또는 모의 CSV. 대회 데이터는 이 저장소에 없음
- 실행 시점에는 인터넷에 접속하지 않음
- 모델을 새로 내려받는 코드는 노트북에 없음
- 비교 모델은 국산과 미국산만 다룸
- 캐글 쪽 숫자(학습 약 5.5만 행, 테스트 대략 2.5만 행, 하루 제출 10회, CPU·GPU 9시간)는 2026-12-22 공식 페이지에서 확인함
- 공개 test 예시 행 수는 로그인해야 보여 확인 못함

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
ollama pull embeddinggemma-2:270m
```

cmd:

```text
set HF_HOME=<캐시 루트>
uv run hf download unsloth/gemma-3-270m-it
```

PowerShell:

```text
$env:HF_HOME = "<캐시 루트>"
uv run hf download unsloth/gemma-3-270m-it
```

- `HF_HOME`을 정하고 `hf download`로 받으면 `HF_HOME/hub`에 저장됨
- 모델 폴더가 바로 들어 있는 캐시를 쓰면 `HF_HUB_CACHE`로 지정함
- PowerShell에서는 `$env:HF_HUB_CACHE = "<캐시 경로>"`로 지정함
- 노트북은 `local_files_only=True`로 로컬 파일만 염
- 대회 데이터는 독자가 캐글에서 규칙에 동의한 뒤 받음

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base --group hf --group finetune`
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준, 커널 기동 포함
- 측정 때 다른 작업이 GPU를 함께 쓸 수 있음. 값은 그때의 참고값임
- 아래 log loss는 모의 데이터 검증 값임. 대회 점수가 아님

| 노트북 | 실행 시간 | GPU 메모리 |
|---|---|---|
| `appendix_d_01_baseline.ipynb` | 약 17초 | 이 노트북은 CPU로 실행함 |
| `appendix_d_02_embedding.ipynb` | 약 452초 | 실행 중 GPU 최대 약 616 MiB |
| `appendix_d_03_lora_submit.ipynb` | 약 270초 | 실행 중 GPU 최대 약 2808 MiB |

- `appendix_d_01` 모의 검증 질문 40개, 105행에서 균등 예측 log loss는 1.0986, 학습 레이블 비율은 1.094, 길이만은 1.1044, TF-IDF만은 0.9112, 길이와 TF-IDF는 0.9135였음
- `appendix_d_02` 질문 묶음 5겹에서 TF-IDF만 평균 0.7859(표준편차 0.0957), TF-IDF+길이는 0.7904(0.0955), 임베딩만은 0.9140(0.0880), 임베딩+길이는 0.9387(0.1002)였음
- `appendix_d_02` 학습 손실은 20번 모두 줄었고, 고른 L2는 후보 끝값이 아니었음
- 검증 질문이 겹마다 32개라 방법의 우열을 단정하지 않음
- 모의 응답은 품질마다 정해진 말을 반복하므로 TF-IDF에 유리할 수 있음
- `appendix_d_03`은 모의 학습 분할 323행과 증강 뒤 646행, 3에폭, 최대 길이 320으로 맞춤. 작은 배치 2에 기울기 누적 4를 써서 실제 배치를 8로 키움. 학습 전체 응답 A 잘림 비율은 0.0023, 응답 B는 0.0이었음
- `appendix_d_03` 무작위 헤드의 첫 배치 손실은 5.415, 고르기 log loss는 3.1152였음. 헤드를 0으로 두면 첫 배치 손실과 고르기 log loss가 모두 1.0986이었음
- `appendix_d_03`은 설정 A·B·C를 고르기 묶음으로만 시도했고 고르기 log loss는 각각 1.0781, 1.0478, 1.0756이었음. 고른 설정은 B(에폭 3, LoRA 학습률 0.0001, 헤드 학습률 0.002, 모듈 `q_proj`·`v_proj`)임
- 마지막 묶음에서 균등 예측은 1.0986, 학습 레이블 비율은 1.1048, 학습 전은 1.0986, 학습 후는 1.0589였음. 학습 후 값은 균등 예측과 학습 레이블 비율보다 낮았음. 마지막 질문이 20개라 우열을 단정하지 않음
- 저장한 어댑터를 다시 불러 저장 전 테스트 확률과 같음을 확인함. 확률 합은 1이었고 `submission.csv` 칸과 행 수가 sample과 같았음
- GPU가 없을 때의 CPU 경로는 이번 측정에서 다시 돌리지 않음
