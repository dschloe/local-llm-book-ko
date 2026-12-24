# 8장 컨텍스트 엔지니어링

- 먼저 읽을 장: 7장
- 노트북 범위: `ch08_01` ~ `ch08_04`
- 서비스 폴더: 없음
- 실습 환경: GPU 권장(없으면 Ollama가 CPU로 실행), 의존성 그룹 `base`와 `hf`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch08_01_context_budget.ipynb` | 컨텍스트 예산 | `num_ctx`와 `prompt_eval_count`로 토큰 예산을 재고 배분 표를 만듦 | `{VIDEO_URL_ch08_01}` |
| `ch08_02_failure_modes.ipynb` | 실패 모드 | 잡담 섞임, 정답 위치, 예산 초과 때 요청 결과를 작은 실험으로 봄 | `{VIDEO_URL_ch08_02}` |
| `ch08_03_compress_prune.ipynb` | 압축과 가지치기 | 요약 압축과 가지치기 뒤 토큰 수와 정답 유지를 비교함 | `{VIDEO_URL_ch08_03}` |
| `ch08_04_chat_memory.ipynb` | 대화 메모리 | 최근 N턴, 요약 메모리, 사실 저장이 앞 사실을 기억하는지 비교함 | `{VIDEO_URL_ch08_04}` |

## 파일 목록과 실행 순서

1. `ch08_01_context_budget.ipynb` — 항목별 토큰 측정과 배분 표
2. `ch08_02_failure_modes.ipynb` — 관련 없는 내용, 정답 위치, 예산 초과
3. `ch08_03_compress_prune.ipynb` — 요약 압축, 가지치기, 토큰과 정답 비교
4. `ch08_04_chat_memory.ipynb` — 최근 N턴, 요약 메모리, 사실 저장 메모리

저장소 루트에서 실행함.

```text
uv sync --group base --group hf
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- VS Code에서는 `.venv`의 Python 3.13을 커널로 고름
- 로컬 Ollama가 `http://localhost:11434`에서 켜져 있어야 함

## 필요한 모델과 데이터

- 모델: Ollama `gemma4:e4b-it-qat`
- 데이터: 노트북 안에서 만든 짧은 한국어 문장
- 실행 시점에는 인터넷에 접속하지 않음
- 모델을 새로 내려받는 코드는 노트북에 없음

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
```

노트북은 이미 설치된 로컬 모델만 호출함. GPU가 없으면 Ollama가 CPU로 실행함.

## 실행 시간과 GPU 메모리

측정 환경: Windows 11, RTX 4060 8GB, Python 3.13. GPU를 혼자 쓰는 상태에서 `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준이며 커널 기동을 포함함. GPU 최대 사용량은 실행 중 `nvidia-smi` 샘플링 값임.

| 노트북 | 실행 시간 | GPU 최대 사용량 |
|---|---|---|
| `ch08_01_context_budget.ipynb` | 약 71초 | 약 4408 MiB |
| `ch08_02_failure_modes.ipynb` | 약 117초 | 약 4472 MiB |
| `ch08_03_compress_prune.ipynb` | 약 96초 | 약 4378 MiB |
| `ch08_04_chat_memory.ipynb` | 약 143초 | 약 4300 MiB |

- 유휴 GPU 메모리는 약 182 MiB였음
- GPU를 혼자 쓰는 상태에서 다시 재니 네 노트북의 최대 사용량은 약 4300~4472 MiB임
- GPU가 없을 때의 CPU 경로는 이번 측정에서 다시 돌리지 않음
