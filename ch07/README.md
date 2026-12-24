# 7장 프롬프트 엔지니어링

- 먼저 읽을 장: 6장
- 노트북 범위: `ch07_01` ~ `ch07_04`
- 서비스 폴더: 없음
- 실습 환경: GPU 권장(없으면 Ollama가 CPU로 실행), 의존성 그룹 `base`와 `hf`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch07_01_system_user.ipynb` | system과 user 분리 | system과 user 역할을 나눠 같은 질문의 답을 비교함 | `{VIDEO_URL_ch07_01}` |
| `ch07_02_fewshot_cot.ipynb` | few-shot과 단계적 풀이 | zero-shot, few-shot, 단계적 풀이의 정답 수를 셈 | `{VIDEO_URL_ch07_02}` |
| `ch07_03_structured_output.ipynb` | 구조화 출력과 재시도 | Pydantic 스키마로 JSON을 받고 검증 실패 시 다시 요청함 | `{VIDEO_URL_ch07_03}` |
| `ch07_04_injection_regression.ipynb` | 인젝션과 회귀 시험 | 숨은 지시문 전후를 보고 프롬프트 두 버전을 고정 문항으로 돌림 | `{VIDEO_URL_ch07_04}` |

## 파일 목록과 실행 순서

1. `ch07_01_system_user.ipynb` — system/user 분리, 역할과 제약 비교
2. `ch07_02_fewshot_cot.ipynb` — zero-shot, few-shot, 단계적 풀이, 한국어 문항 12개 채점
3. `ch07_03_structured_output.ipynb` — Pydantic 스키마, JSON 검증, 오류를 붙인 재시도
4. `ch07_04_injection_regression.ipynb` — 문서 속 숨은 지시문, 방어 문구 전후, 회귀 시험 표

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
| `ch07_01_system_user.ipynb` | 약 50초 | 약 4388 MiB |
| `ch07_02_fewshot_cot.ipynb` | 약 189초 | 약 4366 MiB |
| `ch07_03_structured_output.ipynb` | 약 54초 | 약 4276 MiB |
| `ch07_04_injection_regression.ipynb` | 약 107초 | 약 4802 MiB |

- 유휴 GPU 메모리는 약 182 MiB였음
- 이번 측정에서는 `num_ctx` 2048을 씀
- GPU가 없을 때의 CPU 경로는 이번 측정에서 다시 돌리지 않음
