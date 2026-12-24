# 18장 에이전트 설계 패턴과 평가

- 먼저 읽을 장: 17장
- 노트북 범위: `ch18_01` ~ `ch18_03`
- 서비스 폴더: 없음
- 실습 환경: GPU 권장(없으면 Ollama가 CPU로 실행), 의존성 그룹 `base`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch18_01_agent_loop.ipynb` | 에이전트 루프 | 도구 결과를 다시 넣는 루프와 반복·오류 처리를 구현함 | `{VIDEO_URL_ch18_01}` |
| `ch18_02_reflection_planning.ipynb` | 비평과 계획 | 초안·비평·수정과 계획 실행을 한 번에 답하기와 비교함 | `{VIDEO_URL_ch18_02}` |
| `ch18_03_tracing_eval.ipynb` | 트레이싱과 궤적 평가 | 단계 기록을 JSONL로 남기고 정확도와 궤적을 나눠 평가함 | `{VIDEO_URL_ch18_03}` |

## 파일 목록과 실행 순서

1. `ch18_01_agent_loop.ipynb` — 계산기, 문서 검색, 결과 재입력 루프, 최대 반복과 잘못된 호출 처리, 오류 뒤 회복
2. `ch18_02_reflection_planning.ipynb` — 고정 문항 6개로 한 번에 답하기, 초안, 비평 수정, 계획 실행의 정답 수와 호출 수 비교
3. `ch18_03_tracing_eval.ipynb` — 단계 기록 `output/traces.jsonl`, 최종 답과 궤적 평가, 손으로 만든 궤적

저장소 루트에서 실행함.

```text
uv sync --group base
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- VS Code에서는 `.venv`의 Python 3.13을 커널로 고름
- 로컬 Ollama가 `http://127.0.0.1:11434`에서 켜져 있어야 함
- 노트북은 `keep_alive`를 `5m`으로 두고 끝나도 모델을 내리지 않음

### 모델 내리기

다른 작업이 끝난 뒤에만 내림.

```text
ollama stop gemma4:e4b-it-qat
```

## 필요한 모델과 데이터

- 모델: Ollama `gemma4:e4b-it-qat`
- 데이터: 노트북 안에서 만든 짧은 안내 문서와 고정 문항
- 실행 시점에는 인터넷에 접속하지 않음
- 모델을 새로 내려받는 코드는 노트북에 없음
- `ch18_03`은 실행할 때 `ch18/output/traces.jsonl`을 만듦

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
```

노트북은 이미 설치된 로컬 모델만 호출함. GPU가 없으면 Ollama가 CPU로 실행함.

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base`
- 측정 명령: `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace`
- 시간은 nbconvert 전체 실행 시간이며 커널 기동을 포함함
- GPU 메모리는 실행 중 `nvidia-smi`로 샘플링한 값임. GPU는 다른 작업과 같이 씀
- `ch18_01_agent_loop.ipynb`: 약 22초, 측정 최대 약 4777 MiB
- `ch18_02_reflection_planning.ipynb`: 약 55초, 측정 최대 약 4777 MiB
- `ch18_03_tracing_eval.ipynb`: 약 22초, 측정 최대 약 4306 MiB
- GPU 값은 같은 GPU를 쓰는 다른 프로세스와 겹칠 수 있음
- 이번 실행에서 `ch18_02`는 문항 6개 중 한 번에 답하기 3개, 초안 6개, 비평 수정 6개, 계획 실행 4개가 맞았음. 호출 수는 각각 6, 6, 18, 19였음
- 초안이 틀렸다가 고쳐진 수는 0, 맞았다가 망가진 수도 0임. 이번 실험에서는 비평 수정이 초안보다 정답 수가 늘지 않음
- 한 번에 답하기는 숫자만 또는 요일만 요구하고, 초안은 풀이를 허용함. 표본이 작아 일반화하지 않음
- 이번 실행에서 `ch18_03`은 과제 7개 중 정답 6개, 기대한 도구 사용 6개였음. t5는 도구를 쓰지 않고 오답이었음. 표본이 작음
