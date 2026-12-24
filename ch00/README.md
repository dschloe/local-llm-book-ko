# 0장 개발 환경 준비

- 먼저 읽을 장: 없음
- 노트북 범위: `ch00_01` ~ `ch00_01`
- 서비스 폴더: 없음
- 실습 환경: GPU 필수는 아님, 의존성 그룹 `base` (torch로 GPU를 보려면 `hf`)

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch00_01_setup_check.ipynb` | GPU·uv·Python 설치, VS Code 커널 연결, Ollama 첫 실행 | 개발 환경 상태를 확인하고 설치 순서를 익힘 | `{VIDEO_URL_ch00_01}` |

## 파일 목록과 실행 순서

1. `ch00_01_setup_check.ipynb` — 파이썬, 라이브러리, GPU, Ollama 응답을 확인하고 표로 출력함

저장소 루트에서 실행함.

```text
uv sync --group base
uv sync --group base --group hf
uv run jupyter lab
```

- `base`만으로도 노트북은 실행됨
- torch로 GPU를 확인하려면 `hf` 그룹이 필요함
- VS Code에서는 오른쪽 위 커널로 `.venv`의 Python 3.13을 고름

## 필요한 모델과 데이터

- 이 장은 모델과 데이터를 쓰지 않음
- Ollama 확인은 이미 켜져 있는 로컬 서버(`http://127.0.0.1:11434`)만 봄
- 모델을 새로 내려받지 않음
- 폐쇄망에서는 드라이버, uv, Python, VS Code, Git, Ollama를 미리 설치해 둠

### 설치 절차 요약

- NVIDIA 드라이버를 설치한 뒤 `nvidia-smi`로 GPU를 확인함
- uv를 설치하고 `uv python install 3.13`으로 Python 3.13을 준비함
- 저장소 루트에서 `uv sync --group base`를 실행함
- VS Code와 Jupyter 확장을 설치하고 `.venv` 커널을 연결함
- Git을 설치함
- Ollama를 설치하고 앱을 실행함

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base --group hf`
- `ch00_01_setup_check.ipynb`: 약 15초 (`uv run --no-sync jupyter nbconvert --execute` 기준, 커널 기동 포함)
- GPU 메모리: 유휴 약 81 MiB. 이 노트북은 모델을 올리지 않음. 실행 중 최대 약 81 MiB
