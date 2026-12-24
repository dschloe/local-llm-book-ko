# 1장 파이썬 기초 문법

- 먼저 읽을 장: 0장
- 노트북 범위: `ch01_01` ~ `ch01_04`
- 서비스 폴더: 없음
- 실습 환경: `ch01_01`~`ch01_03`은 GPU 불필요, `ch01_04`는 GPU 권장(없으면 CPU), 의존성 그룹 `base`와 `hf`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch01_01_basics.ipynb` | 파이썬 기초 문법 | 자료형, 컬렉션, 조건·반복, 함수, 클래스 기초를 익힘 | `{VIDEO_URL_ch01_01}` |
| `ch01_02_typing_pydantic_io.ipynb` | 타입 힌트, Pydantic, 파일 입출력 | 타입 힌트와 검증, 텍스트·JSON 입출력을 익힘 | `{VIDEO_URL_ch01_02}` |
| `ch01_03_generator_async_httpx.ipynb` | 제너레이터, 비동기, httpx | yield, async/await, 로컬 HTTP 호출을 익힘 | `{VIDEO_URL_ch01_03}` |
| `ch01_04_numpy_pandas_torch.ipynb` | NumPy, pandas, PyTorch 기초 | 배열, 표, 텐서의 최소 연산을 익힘 | `{VIDEO_URL_ch01_04}` |

## 파일 목록과 실행 순서

1. `ch01_01_basics.ipynb` — 자료형, 리스트/딕셔너리/튜플/셋, 조건·반복, 함수, 클래스
2. `ch01_02_typing_pydantic_io.ipynb` — 타입 힌트, Pydantic, 파일과 JSON 입출력 (`output/`에 씀)
3. `ch01_03_generator_async_httpx.ipynb` — 제너레이터, async/await, httpx로 Ollama `/api/tags` 호출
4. `ch01_04_numpy_pandas_torch.ipynb` — NumPy, pandas, PyTorch 텐서

저장소 루트에서 실행함.

```text
uv sync --group base --group hf
uv run jupyter lab
```

- `ch01_01`~`ch01_03`은 `base`만으로 실행됨
- `ch01_04`의 torch는 `hf` 그룹에 있음
- VS Code에서는 `.venv`의 Python 3.13을 커널로 고름

## 필요한 모델과 데이터

- 이 장은 Hugging Face 모델을 쓰지 않음
- `ch01_03`은 로컬 Ollama(`http://127.0.0.1:11434`)가 켜져 있으면 `/api/tags`만 호출함
- Ollama가 없으면 해당 셀을 건너뜀
- 모델을 새로 내려받지 않음
- 공용 `data/`도 쓰지 않음. 예제 문장과 표는 노트북 안에서 만듦

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base --group hf`
- `ch01_01_basics.ipynb`: 약 19초
- `ch01_02_typing_pydantic_io.ipynb`: 약 23초
- `ch01_03_generator_async_httpx.ipynb`: 약 11초
- `ch01_04_numpy_pandas_torch.ipynb`: 약 19초
- 위 시간은 `uv run jupyter nbconvert --execute` 기준이며 커널 기동을 포함함. `ch01_03`과 `ch01_04`는 검수 수정 뒤 `--no-sync`로 다시 잼
- GPU 메모리: 유휴 약 81~96 MiB. `ch01_04`는 작은 텐서를 CUDA로 옮기며 실행 중 최대 약 195 MiB. 모델을 올리지 않음
