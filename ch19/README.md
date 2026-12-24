# 19장 폐쇄망 구축 설계와 반입

- 먼저 읽을 장: 0장, 6장
- 노트북 범위: `ch19_01` ~ `ch19_02`
- 서비스 폴더: `airgap_tools`
- 실습 환경: GPU 불필요, 의존성 그룹 `base`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch19_01_design_sizing.ipynb` | 폐쇄망 구축 설계와 용량 계산 | 망 구성을 표로 나누고 사용자 수와 문서 수로 디스크, GPU 메모리, 동시 처리 추정값을 계산함 | `{VIDEO_URL_ch19_01}` |
| `ch19_02_transfer_offline_install.ipynb` | 반입 목록과 오프라인 설치 | 휠·모델·데이터 목록을 만들고 휠 폴더만으로 설치한 뒤 해시와 라이선스 표기를 확인함 | `{VIDEO_URL_ch19_02}` |
| `ch19/airgap_tools` | 반입 해시 검증 도구 | 파일 목록, 해시 대조, 휠 라이선스 표 명령을 실행함 | `{VIDEO_URL_ch19_airgap_tools}` |

## 파일 목록과 실행 순서

1. `ch19_01_design_sizing.ipynb` — 망 구성 표와 용량 계산
2. `ch19_02_transfer_offline_install.ipynb` — 반입 묶음, 작은 휠 설치, airgap_tools 사용
3. `airgap_tools/` — `manifest`, `verify`, `licenses` 명령과 unittest

저장소 루트에서 노트북을 실행함.

```text
uv sync --group base
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- VS Code에서는 `.venv`의 Python 3.13을 커널로 고름
- 이 장은 모델을 올리지 않음

도구는 따로 실행함.

```text
cd ch19/airgap_tools
uv sync
uv run python -m unittest discover -s tests -v
uv run python -m airgap_tools manifest --root <반입폴더> --out <목록.json>
uv run python -m airgap_tools verify --root <반입폴더> --manifest <목록.json>
uv run python -m airgap_tools licenses --wheels <휠폴더>
```

- 목록 파일의 sha256은 목록과 다른 경로로 전달해야 함
- 파일과 해시 목록을 함께 바꾸면 이 도구만으로는 찾지 못함
- 라이선스 표의 자동 판정은 법률 검토를 대신하지 않음

## 필요한 모델과 데이터

- 모델: 없음. 이 장은 모델을 내려받거나 호출하지 않음
- 데이터: 노트북 안에서 만든 작은 문서, 가짜 모델 바이트, 순수 파이썬 휠
- 실행 시점에는 인터넷에 접속하지 않음
- 휠·모델 내려받기 명령은 노트북에 설명만 있고 실행하지 않음

### 내려받는 절차

실습 전에 외부망 PC에서 실제 반입 묶음을 만들 때만 씀. 이 장 노트북 실행에는 필요 없음.

```text
uvx pip download -r requirements.txt -d wheels --only-binary=:all:
uvx pip download -r requirements.txt -d wheels --only-binary=:all: --platform win_amd64 --python-version 3.13
ollama pull <모델이름>
```

- `uv pip download`는 없는 명령임
- uv가 만든 `.venv`에는 pip이 없어 `python -m pip download`도 그대로는 실패함
- uv로 pip을 불러 `uvx pip download`를 씀
- 반입 PC와 내부망 서버의 운영체제나 파이썬 버전이 다르면 `--platform`, `--python-version`을 함께 줘야 함
- Ollama 모델 파일은 Windows에서 사용자 폴더의 `.ollama/models`에 있음
- 다른 위치를 쓰려면 `OLLAMA_MODELS`를 지정함
- `manifests`와 `blobs`를 함께 옮김
- 옮긴 뒤 `ollama list`로 모델이 보이는지 확인함
- blobs 파일 이름은 sha256 값이라 파일 해시와 대조함
- 내부망에서는 받아 둔 폴더를 복사하고 해시를 대조함

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base`
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준, 커널 기동 포함
- 이 장은 GPU에 모델을 올리지 않음. GPU가 없어도 같은 순서로 실행됨

| 노트북 | 실행 시간 | GPU 메모리 |
|---|---|---|
| `ch19_01_design_sizing.ipynb` | 약 23초 | 증가 없음. 계산만 함 |
| `ch19_02_transfer_offline_install.ipynb` | 약 41초 | 증가 없음. 작은 휠 설치만 함 |

- `ch19_01`의 디스크, GPU 메모리, 동시 처리 숫자는 가정값으로 계산한 추정값이며 실측이 아님
- `ch19/output/` 산출물은 노트북을 다시 실행하면 다시 만들어짐. 지워도 됨
