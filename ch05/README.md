# 5장 텍스트 생성과 디코딩

- 먼저 읽을 장: 2장, 4장
- 노트북 범위: `ch05_01` ~ `ch05_03`
- 서비스 폴더: 없음
- 실습 환경: GPU 없어도 CPU로 실행 가능함, 의존성 그룹 `base`·`hf`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| ch05_01_autoregressive_loop.ipynb | 생성 루프 | generate 없이 그리디로 토큰을 하나씩 뽑는 자기회귀 루프를 구현함 | {VIDEO_URL_ch05_01} |
| ch05_02_sampling.ipynb | 샘플링 비교 | temperature, top-k, top-p를 직접 구현하고 같은 프롬프트의 결과 분포를 비교함 | {VIDEO_URL_ch05_02} |
| ch05_03_kv_cache.ipynb | KV 캐시와 속도 | use_cache 켜고 끈 생성 속도와 메모리를 비교하고 컨텍스트 길이별 시간을 측정함 | {VIDEO_URL_ch05_03} |

## 파일 목록과 실행 순서

1. `ch05_01_autoregressive_loop.ipynb`
2. `ch05_02_sampling.ipynb`
3. `ch05_03_kv_cache.ipynb`

저장소 최상위에서 설치한 뒤 노트북을 염.

```text
uv sync --group hf
uv run jupyter lab
```

각 노트북은 Restart & Run All로 위에서부터 실행함.

## 필요한 모델과 데이터

- 모델: `unsloth/gemma-3-270m-it` (Hugging Face 로컬 캐시)
- 데이터: 없음. 노트북 안에서 짧은 한국어 예문을 만듦

### 내려받는 절차

실행 시점에는 인터넷에 접속하지 않음. 아래는 실습 전에 외부망 PC에서 한 번 받아 두는 절차임.

Windows PowerShell:

```text
$env:HF_HOME = "<캐시 루트>"
uv run hf download unsloth/gemma-3-270m-it
```

- `HF_HOME`을 정하고 `hf download`로 받으면 `HF_HOME/hub`에 저장됨
- 모델 폴더가 바로 들어 있는 캐시를 쓰면 `HF_HUB_CACHE`로 지정함
- 노트북은 `local_files_only=True`로 로컬 파일만 염

## 실행 시간과 GPU 메모리 사용량

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13. GPU가 없으면 CPU 경로로 같은 노트북이 돔
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준

| 노트북 | 실행 시간 | GPU 최대 사용량 |
|---|---|---|
| ch05_01_autoregressive_loop.ipynb | 61.17초 | 562.1 MB |
| ch05_02_sampling.ipynb | 69.55초 | 539.5 MB |
| ch05_03_kv_cache.ipynb | 181초 | 1355.3 MB |

- 시간은 nbconvert 전체 실행 시간이며 커널 기동을 포함함
- GPU 값은 각 노트북이 출력한 GPU 최대 사용량임
- 측정 중 `nvidia-smi`에는 다른 프로세스 사용량이 함께 잡힐 수 있음
