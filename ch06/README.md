# 6장 Hugging Face 오프라인 사용

- 먼저 읽을 장: 4장, 5장
- 노트북 범위: ch06_01 ~ ch06_03
- 서비스 폴더: 없음
- 실습 환경: GPU 권장(없으면 CPU와 bf16), 의존성 그룹 base·hf

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| ch06_01_hub_cache.ipynb | 허브 캐시 구조 | 로컬 캐시의 blobs, refs, snapshots를 파일 단위로 봄 | {VIDEO_URL_ch06_01} |
| ch06_02_auto_classes.ipynb | Auto 클래스로 로컬 모델 불러오기 | AutoConfig, AutoTokenizer, AutoModelForCausalLM으로 한국어 답을 생성함 | {VIDEO_URL_ch06_02} |
| ch06_03_offline_check.ipynb | 오프라인 로딩과 반입 점검 | HF_HUB_OFFLINE 로딩과 파일 해시, safetensors, 라이선스, 원격 코드를 점검함 | {VIDEO_URL_ch06_03} |

## 파일 목록과 실행 순서

1. `ch06_01_hub_cache.ipynb`
2. `ch06_02_auto_classes.ipynb`
3. `ch06_03_offline_check.ipynb`

저장소 최상위에서 설치한 뒤 노트북을 엶.

```text
uv sync --group base --group hf
uv run jupyter lab
```

각 노트북은 Restart & Run All로 위에서부터 실행함. `ch06_01`은 CPU로 충분함. `ch06_02`와 `ch06_03`은 GPU를 권장하고, GPU가 없거나 여유 메모리가 부족하면 CPU와 bf16으로 실행함.

## 필요한 모델과 데이터

- 모델: `kakaocorp/kanana-1.5-2.1b-instruct-2505`
- 데이터: 없음. 생성 예문은 노트북 안에서 짧은 한국어 문장으로 만듦
- 가중치 크기: 약 4.6GB, bf16
- `trust_remote_code`는 쓰지 않음

### 내려받는 절차

실행 시점에는 인터넷에 접속하지 않음. 아래는 실습 전에 외부망 PC에서 한 번 받아 두는 절차임.

Windows PowerShell:

```text
$env:HF_HOME = "$HOME\.cache\huggingface"
uv run hf download kakaocorp/kanana-1.5-2.1b-instruct-2505
```

Linux 또는 macOS:

```text
export HF_HOME="$HOME/.cache/huggingface"
uv run hf download kakaocorp/kanana-1.5-2.1b-instruct-2505
```

`HF_HOME`을 정하면 허브 캐시는 기본값으로 `$HF_HOME/hub`에 쌓임. 노트북은 `HF_HUB_CACHE`가 있으면 그 값을, 없으면 `HF_HOME` 기준 기본 캐시를 읽음. 캐시 루트를 코드에 적지 않음. 표준 위치와 다른 캐시 루트를 쓸 때는 `HF_HUB_CACHE`를 그 폴더로 정함.

반입 검사에서는 캐시 안의 `trees` 해시만 보지 않고, 외부망에서 따로 적어 온 해시와 대조함. 자세한 절차는 19장에서 이어 봄.

## 실행 시간과 GPU 메모리 사용량

측정 환경: Windows 11, RTX 4060 8GB, Python 3.13. `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준이며 커널 기동을 포함함.

| 노트북 | 실행 시간 | GPU 최대 사용량 |
|---|---|---|
| ch06_01_hub_cache.ipynb | 약 19초 | 노트북은 GPU를 쓰지 않음 |
| ch06_02_auto_classes.ipynb | 약 40초 | 7913 MiB |
| ch06_03_offline_check.ipynb | 약 54초 | 4420 MiB |

`ch06_02`와 `ch06_03`은 GPU에서 bf16으로 실행함. GPU가 없거나 여유 메모리가 부족하면 같은 노트북이 CPU로 실행됨.
