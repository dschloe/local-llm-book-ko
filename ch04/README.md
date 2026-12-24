# 4장 트랜스포머와 어텐션

- 먼저 읽을 장: 2장, 3장
- 노트북 범위: `ch04_01` ~ `ch04_04`
- 서비스 폴더: 없음
- 실습 환경: GPU 없어도 CPU로 실행 가능함, 의존성 그룹 `base`·`hf`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| ch04_01_attention_numpy.ipynb | 어텐션 손 계산 | 작은 행렬로 Q·K·V, 스케일드 닷프로덕트 어텐션, 인과 마스크를 계산함 | {VIDEO_URL_ch04_01} |
| ch04_02_multihead_position.ipynb | 멀티헤드·위치 | 멀티헤드 분할과 사인 위치 인코딩, RoPE를 구현해 비교함 | {VIDEO_URL_ch04_02} |
| ch04_03_transformer_block.ipynb | 블록 조립 | nn.Module로 어텐션·RMSNorm·FFN·잔차 블록을 조립하고 shape를 확인함 | {VIDEO_URL_ch04_03} |
| ch04_04_inspect_real_model.ipynb | 실제 모델 들여다보기 | 로컬 Gemma 3 270M의 config, 층 구조, 파라미터 수, 어텐션 가중치 shape를 읽음 | {VIDEO_URL_ch04_04} |

## 파일 목록과 실행 순서

1. `ch04_01_attention_numpy.ipynb`
2. `ch04_02_multihead_position.ipynb`
3. `ch04_03_transformer_block.ipynb`
4. `ch04_04_inspect_real_model.ipynb`

저장소 최상위에서 설치한 뒤 노트북을 염.

```text
uv sync --group hf
uv run jupyter lab
```

- `ch04_01`은 `base`만으로도 실행됨
- 나머지 노트북은 `hf` 그룹이 필요함
- 각 노트북은 Restart & Run All로 위에서부터 실행함

## 필요한 모델과 데이터

- 모델: `unsloth/gemma-3-270m-it` (Hugging Face 로컬 캐시)
- 데이터: 없음. 노트북 안에서 짧은 한국어 예문을 만듦
- `ch04_01` ~ `ch04_03`은 모델이 필요 없음
- `ch04_04`만 모델을 불러옴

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
| ch04_01_attention_numpy.ipynb | 23.27초 | 연산에 GPU를 쓰지 않음 |
| ch04_02_multihead_position.ipynb | 25.73초 | 작은 텐서만 CUDA에 올림 |
| ch04_03_transformer_block.ipynb | 28.15초 | 작은 텐서만 CUDA에 올림 |
| ch04_04_inspect_real_model.ipynb | 56.89초 | 525.2 MB |

- 시간은 nbconvert 전체 실행 시간이며 커널 기동을 포함함
- `ch04_04`의 GPU 값은 노트북이 출력한 `torch.cuda.max_memory_allocated()`임
- 측정 중 `nvidia-smi`에는 다른 프로세스 사용량이 함께 잡힐 수 있음
