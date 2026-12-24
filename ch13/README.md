# 13장 로컬 모델 선택과 양자화

- 먼저 읽을 장: 4장, 5장, 6장, 10장, 11장
- 노트북 범위: ch13_01 ~ ch13_04
- 서비스 폴더: 없음
- 실습 환경: GPU 권장(없으면 계산과 채점 시험만 하고 Ollama 실측은 건너뜀), 의존성 그룹 base·hf

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch13_01_model_selection.ipynb` | 로컬 모델 선택 기준 | 라이선스, 한국어 근거, 바탕 모델 국적, 8GB 가능 여부로 후보를 걸러 냄 | `{VIDEO_URL_ch13_01}` |
| `ch13_02_vram_kv_cache.ipynb` | VRAM과 KV 캐시 계산 | 설정값으로 가중치와 KV를 계산하고 llama.cpp 로그의 KV 버퍼와 맞춰 봄 | `{VIDEO_URL_ch13_02}` |
| `ch13_03_quantization.ipynb` | 양자화 원리와 Gemma 4 비교 | 대칭·비대칭·블록 양자화를 구현하고, Gemma 4 두 태그와 초안 모델, GPU 층 수에 따른 속도를 비교함 | `{VIDEO_URL_ch13_03}` |
| `ch13_04_budget_table.ipynb` | 8GB 예산표와 한국어 문항 평가 | 네 모델을 함께 올렸을 때 전용 메모리에 다 들어가는지 재고 한국어 문항 30개 점수를 봄 | `{VIDEO_URL_ch13_04}` |

## 파일 목록과 실행 순서

1. `ch13_01_model_selection.ipynb` — 선택 기준 표와 후보 걸러내기
2. `ch13_02_vram_kv_cache.ipynb` — 가중치·KV 계산, Kanana 텐서 확인, GPU 메모리 실측, llama.cpp KV 로그 비교
3. `ch13_03_quantization.ipynb` — 양자화 구현, 실제 가중치 오차, Gemma 4 두 태그 비교, `llama-bench` 측정
4. `ch13_04_budget_table.ipynb` — 8GB 예산, 함께 올리기 실측, 문맥·동시 요청 초과, CPU로 밀려날 때의 속도, 한국어 문항 30개 평가, vLLM 비교

저장소 루트에서 설치한 뒤 노트북을 엶.

```text
uv sync --group base --group hf
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- VS Code에서는 `.venv`의 Python 3.13을 커널로 고름
- `ch13_01`은 GPU를 쓰지 않음
- `ch13_02`, `ch13_03`, `ch13_04`는 로컬 Ollama가 `http://127.0.0.1:11434`에서 켜져 있어야 함
- GPU가 없으면 계산과 채점 시험만 하고 Ollama 실측은 건너뜀. 측정값은 GPU 실행과 다름
- 호출은 temperature 0, seed 42, `think` 끔을 씀
- 비교가 끝나면 해당 모델을 내림
- 메모리와 속도를 잴 때는 GPU를 쓰는 다른 프로그램을 끄고 실행함. 함께 돌면 값이 달라짐
- 프로세스별 전용·공유 메모리는 Windows 성능 카운터로 읽음. 다른 운영체제에서는 이 칸이 비고 `nvidia-smi` 값만 나옴

## 필요한 모델과 데이터

- Ollama: `gemma4:e4b`, `gemma4:e4b-it-qat`, `gemma3:4b`, `embeddinggemma-2:270m`, `llama-guard3:1b`
- HF: `kakaocorp/kanana-1.5-2.1b-instruct-2505`, `nvidia/llama-nemotron-rerank-1b-v2`, `google/gemma-4-E4B-it-qat-q4_0-gguf`의 `gemma-4-E4B_q4_0-it.gguf`(5154941280바이트)
- 실행 파일: [llama.cpp b13598](https://github.com/ggml-org/llama.cpp/releases/tag/b13598) Windows CUDA 빌드. `ch13_02`는 `llama-cli`, `ch13_03`은 `llama-bench`를 씀
- 데이터: 노트북 안에서 만든 한국어 문항. 공용 `data/`는 쓰지 않음
- 실행 시점에는 인터넷에 접속하지 않음
- 모델을 새로 내려받는 코드는 노트북에 없음
- Kanana 가중치 파일은 4633683424바이트임
- 재순위 모델은 `trust_remote_code=True`와 `local_files_only=True`로 읽음
- AWQ 모델은 이 환경에 없어 실행하지 않음
- llama.cpp나 GGUF가 없으면 그 절만 건너뜀

### 캐시 위치

노트북은 `HF_HUB_CACHE`가 있으면 그 폴더를, 없으면 기본 허브 캐시를 읽음. 캐시 루트를 코드에 적지 않음. 표준 위치와 다른 캐시를 쓸 때는 실행 전에 `HF_HUB_CACHE`를 그 폴더로 정함.

Windows PowerShell 예:

```text
$env:HF_HUB_CACHE = "$HOME\.cache\huggingface\hub"
$env:LLAMA_CPP_DIR = "llama-bench.exe가 있는 폴더"
$env:HF_HUB_OFFLINE = "1"
$env:USE_HUB_KERNELS = "NO"
```

Linux 또는 macOS 예:

```text
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
export LLAMA_CPP_DIR="llama-bench가 있는 폴더"
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=NO
```

`LLAMA_CPP_DIR`는 `llama-cli`와 `llama-bench`가 있는 폴더임. `ch13_02`와 `ch13_03`의 llama.cpp 절은 `LLAMA_CPP_DIR`와 `HF_HUB_CACHE`가 모두 있어야 실행됨.

Kanana는 transformers 설정 검사에 걸릴 수 있음. 노트북이 AutoConfig를 먼저 시도하고, 그 오류일 때만 검사를 우회함.

### 내려받는 절차

실행 시점에는 인터넷에 접속하지 않음. 아래는 실습 전에 외부망 PC에서 한 번 받아 두는 절차임.

Ollama:

```text
ollama pull gemma4:e4b
ollama pull gemma4:e4b-it-qat
ollama pull gemma3:4b
ollama pull embeddinggemma-2:270m
ollama pull llama-guard3:1b
```

Hugging Face:

```text
uv run hf download kakaocorp/kanana-1.5-2.1b-instruct-2505
uv run hf download nvidia/llama-nemotron-rerank-1b-v2
uv run hf download google/gemma-4-E4B-it-qat-q4_0-gguf gemma-4-E4B_q4_0-it.gguf
```

설치된 크기 예: `gemma4:e4b` 6.6GB, `gemma4:e4b-it-qat` 6.1GB, `gemma3:4b` 3.4GB, `embeddinggemma-2:270m` 303MB, `llama-guard3:1b` 1.6GB.

## 실행 시간과 GPU 메모리 사용량

측정 환경: Windows 11, RTX 4060 8GB, Python 3.13. `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준이며 커널 기동을 포함함. GPU 최대 사용량은 실행 중 `nvidia-smi`로 잰 값임.

| 노트북 | 실행 시간 | GPU 최대 사용량 |
|---|---|---|
| `ch13_01_model_selection.ipynb` | 약 11초 | 노트북은 GPU를 쓰지 않음 |
| `ch13_02_vram_kv_cache.ipynb` | 약 177초 | 4442 MiB |
| `ch13_03_quantization.ipynb` | 약 265초 | 4665 MiB |
| `ch13_04_budget_table.ipynb` | 약 443초 | 7914 MiB |

GPU 최대 사용량에는 화면이 쓰는 몫 160~260 MiB쯤이 들어 있음.

저장된 출력 기준 주요 숫자:

- `ch13_01`: 생성 후보 15개, 통과 4, 보류 7, 탈락 4
- `ch13_02`: Kanana는 `head_dim`이 128로 따로 적혀 있어 `hidden/heads`(74.67)로 계산하면 KV가 작게 나옴. Gemma 4는 뒤쪽 18개 층이 KV를 함께 써서 앞쪽 24개 층만 셈. 이렇게 계산한 값은 llama.cpp 로그의 28, 72 MiB와 같음
- `ch13_03`: 초안 모델을 켠 `gemma4:e4b`는 숫자 세기에서 3.03배, 설명글에서 1.68배 빠름. 초안을 끄면 `gemma4:e4b-it-qat`의 0.9배임. `llama-bench` 생성 속도는 GPU 층 0개 19.2, 21개 30.7, 전체 72.1토큰/초임
- `ch13_04`: 생성, 임베딩, 안전 분류까지는 8GB 안에 들어감. 재순위화까지 함께 올리면 세 구성 모두 넘치고 재순위화 시간이 3.25~7.78배로 늘어남. 한국어 문항 30개 정답은 `gemma4:e4b-it-qat` 28, `gemma4:e4b` 29, `gemma3:4b` 28이고 신뢰구간이 모두 겹침
