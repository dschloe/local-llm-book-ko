# 14장 추론 서빙과 API

- 먼저 읽을 장: 0장, 1장, 5장
- 노트북 범위: `ch14_01` ~ `ch14_03`
- 서비스 폴더: `chat_api`
- 실습 환경: GPU 권장(없으면 llama.cpp와 Ollama가 CPU로 실행), 의존성 그룹 `base`와 `service`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch14_01_ollama_api.ipynb` | Ollama API와 OpenAI 호환 호출 | 기본 API와 `/v1`을 비교하고 스트리밍, 토큰 수, `keep_alive`, `num_ctx`를 읽음 | `{VIDEO_URL_ch14_01}` |
| `ch14_02_llamacpp_server.ipynb` | llama.cpp 서버 | 압축과 exe·dll 해시를 확인하고 서버를 띄운 뒤 OpenAI 호환 호출, API 키, 엔진 교체, 층 수와 Ollama 비교를 함 | `{VIDEO_URL_ch14_02}` |
| `ch14_03_latency_throughput.ipynb` | 지연과 처리량 측정 | chat_api로 첫 토큰 시간, 토큰당 시간, 동시 요청 처리량과 p50·p95를 잼 | `{VIDEO_URL_ch14_03}` |
| `ch14/chat_api` | 채팅 API 서비스 | OpenAI 호환 앞단에서 스트리밍, 구조화 출력, 캐시, 제한을 다룸 | `{VIDEO_URL_ch14_chat_api}` |

## 파일 목록과 실행 순서

1. `ch14_01_ollama_api.ipynb` — 기본 API, `/v1`, 스트리밍, 사용량, `keep_alive`, `num_ctx`
2. `ch14_02_llamacpp_server.ipynb` — llama.cpp 서버, 슬롯 문맥, `/v1` 호출, API 키, chat_api 엔진 교체, 층 수와 Ollama 비교
   - 해시 목록: `ch14/llama_cpp_b13598_sha256.txt`
3. `chat_api/` — FastAPI 서비스와 가짜 업스트림 시험
4. `ch14_03_latency_throughput.ipynb` — 서비스를 빈 포트에 띄워 지연과 처리량을 잼

저장소 루트에서 노트북을 실행함.

```text
uv sync --group base --group service
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- VS Code에서는 `.venv`의 Python 3.13을 커널로 고름
- 로컬 Ollama가 `http://127.0.0.1:11434`에서 켜져 있어야 함
- GPU가 없으면 Ollama와 llama.cpp가 CPU로 실행함. 측정값은 GPU 실행과 다름
- 문맥 창 크기는 Ollama 서버 설정이나 Modelfile로 정함. OpenAI 호환 `/v1`은 `options.num_ctx`를 받지 않음
- `ch14_02`는 환경 변수 `LLAMA_CPP_DIR`, `LLAMA_MODEL_PATH`가 필요함. 없으면 노트북이 무엇을 정해야 하는지 알리고 멈춤

서비스는 따로 실행함.

```text
cd ch14/chat_api
uv sync
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- 예시 요청은 `chat_api/README.md`에 있음
- 시험은 `uv run pytest -q`로 모델 없이 통과해야 함

## 필요한 모델과 데이터

- 모델: Ollama `gemma4:e4b-it-qat`
- `ch14_02` 모델: `gemma-4-E4B_q4_0-it.gguf`
- `ch14_02` 실행 파일: llama.cpp b13598 Windows CUDA 12.4의 `llama-server.exe`와 함께 있는 exe·dll
- `ch14_02` 해시 목록: `ch14/llama_cpp_b13598_sha256.txt`
- 데이터: 노트북 안에서 만든 짧은 한국어 문장
- 실행 시점에는 인터넷에 접속하지 않음
- 모델을 새로 내려받는 코드는 노트북에 없음
- 호출은 temperature 0, seed 42를 씀
- `ch14_01`의 기본 API는 `num_ctx` 2048을 넣음. `/v1`과 서비스는 창 크기를 요청에 넣지 않음
- `ch14_01`과 `ch14_03`은 모델을 내리지 않음. 다른 실습과 GPU를 같이 쓰기 때문임
- `ch14_02`는 두 엔진을 동시에 올리지 않음. llama.cpp를 띄우기 전에 Ollama 모델을 내리고 `/api/ps`에서 사라진 뒤 GPU를 재며, 비교가 끝나면 다시 내림
- `ch14_02`의 llama.cpp 서버는 `keep_alive`를 오류 없이 무시함. 모델은 서버가 켜져 있는 동안 유지됨

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

Ollama:

```text
ollama pull gemma4:e4b-it-qat
```

llama.cpp 실행 파일은 [llama.cpp b13598](https://github.com/ggml-org/llama.cpp/releases/tag/b13598)에서 받음. Windows CUDA 12.4는 아래 두 압축이 필요함.

| 파일 | 크기(바이트) | SHA-256 |
|---|---|---|
| `llama-b13598-bin-win-cuda-12.4-x64.zip` | 407689599 | `f265868822d2ca3159245a1325a105f0eef4117c21f041e79ceb630c039df160` |
| `cudart-llama-bin-win-cuda-12.4-x64.zip` | 391443627 | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` |

- 받은 뒤 압축을 풀기 전에 두 압축 파일의 크기와 SHA-256이 위 표와 같은지 확인함
- 확인이 끝나면 두 압축을 같은 `bin` 폴더에 품
- `llama-server.exe`는 10,240바이트짜리 시작 파일이고 실제 코드는 `llama-server-impl.dll`, `llama.dll`, `ggml-cuda.dll` 등에 있음
- 노트북은 `ch14/llama_cpp_b13598_sha256.txt`와 폴더 안 exe·dll 전체를 비교함
- 빠진 파일, 해시가 다른 파일, 목록에 없는 exe·dll이 있으면 알리고 멈춤

모델은 [Gemma 4 E4B QAT GGUF](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf)에서 `gemma-4-E4B_q4_0-it.gguf`를 받음.

| 파일 | 크기(바이트) | SHA-256 |
|---|---|---|
| `gemma-4-E4B_q4_0-it.gguf` | 5154941280 | `676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee` |

환경 변수는 아래처럼 정함. 값은 각자 PC의 실제 폴더와 파일임.

```text
LLAMA_CPP_DIR=<llama-server.exe가 있는 폴더>
LLAMA_MODEL_PATH=<gemma-4-E4B_q4_0-it.gguf 파일>
```

노트북과 서비스는 이미 설치된 로컬 모델만 호출함. 서버를 띄울 때 `-hf`처럼 인터넷에서 모델을 찾는 옵션은 쓰지 않음.

모델을 내리려면 다음을 실행함.

```text
ollama stop gemma4:e4b-it-qat
```

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base --group service`
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준, 커널 기동 포함
- 측정 때 다른 작업이 GPU를 함께 씀. 값은 그때의 참고값임

| 노트북 | 실행 시간 | GPU 메모리 |
|---|---|---|
| `ch14_01_ollama_api.ipynb` | 약 38초 | `/api/ps` 기준 `gemma4:e4b-it-qat` VRAM 약 2.9GB |
| `ch14_02_llamacpp_server.ipynb` | 약 143초 | 슬롯 1은 직전 133 MiB에서 3113 MiB로 2980 MiB 늘어남. 슬롯 4는 3016 MiB 늘어남. 층 수 비교 때 all 2980, 21층 1756, 0층 208 MiB가 늘어남 |
| `ch14_03_latency_throughput.ipynb` | 약 52초 | 예열 뒤 측정. 같은 모델이 이미 올라가 있으면 추가 적재가 작음 |

- `ch14_01`에서 기본 API `num_ctx` 2048 직후 `context_length`는 2048, `/v1` 직후는 4096이었음. `/api/ps`에는 `load_duration`이 없었음
- `/v1`은 `num_ctx`를 받지 않아 서버 기본 창으로 모델이 다시 올라갔음. 창이 바뀔 때 스트리밍 첫 토큰이 수 초로 늦었음
- `ch14_03` 스트리밍 표본은 문항 20개, 동시 1·2·4 표본은 각각 20개임
- `stream_options.include_usage`로 같은 스트리밍 요청의 출력 토큰 수를 읽었음
- 동시 1·2·4 처리량은 각각 2.136, 2.347, 2.788 req/s였고 p50·p95는 커졌음
- `ch14_02`에서 `-c 2048 -np 1`일 때 슬롯 `n_ctx`는 2048이었고, `-np 4`일 때는 슬롯마다 512였음
- GPU는 서버를 띄우기 직전 값과 늘어난 양을 함께 잼. 슬롯 1은 직전 133 MiB, 이후 3113 MiB, 늘어난 양 2980 MiB였고 8GB 안에 들어갔음
- 슬롯 4는 직전 133 MiB, 이후 3149 MiB, 늘어난 양 3016 MiB였음
- 층 수 비교 늘어난 GPU는 all 2980, 21층 1756, 0층 208 MiB였고 토큰당 시간 중앙값은 all 0.0143초, 21층 0.0468초, 0층 0.0704초였음
- `--api-key`를 켠 서버에서 키 없음 401, 틀린 키 401, 맞는 키 200이었음
- llama.cpp는 `keep_alive`를 오류 없이 무시함. 모델은 서버가 켜져 있는 동안 유지됨
- Ollama와 llama.cpp 양자화 표시는 둘 다 Q4_0이었음. 텍스트 GGUF 크기와 해시는 달랐음. llama.cpp는 5154941280바이트와 `676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee`, Ollama 텍스트 가중치는 5154939136바이트와 `e8b6a059ba86947a44ace84d6e5679795bc41862c25c30513142588f0e9dba1d`였음
- 같은 문항 3개의 토큰당 시간 중앙값은 llama.cpp 0.0145, 0.0147, 0.0146초, Ollama 0.0144, 0.0143, 0.0144초였음. 비교 때 GPU는 llama.cpp 2980 MiB, Ollama 4092 MiB가 늘어남. Ollama 모델에는 이미지 입력용 가중치(약 946MiB)가 함께 있고 llama.cpp는 이것을 빼고 띄웠으므로 메모리 차이를 엔진의 차이로 보지 않음. 표본이 작아 어느 쪽이 빠르다고 보지 않음
- GPU를 나눠 쓰므로 숫자를 일반 성능으로 보지 않음
