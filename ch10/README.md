# 10장 파인튜닝

- 먼저 읽을 장: 6장, 9장
- 노트북 범위: `ch10_01` ~ `ch10_05`
- 서비스 폴더: `finetuned_api`
- 실습 환경: GPU 필요(`ch10_03`~`ch10_05`, 없으면 일부만 실행), 의존성 그룹 `base`·`hf`·`finetune`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch10_01_module_class.ipynb` | 모듈과 클래스, 직접 만든 LoRA 층 | 클래스 상속과 `nn.Module`을 확인하고 LoRA 층을 직접 만들어 병합 전후 출력을 비교함 | `{VIDEO_URL_ch10_01}` |
| `ch10_02_data_quality.ipynb` | 파인튜닝 데이터 품질 점검 | 채팅 템플릿, 라벨 마스킹, 중복·길이·라벨 분포와 평가셋 유사도를 점검함 | `{VIDEO_URL_ch10_02}` |
| `ch10_03_qlora_train.ipynb` | QLoRA로 사내 문의 분류 학습 | 4bit NF4와 LoRA로 학습하고 손실, 시간, GPU 메모리를 잼 | `{VIDEO_URL_ch10_03}` |
| `ch10_04_merge_eval.ipynb` | 병합과 학습 전후 평가 | 병합 뒤 필드별 정확도와 신뢰구간을 내고 일반 질문과 4bit 병합을 비교함 | `{VIDEO_URL_ch10_04}` |
| `ch10_05_gguf_ollama.ipynb` | 병합 모델을 Ollama에 올리기 | GGUF로 바꾸고 Q4_K_M으로 양자화해 transformers와 Ollama 응답을 비교함 | `{VIDEO_URL_ch10_05}` |
| `ch10/finetuned_api` | 파인튜닝 모델 서빙 | transformers와 PEFT로 어댑터를 켜고 끄며 채팅 API를 제공함 | `{VIDEO_URL_ch10_finetuned_api}` |

## 파일 목록과 실행 순서

1. `data/README.md` — 다온테크 분류 규칙
2. `data/sft_ko.jsonl`, `data/eval_holdout.jsonl` — 학습 300건, 평가 60건
3. `ch10_01_module_class.ipynb` — 클래스와 직접 만든 LoRA
4. `ch10_02_data_quality.ipynb` — 데이터와 라벨 마스킹 점검
5. `ch10_03_qlora_train.ipynb` — QLoRA 학습, 어댑터는 `output/qlora_adapter`
6. `ch10_04_merge_eval.ipynb` — 병합과 평가, 병합 모델은 `output/merged_bf16`
7. `ch10_05_gguf_ollama.ipynb` — GGUF 변환, 양자화, Ollama 등록과 비교
8. `finetuned_api/` — 서빙 서비스

저장소 루트에서 노트북을 실행함.

```text
uv sync --group base --group hf --group finetune
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- 허브 캐시가 기본 위치가 아니면 `HF_HUB_CACHE`를 그 폴더로 정함
- `ch10_01`과 `ch10_02`는 CPU로 충분함
- `ch10_03`부터는 GPU를 씀. GPU가 없으면 짧은 확인만 하거나 건너뜀
- 평가셋을 하이퍼파라미터 선택에 쓰지 않음
- 검증은 `sft_ko.jsonl`에서 뗀 30건으로 함

미리 정한 학습 값

| 항목 | 값 |
|---|---|
| 방법 | QLoRA, 4bit NF4, compute dtype bf16 |
| rank / alpha | 16 / 32 |
| 학습률 | 2e-4 |
| 에폭 | 2 |
| 배치 / 누적 | 1 / 4 |
| 최대 길이 | 384 |
| 대상 층 | `q_proj`, `k_proj`, `v_proj`, `o_proj` |

개선이 없을 때 조정 범위는 학습률 `1e-4`~`3e-4`, 에폭 `1`~`3`, rank `8`~`32`임. 고를 때는 검증셋만 씀.

서비스는 따로 실행함.

```text
cd ch10/finetuned_api
uv sync
uv run uvicorn app.main:app
```

## 필요한 모델과 데이터

- 모델: `kakaocorp/kanana-1.5-2.1b-instruct-2505`
- 데이터: 이 장에서 만든 다온테크 사내 문의
- 규칙: `data/README.md`
- 실행 시점에는 인터넷에 접속하지 않음
- `trust_remote_code`는 쓰지 않음
- Kanana 설정 검사 오류일 때만 우회함

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
uv run hf download kakaocorp/kanana-1.5-2.1b-instruct-2505
```

캐시 루트를 코드에 적지 않음. 표준 위치와 다르면 `HF_HUB_CACHE`를 정함.

`ch10_05`에는 두 가지가 더 필요함.

- 로컬 Ollama가 켜져 있어야 함
- llama.cpp의 소스 폴더와 실행 파일 폴더. 각각 환경 변수 `LLAMA_CPP_SRC`, `LLAMA_CPP_BIN`에 적음. 저장소는 `ggml-org/llama.cpp`(MIT), 이 장은 b13598로 확인함

Ollama 0.40.25는 이 컴퓨터에서 safetensors 폴더를 바로 가져오지 못했음. 그래서 llama.cpp로 GGUF를 만든 뒤 가져옴. 만든 모델 이름은 `book-ch10-`으로 시작하고, 노트북 끝에서 지움.

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base --group hf --group finetune`
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준, 커널 기동 포함

| 노트북 | 실행 시간 | GPU 메모리 |
|---|---|---|
| `ch10_01_module_class.ipynb` | 약 36초 | CPU |
| `ch10_02_data_quality.ipynb` | 약 55초 | CPU |
| `ch10_03_qlora_train.ipynb` | 약 640초 | 본학습 최대 2437.2 MiB |
| `ch10_04_merge_eval.ipynb` | 약 832초 | 최대 4144.0 MiB |
| `ch10_05_gguf_ollama.ipynb` | 약 220초 | 최대 4053.9 MiB(transformers) |

학습 시도 기록

| 시도 | 시드 | 학습률 | 에폭 | rank | 검증 손실 | 평가 전체일치 | 메모 |
|---|---|---|---|---|---|---|---|
| 1 | 42 | 2e-4 | 2 | 16 | 0.0332 → 0.0164 | SFT 45/60 | 기본 설정. 베이스 지시만 0/60, 베이스 규칙 15/60 |

- 학습 손실은 2.1533에서 0.0137로 줄었음. 본학습 시간 216.2초
- 평가 전체일치 95% 구간: 베이스 지시만 0.00~0.00, 베이스 규칙 0.15~0.367, SFT 0.65~0.85
- SFT 필드 정확도: 담당부서 0.833, 긴급도 0.983, 처리기한 0.867
- SFT가 규칙 프롬프트보다 높음
- 4bit 모델에 어댑터를 붙인 채로 쓰면 48/60이고, 60개 가운데 55개가 bf16 병합과 같은 답임
- 4bit 모델에 어댑터를 병합하면 0/60으로 베이스와 같아짐. LoRA가 바꾼 양이 4bit 눈금보다 훨씬 작아, 다시 양자화할 때 반올림으로 대부분 사라짐(남은 비율의 중앙값 약 4%). 그래서 bf16으로 병합한 뒤 양자화함
- Ollama로 옮긴 결과

| 방법 | 전체일치 | 파일 크기 | 문항당 시간(중앙값) |
|---|---|---|---|
| transformers bf16 | 45/60 | 4174.0MB | 1.044초 |
| Ollama bf16 GGUF | 45/60 | 4182.1MB | 0.673초 |
| Ollama Q4_K_M GGUF | 46/60 | 1393.5MB | 0.288초 |

- 45개와 46개의 차이는 한 문항이라 양자화가 더 낫다는 뜻이 아님
- 일반 질문 10개에서 SFT 답에 `담당부서` 문자열은 0건
- 평가-학습 문자 5-gram 최대 유사도 0.3448, 같은 문장 0건
