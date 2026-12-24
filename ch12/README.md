# 12장 휴먼 피드백과 선호 학습

- 먼저 읽을 장: 9장, 10장, 11장
- 노트북 범위: `ch12_01` ~ `ch12_06`
- 서비스 폴더: `feedback_api`
- 실습 환경: GPU 필요, 의존성 그룹 `base`, `hf`, `finetune`, `service`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch12_01_reward_model_class.ipynb` | 보상 모델 클래스 | 언어모델 몸통과 스칼라 헤드로 쌍 비교 점수를 학습함 | `{VIDEO_URL_ch12_01}` |
| `ch12_02_sft_baseline.ipynb` | SFT 기준선 | QLoRA SFT 뒤 베이스와 SFT의 규칙 점수를 기록함 | `{VIDEO_URL_ch12_02}` |
| `ch12_03_collect_preferences.ipynb` | 선호 수집 | 비교 API로 응답 쌍을 저장하고 품질을 점검함 | `{VIDEO_URL_ch12_03}` |
| `ch12_04_dpo_train.ipynb` | DPO 학습 | SFT 어댑터에서 DPO를 이어 하고 참조 모델 동작을 확인함 | `{VIDEO_URL_ch12_04}` |
| `ch12_05_kto_option.ipynb` | KTO 선택 학습 | 쌍을 단일 피드백으로 나눠 KTO를 돌리고 8GB 길이를 실측함 | `{VIDEO_URL_ch12_05}` |
| `ch12_06_before_after_eval.ipynb` | 전후 평가 | 네 모델의 규칙 점수, 승률 구간, 부작용을 비교함 | `{VIDEO_URL_ch12_06}` |
| `ch12/feedback_api` | 피드백 API | 4bit SFT 서빙, 비교 저장, 어댑터 교체를 다룸 | `{VIDEO_URL_ch12_feedback_api}` |

## 파일 목록과 실행 순서

데이터는 저장소에 들어 있으므로 노트북을 번호 순서대로 실행하면 됨.

1. `ch12_01_reward_model_class.ipynb` — 쌍 비교 점수를 배우는 작은 보상 모델
2. `ch12_02_sft_baseline.ipynb` — `output/sft` 어댑터를 저장함
3. `ch12_03_collect_preferences.ipynb` — `feedback_api`를 띄워 비교 흐름을 확인함
4. `ch12_04_dpo_train.ipynb` — 검증셋으로 설정을 고르고 `output/dpo`를 저장함
5. `ch12_05_kto_option.ipynb` — `output/kto`를 저장함
6. `ch12_06_before_after_eval.ipynb` — 전후를 한 번에 비교함
7. `feedback_api/` — 서비스 실행과 시험

데이터를 다시 만들 때만 쓰는 파일은 `data/build_dataset.py`(문항)와 `data/make_rule_preferences.py`(선호 쌍)임. 선호 쌍은 2번을 끝낸 뒤에 만들 수 있음.

저장소 루트에서 설치함.

```text
uv sync --group base --group hf --group finetune --group service
```

노트북은 `ch12` 폴더에서 실행함.

```text
cd ch12
uv run --no-sync jupyter lab
```

규칙 쌍을 다시 만들 때:

```text
cd ch12
uv run --no-sync python data/make_rule_preferences.py
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- 캐시 위치는 환경 변수 `HF_HUB_CACHE`로 지정함. 노트북과 서비스 코드에 개인 경로를 넣지 않음
- GPU가 없으면 01은 CPU로 짧은 학습을 하고, 02·04·05는 2스텝만 확인함. 03은 가짜 엔진으로 흐름만 봄
- 서비스는 따로 실행함

```text
cd ch12/feedback_api
uv sync
uv run uvicorn app.main:app
```

## 필요한 모델과 데이터

- 주 모델: `kakaocorp/kanana-1.5-2.1b-instruct-2505`
- 보상 모델 몸통: `unsloth/gemma-3-270m-it`
- 보조 판정: Ollama `gemma4:e4b-it-qat`
- 데이터: `ch12/data/`의 직접 작성 문항. 기준은 `data/README.md`에 있음
- 실행 시점에는 인터넷에 접속하지 않음
- Kanana는 `local_files_only=True`로 읽음. transformers 설정 검사 오류일 때만 우회함
- 오프라인에서는 `USE_HUB_KERNELS=NO`가 필요함

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
uv run hf download kakaocorp/kanana-1.5-2.1b-instruct-2505
uv run hf download unsloth/gemma-3-270m-it
ollama pull gemma4:e4b-it-qat
```

받은 캐시 폴더를 `HF_HUB_CACHE`에 넣음.

## 좋은 답의 기준

- 근거 문단의 규정 번호를 붙임
- 문단에 답이 없으면 없다고 말함
- 두 문장 이내
- 문항과 채점은 DPO와 KTO를 돌리기 전에 고정함. 고친 과정은 `data/README.md`에 적음

## 선호 데이터

- `preference_seed.jsonl`의 `source`는 `seed`임
- 규칙으로 고른 쌍은 `data/preference_rule.jsonl`의 `source=rule`. 144쌍이고, 답이 있는 질문과 없는 질문이 72쌍씩임
- 독자가 누른 쌍은 `source=human`
- 저장본에는 `human`이 없음
- 규칙 쌍은 학습 문단만 씀. 평가 문단은 쓰지 않음

## 하이퍼파라미터

평가셋으로 고르지 않음. DPO 후보는 결과를 보기 전에 적었고 검증 134문항으로 골랐음.

| 단계 | 값 |
|---|---|
| SFT | 학습률 2e-4, 1에폭, LoRA r=16, 최대 길이 384 |
| DPO | 아래 후보에서 고른 학습률 5e-6, 1에폭, beta 0.1. 배치 4쌍 |
| KTO | DPO가 고른 학습률과 에폭을 그대로 씀. beta 0.1, 배치 4, 최대 길이 384 |

| 학습률 | 에폭 | beta | 시드 | 검증 전체 | 없는 답을 없다고 함 | 있는 답을 없다고 함 |
|---|---|---|---|---|---|---|
| SFT(학습 전) | | | | 0.881 | 0.769 | 0.012 |
| **5e-6** | 1 | 0.1 | 42 | **0.910** | 0.865 | 0.024 |
| 2e-5 | 1 | 0.1 | 42 | 0.851 | 1.000 | 0.220 |
| 5e-5 | 1 | 0.1 | 42 | 0.664 | 1.000 | 0.537 |
| 5e-5 | 2 | 0.1 | 42 | 0.358 | 1.000 | 0.561 |
| 5e-5 | 1 | 0.3 | 42 | 0.910 | 1.000 | 0.134 |
| 5e-6 | 1 | 0.1 | 43 | 0.910 | 0.865 | 0.024 |
| 5e-6 | 1 | 0.1 | 44 | 0.910 | 0.865 | 0.024 |

점수가 같으면 학습률이 작은 쪽을 고르기로 미리 정했음. 학습률을 올리면 답이 있는데도 없다고 하는 일이 크게 늘어남.

## 결과

세 조건(규정 번호, 두 문장 이내, 내용)을 모두 만족한 비율임.

| 모델 | 본 평가 180문항 | 어려운 평가 150문항 | 어려운 평가에서 없는 답을 없다고 함 |
|---|---|---|---|
| 베이스 | 0.400 | 0.440 | 0.683 |
| SFT | 0.989 | 0.880 | 0.750 |
| DPO | 0.978 | 0.900 | 0.800 |
| KTO | 0.972 | 0.933 | 0.900 |

- SFT는 두 평가 모두에서 베이스보다 뚜렷하게 좋아짐
- 본 평가는 SFT가 이미 만점에 가까워 그 뒤의 차이를 가릴 수 없음
- 어려운 평가에서 DPO는 3문항을 고쳤지만 구간이 0.500~0.523이라 개선이라고 말할 수 없음
- 어려운 평가에서 KTO는 SFT를 9번 이기고 1번 짐. 승률 0.527, 구간 0.510~0.547로 개선임. 좋아진 곳은 대부분 없는 답을 지어내던 문항임(15개에서 6개로 줄어듦)
- 두 방법 모두 있는 답을 없다고 한 문항이 1~2개 생김
- KTO와 DPO의 차이는 확인하지 못함. KTO가 더 좋은 방법이라는 뜻이 아님
- 여러 비교를 함께 했으므로 구간이 0.5를 조금 넘은 결과는 조심해서 읽음. 다른 데이터와 모델에서는 달라질 수 있음
- DPO는 시드 셋으로 학습해 비슷한 점수를 얻음(어려운 평가 0.900, 0.893, 0.900). KTO는 시드 하나로만 학습했으므로 반복되는지는 확인하지 못함

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준
- 최대 메모리는 노트북이 출력한 값임

| 노트북 | 실행 시간 | GPU 메모리 |
|---|---|---|
| `ch12_01_reward_model_class.ipynb` | 약 40초 | 6451 MiB |
| `ch12_02_sft_baseline.ipynb` | 약 203초 | 6048 MiB |
| `ch12_03_collect_preferences.ipynb` | 약 92초 | 모델은 서비스 쪽에서 씀 |
| `ch12_04_dpo_train.ipynb` | 약 821초 | 7114 MiB |
| `ch12_05_kto_option.ipynb` | 약 481초 | 4276 MiB |
| `ch12_06_before_after_eval.ipynb` | 약 256초 | 2511 MiB |
