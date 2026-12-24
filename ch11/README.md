# 11장 평가

- 먼저 읽을 장: 1장, 7장, 9장
- 노트북 범위: ch11_01 ~ ch11_04
- 서비스 폴더: 없음
- 실습 환경: GPU 권장, 의존성 그룹 base. GPU가 없으면 Ollama가 CPU로 생성함

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| ch11_01_golden_set.ipynb | 골든셋 만들기 | 사내 규정 문항을 만들고 중복·빈 값·유형 분포를 검사함 | {VIDEO_URL_ch11_01} |
| ch11_02_metrics_regression.ipynb | 지표와 회귀 검사 | 채점 지표와 부트스트랩 구간, 회귀 검사를 직접 구현함 | {VIDEO_URL_ch11_02} |
| ch11_03_llm_judge.ipynb | 판정기 검증 | 순서 편향과 예시 라벨 대비 정밀도·재현율·kappa를 계산함 | {VIDEO_URL_ch11_03} |
| ch11_04_korean_benchmark.ipynb | 한국어 벤치마크 | 네 벤치마크 표본을 생성형으로 채점하고 구간과 보기 순서를 봄 | {VIDEO_URL_ch11_04} |

## 파일 목록과 실행 순서

1. `ch11_01_golden_set.ipynb` — 문항 30개를 `data/golden_set.jsonl`에 저장하고 검사함
2. `ch11_02_metrics_regression.ipynb` — 답 형식이 같은 프롬프트 두 가지로 답을 저장한 뒤 기본 채점과 내용 채점을 나란히 봄
3. `ch11_03_llm_judge.ipynb` — 규정 문맥을 넣고 답 쌍 20개를 순서를 바꿔 판정함
4. `ch11_04_korean_benchmark.ipynb` — 한국어 벤치마크 네 가지를 표본으로 생성형 채점함

저장소 루트에서 아래를 실행함.

```
uv sync --group base
uv run jupyter lab
```

각 노트북은 Restart & Run All로 위에서부터 실행함. `ch11_02`, `ch11_03`, `ch11_04`는 Ollama가 켜져 있어야 함. `ch11_04`는 실행 전에 `BENCH_DATA_DIR`을 지정함.

필드 대응: `scoring_method`는 채점 방식, `qtype`은 유형임.

## 필요한 모델과 데이터

- `ch11_01`: 노트북 안에 직접 작성한 한빛테크 규정 문항. 실행하면 `data/golden_set.jsonl`을 만듦
- `ch11_02`, `ch11_03`: Ollama `gemma4:e4b-it-qat`
- `ch11_04`: Ollama `gemma4:e4b-it-qat`, `gemma3:4b`
- 호출은 `http://127.0.0.1:11434/api/chat` 이고 temperature 0, seed 42임
- `ch11_02`, `ch11_03`의 `num_ctx`는 2048, `keep_alive`는 `5m`임
- `ch11_04`의 `num_ctx`는 4096임. 묶음 안에서는 `keep_alive` `5m`이고, 모델이 끝나면 `keep_alive` 0으로 내림
- 내려받기 절차(폐쇄망에 넣기 전, 인터넷이 되는 준비 PC에서 수행)
  1. Ollama를 설치함
  2. `ollama pull gemma4:e4b-it-qat`
  3. `ollama pull gemma3:4b`
  4. 모델 파일을 실행 PC의 Ollama 저장소로 옮기거나, 같은 이름으로 다시 등록함
  5. 아래 저장소를 해당 판본으로 받음
     - `HAERAE-HUB/KMMLU` 판본 `d61b3f19e552c576bf5960dd24289763edc36a88`
     - `HAERAE-HUB/HAE_RAE_BENCH_1.0` 판본 `d5082e9b46bdd7012471d60ee1851e734606af72`
     - `EunsuKim/CLIcK` 판본 `d61627859645b5e6edc03fd9f835735d8226fa4e`
     - `skt/kobest_v1` 판본 `a5ea15e3ac77ed694b79f6204eb31889a2ba989f`
  6. 받은 폴더 이름을 각각 `HAERAE-HUB__KMMLU`, `HAERAE-HUB__HAE_RAE_BENCH_1.0`, `EunsuKim__CLIcK`, `skt__kobest_v1`로 두고, 파일별 SHA-256이 적힌 `manifest.json`과 함께 한 폴더에 모음
  7. 그 폴더를 실행 PC로 옮긴 뒤 환경 변수 `BENCH_DATA_DIR`에 그 폴더를 지정함
- 실행 시점에는 외부 인터넷에 접속하지 않음
- `ch11_02`, `ch11_03` 노트북은 모델을 내리지 않음. 다 쓴 뒤 내리려면 `ollama stop gemma4:e4b-it-qat`를 실행함
- `ch11_04`는 모델을 묶음이 끝날 때 내림
- `ch11_03` 라벨은 책 저자가 붙인 예시 라벨임
- KMMLU 라이선스는 CC BY-ND 4.0, KoBEST는 CC BY-SA 4.0임. HAE-RAE 1.0과 CLIcK 카드에는 라이선스 표기가 없음
- `ch11_04`는 문항 원문, 보기, 정답을 출력하지 않음. 저장 결과는 문항 번호, 고른 번호, 정답 여부만 둠
- HAE-RAE 독해(RC)는 저작권 문제로 공식 하니스에서 빠져 있어 평가에 쓰지 않음
- 멈춘 곳에서 이어 가려면 `BENCH_RESUME=1`을 지정함. 기본 실행은 이전 `output/bench_*.jsonl`을 지우고 처음부터 잼

## 채점과 회귀 검사

- `ch11_02`는 기본 채점과 내용 채점을 나란히 봄
- 다시 채점한 값: A primary 0.717, B primary 0.483, A content 1.0, B content 1.0
- primary B-A 평균 차이 -0.233, 95% 구간 (-0.4, -0.1)
- content B-A 평균 차이 0.0, 95% 구간 (0.0, 0.0)
- 기본 채점 차이는 있고 내용 채점 차이는 없음. 프롬프트 차이보다 채점기 차이로 봄
- 내용 채점이 둘 다 만점임. 문항이 쉬워 내용 차이를 가려내지 못함
- 회귀 기준 파일은 없을 때만 저장함. 통과해도 기준을 자동으로 바꾸지 않음
- 기준을 올리는 일은 사람이 따로 함

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, Python 3.13, RTX 4060 8GB
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준. 시간은 커널 기동을 포함함
- GPU가 없으면 노트북이 `num_gpu` 0으로 CPU 생성을 요청함
- ch11_01: GPU 경로 약 19초, 이 노트북은 모델을 올리지 않음. CPU 전용 경로도 모델이 없어 같음
- ch11_02 GPU: 약 38초, 실행 중 GPU 최대 4759 MiB
- ch11_02 CPU: 약 72초, `ollama ps`에서 `gemma4:e4b-it-qat`가 100% CPU로 표시됨
- ch11_03 GPU: 약 32초, 실행 중 GPU 최대 4235 MiB
- ch11_03 CPU: 약 83초, `ollama ps`에서 100% CPU로 표시됨
- GPU 측정 때 모델이 이미 GPU에 올라 있을 수 있고, 노트북이 끝난 뒤에도 `keep_alive` 5m 동안 남아 있음
- CPU 측정 때도 다른 배치 모델이 GPU에 남아 있을 수 있음. 이 장 모델은 CPU로만 생성함
- ch11_04 GPU: 약 448초, 실행 중 GPU 최대 4303 MiB. 두 모델 평가 336.1초, 보기 순서 실험 80.2초
- ch11_04 CPU: 전체 노트북은 다시 돌리지 않음. `OLLAMA_NUM_GPU=0`으로 앞 문항을 재니 문항당 중앙값 gemma4 약 1.4초, gemma3 약 1.7초임

## 한국어 벤치마크 표본 결과

- 생성형 0-shot 채점임. 공식 하니스나 논문의 로그우도 점수와 바로 견주지 않음
- 표본: KMMLU 90, HAE-RAE 110(RC 제외), CLIcK 199, KoBEST boolq+copa 90
- gemma4:e4b-it-qat 정확도: KMMLU 0.556(매크로 0.556, 마이크로 0.556), HAE-RAE 0.645, CLIcK 0.678, KoBEST 0.922
- gemma3:4b 정확도: KMMLU 0.522(매크로 0.522, 마이크로 0.522), HAE-RAE 0.491, CLIcK 0.593, KoBEST 0.833
- 윌슨 95% 구간: gemma4 KMMLU (0.453, 0.654), HAE-RAE (0.553, 0.729), CLIcK (0.611, 0.739), KoBEST (0.848, 0.962)
- 윌슨 95% 구간: gemma3 KMMLU (0.420, 0.622), HAE-RAE (0.399, 0.583), CLIcK (0.524, 0.659), KoBEST (0.743, 0.896)
- 찍었을 때 기대값: KMMLU 0.250, HAE-RAE 0.200, CLIcK 0.244, KoBEST 0.500
- gemma3 - gemma4 짝지은 부트스트랩 차이: KMMLU -0.033 구간 (-0.133, 0.067)이라 우열을 말하지 않음. HAE-RAE -0.155 구간 (-0.255, -0.045), CLIcK -0.085 구간 (-0.156, -0.01), KoBEST -0.089 구간 (-0.167, -0.011)
- HAE-RAE 보기 순서를 뒤집으면 정확도는 같고, 답이 바뀐 비율은 gemma4 0.373, gemma3 0.5임. 정확도가 같은 것은 맞게 바뀐 수와 틀리게 바뀐 수가 우연히 같았기 때문임
- 형식 오류 0, 문맥 초과 0
- 사내 업무 성능은 11.1 골든셋으로 따로 재야 함
