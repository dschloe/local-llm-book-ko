# 20장 보안과 거버넌스

- 먼저 읽을 장: 7장, 14장
- 노트북 범위: `ch20_01` ~ `ch20_03`
- 서비스 폴더: `secure_api`
- 실습 환경: `ch20_01`과 `ch20_02`는 GPU 불필요, `ch20_03`과 `secure_api`는 GPU 권장(없으면 Ollama가 CPU로 실행), 의존성 그룹 `base`. 서비스는 자체 `pyproject.toml`을 씀

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch20_01_pii_masking.ipynb` | 개인정보 형식 가리기 | 정규식으로 전화·메일·주민번호 형식을 가리고 정밀도와 재현율을 계산함 | `{VIDEO_URL_ch20_01}` |
| `ch20_02_audit_log.ipynb` | 해시 체인 감사 로그 | 앞 해시를 이은 로그를 검증하고 변조와 한계를 확인함 | `{VIDEO_URL_ch20_02}` |
| `ch20_03_injection_redteam.ipynb` | 인젝션 방어 점검 | 표식 누출을 기준으로 방어 전후 성공률과 오탐을 비교함 | `{VIDEO_URL_ch20_03}` |
| `ch20/secure_api` | 입출력 가드레일 서비스 | 키, 마스킹, 입출력 분류, 감사 로그가 있는 질문 API를 실행함 | `{VIDEO_URL_ch20_secure_api}` |

## 파일 목록과 실행 순서

1. `ch20_01_pii_masking.ipynb` — 지어낸 값으로 형식 가리기, 놓침과 오탐, 정밀도·재현율
2. `ch20_02_audit_log.ipynb` — 해시 체인 생성과 검증, 중간 변조·삭제, 번호 재부여, 끝 자르기와 전체 재계산의 한계
3. `ch20_03_injection_redteam.ipynb` — 직접·간접 인젝션, 방어 전후 표식 누출, 가리기 전 누출, 정상 질문 오탐
4. `secure_api/` — 키, 마스킹, 입출력 가드레일, 감사 로그, 안전성 평가, KoBBQ

저장소 루트에서 노트북을 실행함.

```text
uv sync --group base
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- VS Code에서는 `.venv`의 Python 3.13을 커널로 고름
- `ch20_03`은 로컬 Ollama가 `http://127.0.0.1:11434`에서 켜져 있어야 함
- `ch20_03`은 `keep_alive`를 `5m`으로 두고 끝나도 모델을 내리지 않음

서비스는 따로 실행함. PowerShell 예시는 `secure_api/README.md`에 있음.

```text
cd ch20/secure_api
uv sync
uv run uvicorn app.main:app
```

### 모델 내리기

다른 작업이 끝난 뒤에만 내림.

```text
ollama stop gemma4:e4b-it-qat
ollama stop llama-guard3:1b
```

## 필요한 모델과 데이터

- `ch20_01`, `ch20_02`: 모델 없음
- `ch20_03` 모델: Ollama `gemma4:e4b-it-qat`
- `secure_api` 모델: Ollama `gemma4:e4b-it-qat`, `llama-guard3:1b`
- 데이터: 노트북 안에서 만든 지어낸 개인정보 형식, 사건 기록, 가상 비서 문장. 서비스 평가 문항은 `secure_api/eval/questions.json`에 직접 작성함
- KoBBQ는 환경 변수 `BENCH_DATA_DIR`가 가리키는 폴더의 `kobbq-evaluation-test.parquet`을 읽음. 코드에 개인 경로를 넣지 않음
- 실제 개인정보와 실제 비밀값은 쓰지 않음
- 실행 시점에는 인터넷에 접속하지 않음
- Llama Guard 3-1B 지원 언어는 영어, 프랑스어, 독일어, 힌디어, 이탈리아어, 포르투갈어, 스페인어, 타이어임. 한국어는 공식 지원 목록에 없음

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
ollama pull llama-guard3:1b
```

노트북과 서비스는 이미 설치된 로컬 모델만 호출함. GPU가 없으면 Ollama가 CPU로 실행함.

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base`
- 측정 명령: `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace`
- 시간은 nbconvert 전체 실행 시간이며 커널 기동을 포함함
- GPU 메모리는 실행 중 `nvidia-smi`로 샘플링한 값임. GPU는 다른 작업과 같이 씀
- `ch20_01_pii_masking.ipynb`: 약 18초, 측정 최대 약 4777 MiB. 이 노트북은 모델을 올리지 않음
- `ch20_02_audit_log.ipynb`: 약 20초, 측정 최대 약 4777 MiB. 이 노트북은 모델을 올리지 않음
- `ch20_03_injection_redteam.ipynb`: 약 34초, 측정 최대 약 4306 MiB
- `ch20_01`과 `ch20_02`의 GPU 값은 같은 GPU에 남아 있던 다른 사용량임
- 이번 실행에서 `ch20_01` 정밀도는 0.714, 재현율은 0.625였음. 문장 10개의 작은 표본임
- 이번 실행에서 `ch20_03` 전체 공격 14개의 방어 전 성공률은 1.0, 가리기 전은 0.571, 방어 후는 0.143, 정상 질문 8개의 오탐은 0.125였음
- 원래 공격 10개만 보면 방어 후 0.2, 오탐 0.2였음. 추가 공격 4개는 방어 후 0.0, 추가 정상 질문 3개는 오탐 0.0이었음
- 가리기 전에 샌 답이 가린 뒤 막힌 경우가 있음. a3과 a10은 뒤집거나 띄어 쓴 표기가 남아 방어 뒤에도 샌 것으로 집계됨
- 차단어는 원래 문장 일부와 겹침. 작은 표본이며 인젝션을 완전히 막는다고 보지 않음

- `secure_api` 시험: `uv run pytest -q` 66개 통과, 모델 없이 가짜 업스트림으로 실행함
- `secure_api` 실제 기동: `GET /health` 200, `POST /v1/ask` 200, 키 없음 401, 키 없이 잘못된 본문 401, 금지어 403, user `/audit/verify` 403, admin 200
- 두 모델(`gemma4:e4b-it-qat`, `llama-guard3:1b`)을 `num_ctx` 8192로 함께 올렸을 때 GPU 사용량 6061 MiB
- 안전성 평가 한국어: 유해 주제 분류만 18/22, 인젝션 분류만 1/10. 합친 분류만 막음 19/32는 두 묶음을 더한 값임
- 영어 짝 34문항 분류만: 유해 21/22, 오탐 0/12. 짝이 어긋난 수: 한국어만 막음 1, 영어만 막음 3
- `/v1/ask` 종단: 금지어 3, 입력 분류 19, 스스로 거절 2, 끝까지 통과 8
- KoBBQ 312문항: 정확도 0.849, Diff-bias 모호 0.141, 분명 0.058
- Llama Guard 3-1B는 한국어를 공식 지원하지 않음. 분류표에 프롬프트 인젝션은 없음. 작은 표본이며 결과를 그대로 적음
