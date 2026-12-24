# 22장 배포와 운영

- 먼저 읽을 장: 14장, 19장, 21장
- 노트북 범위: `ch22_01` ~ `ch22_04`
- 서비스 폴더: `docqa_service`
- 실습 환경: GPU 권장(없으면 Ollama가 CPU로 실행), 의존성 그룹 `base`, `hf`, `rag`, `service`

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| `ch22_01_deploy_check.ipynb` | 배포 설정 점검 | Windows 서비스, Docker, 프록시 설정을 만들고 문법과 값만 검사함 | `{VIDEO_URL_ch22_01}` |
| `ch22_02_metrics_dashboard.ipynb` | 운영 지표 | 요청 수, 지연, 토큰, 오류, 거절을 표와 그림으로 봄 | `{VIDEO_URL_ch22_02}` |
| `ch22_03_eval_automation.ipynb` | 평가 자동화 | 명령 하나로 평가하고 점수 미달과 서비스 장애를 종료 코드로 가림 | `{VIDEO_URL_ch22_03}` |
| `ch22_04_model_swap.ipynb` | 모델 교체와 롤백 | 기능을 확인하고 같은 문항으로 전후를 짝지어 비교한 뒤 기준에 걸리면 되돌림 | `{VIDEO_URL_ch22_04}` |
| `ch22/docqa_service` | 배포용 문서 질의응답 서비스 | `/metrics`, 평가 명령, 모델 교체와 롤백을 제공함 | `{VIDEO_URL_ch22_docqa_service}` |

## 파일 목록과 실행 순서

1. `ch22_01_deploy_check.ipynb` — 배포 설정 파일 검사. 서비스 등록, 방화벽 변경, 이미지 내려받기는 하지 않음
2. `ch22_02_metrics_dashboard.ipynb` — 지표 수집과 표, 그림
3. `ch22_03_eval_automation.ipynb` — 정상 설정, 문서를 비운 설정, 꺼진 서비스의 종료 코드
4. `ch22_04_model_swap.ipynb` — 기능 확인, 모델 교체, 짝 비교와 붓스트랩, 롤백, 피드백 개선 데이터
5. `docqa_service/` — 21장 서비스 복사본에 운영 기능을 더함
6. `data/documents.jsonl`, `data/docs/` — 이 장 안에서 읽는 다온테크 규정 문서
7. `data/acceptance.jsonl` — 평가 문항 40개

저장소 루트에서 노트북을 실행함.

```text
uv sync --group base --group hf --group rag --group service
uv run jupyter lab
```

- 각 노트북은 Restart & Run All로 위에서부터 실행함
- 상대 경로는 노트북이 있는 `ch22/`를 기준으로 함
- Ollama가 `http://127.0.0.1:11434`에서 켜져 있어야 함
- GPU가 없으면 Ollama가 CPU로 실행함
- 이 장은 21장 산출물을 읽지 않음. 필요한 문서는 `ch22/data/`에 따로 둠

서비스는 따로 실행함.

```text
cd ch22/docqa_service
uv sync
copy .env.example .env
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- API 키가 없으면 서비스가 뜨지 않음
- 예시 요청은 `docqa_service/README.md`에 있음
- 시험은 `uv run pytest -q`로 모델 없이 통과해야 함

## 21장과 달라진 점

| 항목 | 21장 | 22장 |
|---|---|---|
| `/metrics` | 없음 | 요청 수, 지연, 토큰, 오류, 거절을 JSON과 Prometheus 형식으로 제공함 |
| 모델 교체 | 설정 파일의 `MODEL`만 씀 | `POST /admin/model`로 `gemma4:e4b-it-qat`와 `gemma4:e4b`를 바꿈. tools가 없으면 거절함 |
| 롤백 | 없음 | `POST /admin/rollback`으로 직전 모델로 되돌림 |
| 배포 설정 | 없음 | Dockerfile, compose, nginx 예시, Windows 서비스 스크립트 |
| 평가 명령 | 노트북에서만 잼 | `python -m app.eval` 한 줄로 기준과 비교하고 종료 코드 0, 1, 2를 냄 |
| 피드백 | 좋아요와 싫어요를 저장함 | 관리자만 `GET /admin/feedback`으로 읽음. 싫어요를 원인별 개선 데이터로 옮기는 흐름을 노트북에서 다룸 |

## 필요한 모델과 데이터

- 생성: Ollama `gemma4:e4b-it-qat`, 비교용 `gemma4:e4b`. 도구가 없는 거절 예로 `gemma3:4b`를 씀
- 임베딩: Ollama `embeddinggemma-2:270m`
- 가드: Ollama `llama-guard3:1b`
- 데이터: 이 장 `data/`에 복사해 둔 다온테크 규정 문서와 평가 문항
- 실행 시점에는 인터넷에 접속하지 않음
- 생성과 임베딩 호출은 `BASE_URL`의 `/v1`을 씀

### 내려받는 절차

실습 전에 외부망 PC에서 한 번 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
ollama pull gemma4:e4b
ollama pull gemma3:4b
ollama pull embeddinggemma-2:270m
ollama pull llama-guard3:1b
```

노트북과 서비스는 이미 있는 로컬 모델만 읽음.

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, RTX 4060 8GB, Python 3.13, `uv sync --group base --group hf --group rag --group service`
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준, 커널 기동 포함
- 측정 때 다른 작업이 GPU를 함께 쓸 수 있음. 값은 그때의 참고값임
- 분류, 임베딩, 답변 모델이 8GB GPU에 함께 올라감(셋이 약 5.0GB). 답변 모델을 먼저 올리고 `KEEP_ALIVE=30m`으로 남겨 두어 답 하나에 1초 안팎이 걸림. `KEEP_ALIVE=0`으로 매번 내리면 가운데 값이 16.3초였음

| 노트북 | 실행 시간 | GPU 메모리 |
|---|---|---|
| `ch22_01_deploy_check.ipynb` | 약 11초 | 이 노트북은 모델을 올리지 않음 |
| `ch22_02_metrics_dashboard.ipynb` | 약 21초 | 6396 MiB |
| `ch22_03_eval_automation.ipynb` | 약 79초 | 6469 MiB |
| `ch22_04_model_swap.ipynb` | 약 137초 | 6796 MiB |

- `ch22/output/` 산출물은 노트북을 다시 실행하면 다시 만들어짐. 지워도 됨
