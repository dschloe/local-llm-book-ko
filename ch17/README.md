# 17장 도구 호출과 MCP

- 먼저 읽을 장: 1장
- 노트북 범위: ch17_01 ~ ch17_03
- 서비스 폴더: agent_api
- 실습 환경: GPU 권장, 노트북은 의존성 그룹 base와 service. GPU가 없으면 Ollama가 CPU로 생성함

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| ch17_01_function_calling.ipynb | 함수 호출 | Ollama tools로 도구를 고르고 실행 결과를 다시 넣어 최종 답을 받음 | {VIDEO_URL_ch17_01} |
| ch17_02_tool_design.ipynb | 도구 설계 | 스키마·오류·권한·경로 제한을 두고 설명 품질에 따른 선택 결과를 비교함 | {VIDEO_URL_ch17_02} |
| ch17_03_local_mcp.ipynb | 로컬 MCP | stdio MCP 서버를 띄워 도구와 리소스를 쓰고 모델이 도구를 고르게 함 | {VIDEO_URL_ch17_03} |
| ch17/agent_api | 에이전트 API | 읽기 도구는 MCP로 실행하고 쓰기 도구는 승인 뒤에만 실행함 | {VIDEO_URL_ch17_agent_api} |

## 파일 목록과 실행 순서

1. `ch17_01_function_calling.ipynb` — 도구 정의, 이름·인자 확인, 여러 호출 실행, 결과 재입력, 도구가 필요 없는 질문 확인
2. `ch17_02_tool_design.ipynb` — pydantic 스키마, 읽기·쓰기 구분, 허용 폴더, 이름은 같고 설명만 다른 도구 비교
3. `ch17_03_local_mcp.ipynb` — 로컬 MCP 서버, stdio 초기화, 도구·리소스, Ollama tools 변환, 쓰기 확인
4. `agent_api/` — FastAPI 에이전트. 실행 방법은 `agent_api/README.md`에 있음

저장소 루트에서 아래를 실행함.

```
uv sync --group base --group service
uv run jupyter lab
```

각 노트북은 Restart & Run All로 위에서부터 실행함. 세 노트북 모두 Ollama가 켜져 있어야 함. `ch17_03`은 `mcp`가 필요함.

- Windows Jupyter에서 기본 stdio 초기화는 표준 오류 `fileno` 때문에 막힐 수 있음. 노트북은 로그 파일과 한 작업 세션으로 서버를 띄움

## 필요한 모델과 데이터

- 모델: Ollama `gemma4:e4b-it-qat`
- `ch17_01`: 노트북 안의 직원·회의실 표
- `ch17_02`: 실행하면 `data/allowed`에 규정 파일을 만듦. 쓰기는 사람 확인 뒤에만 함
- `ch17_03`: 실행하면 `output/hanbit_mcp_server.py`와 `output/mcp_allow`를 만듦. 데이터는 가상 회사 한빛테크 것임
- `agent_api`: `agent_api/data/allowed`의 가상 규정 파일. 서비스 자체 `pyproject.toml`과 `uv.lock`을 씀
- 호출은 `http://127.0.0.1:11434/api/chat` 이고 temperature 0, seed 42, `num_ctx` 2048, `keep_alive`는 `5m`임
- 내려받기 절차(폐쇄망에 넣기 전, 인터넷이 되는 준비 PC에서 수행)
  1. Ollama를 설치함
  2. `ollama pull gemma4:e4b-it-qat`
  3. 모델 파일을 실행 PC의 Ollama 저장소로 옮기거나, 같은 이름으로 다시 등록함
- 실행 시점에는 외부 인터넷에 접속하지 않음
- 노트북은 모델을 내리지 않음. 다 쓴 뒤 내리려면 `ollama stop gemma4:e4b-it-qat`를 실행함

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, Python 3.13, RTX 4060 8GB
- `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준. 시간은 커널 기동을 포함함
- GPU가 없으면 노트북이 `num_gpu` 0으로 CPU 생성을 요청함
- ch17_01 GPU: 약 21초, 실행 중 GPU 최대 4777 MiB
- ch17_01 CPU: 약 25초, `ollama ps`에서 `gemma4:e4b-it-qat`가 100% CPU로 표시됨
- ch17_02 GPU: 약 28초, 실행 중 GPU 최대 4777 MiB
- ch17_02 CPU: 약 89초, `ollama ps`에서 100% CPU로 표시됨
- ch17_03 GPU: 약 19초, 실행 중 GPU 최대 4246 MiB
- ch17_03 CPU: 약 22초, `ollama ps`에서 100% CPU로 표시됨
- agent_api 가짜 업스트림 시험: 47건 통과, 약 48초
- agent_api GPU 실제 모델: 읽기 약 23.2초, 쓰기 대기 약 10.9초, 승인 약 17.1초, 거절 대기 약 9.4초, 실행 중 GPU 최대 4268 MiB
- agent_api는 OpenAI 호환 `/v1`을 쓰므로 서비스가 `num_gpu`를 정하지 않음. CPU 전용 경로는 확인하지 못함
- GPU 측정 때 모델이 이미 GPU에 올라 있을 수 있고, 노트북이 끝난 뒤에도 `keep_alive` 5m 동안 남아 있음
- CPU 측정 때도 다른 배치 모델이 GPU에 남아 있을 수 있음. 이 장 모델은 CPU로만 생성함
