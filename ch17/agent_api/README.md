# agent_api

로컬 MCP 서버의 읽기 도구와 승인 뒤 쓰기 도구를 쓰는 FastAPI 서비스임. 모델은 설정의 `BASE_URL`로 OpenAI 호환 `/v1/chat/completions`를 부름. 기본 업스트림은 로컬 Ollama임.

## 실행

PowerShell에서 실행함.

```text
cd ch17/agent_api
uv sync
uv run uvicorn app.main:app
```

- 기본 주소는 `http://127.0.0.1:8000`임
- `uv run uvicorn app.main:app`은 기본으로 `127.0.0.1`에만 열림
- 설정은 환경 변수 또는 `.env`로 바꿈. 예시는 `.env.example`에 있음
- 비밀값은 코드에 넣지 않음
- 서비스가 켜질 때 `app/mcp_server.py`를 stdio 자식 프로세스로 띄움

서버를 끄려면 실행한 터미널에서 Ctrl+C를 누름.

## 환경 변수

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI 호환 업스트림 주소 |
| `MODEL` | `gemma4:e4b-it-qat` | 모델 이름 |
| `TIMEOUT_S` | `60` | 업스트림 제한 시간(초) |
| `RETRY_COUNT` | `1` | 시간 초과·연결 실패 때 다시 시도하는 횟수 |
| `MAX_CONCURRENCY` | `4` | 동시에 처리하는 실행·승인 수 |
| `KEEP_ALIVE` | `5m` | 모델 유지 시간 |
| `DEFAULT_TEMPERATURE` | `0` | 생성 온도 |
| `DEFAULT_SEED` | `42` | 생성 seed |
| `MAX_MODEL_CALLS` | `6` | 한 실행의 모델 호출 상한 |
| `MAX_TOOL_CALLS` | `6` | 한 실행의 도구 호출 상한 |
| `MAX_RUN_S` | `90` | 한 실행의 전체 시간 상한(초). 모델 호출과 MCP 도구 호출을 포함해 끊음 |
| `MAX_TOKENS` | `512` | OpenAI 호환 요청의 `max_tokens` |
| `MCP_TIMEOUT_S` | `15` | MCP 도구 호출 제한 시간(초) |
| `MAX_WRITE_CHARS` | `200` | 쓰기 내용 길이 상한. 넘으면 처음부터 거절함 |
| `APPROVAL_TTL_S` | `300` | 승인 번호 유효 시간(초) |
| `APPROVAL_MAX_ITEMS` | `64` | 보관하는 승인 수 |
| `TRACE_MAX_RUNS` | `64` | 보관하는 실행 기록 수 |
| `TRACE_TTL_S` | `600` | 실행 기록 보관 시간(초) |

모델 요청에는 [Ollama OpenAI 호환 문서](https://docs.ollama.com/api/openai-compatibility)가 받는 `max_tokens`와 `reasoning_effort`를 넣음. 생각 기능은 `reasoning_effort`를 `none`으로 끔.

Ollama가 이미 켜져 있어야 함. 모델은 미리 받아 둠.

```text
ollama pull gemma4:e4b-it-qat
```

문맥 창 크기는 이 서비스가 정하지 않음. Ollama 서버의 `OLLAMA_CONTEXT_LENGTH`나 모델의 Modelfile `PARAMETER num_ctx`로 정함.

## 예시 요청

상태 확인:

```text
Invoke-RestMethod http://127.0.0.1:8000/health
```

읽기 질문:

```text
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/agent/run -ContentType "application/json" -Body '{"question":"사번 E102의 남은 연차는?"}'
```

쓰기 질문. 승인 전에는 파일에 쓰지 않음. 응답의 `tool_name`과 `arguments`로 무엇을 승인하는지 봄:

```text
$pending = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/agent/run -ContentType "application/json" -Body '{"question":"notice.txt에 내일 휴무라고 적어 줘"}'
$pending
```

승인:

```text
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/agent/approve -ContentType "application/json" -Body (@{approval_id=$pending.approval_id; decision="approve"} | ConvertTo-Json)
```

거절:

```text
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/agent/approve -ContentType "application/json" -Body (@{approval_id=$pending.approval_id; decision="reject"} | ConvertTo-Json)
```

실행 기록:

```text
Invoke-RestMethod http://127.0.0.1:8000/v1/agent/trace/$($pending.run_id)
```

Python 예시:

```python
import httpx

r = httpx.post(
    "http://127.0.0.1:8000/v1/agent/run",
    json={"question": "사번 E102의 남은 연차는?"},
    timeout=90.0,
)
print(r.status_code)
print(r.json())
```

## 동작

- `POST /v1/agent/run`: 질문을 받아 도구를 고르고 최종 답을 돌려줌
- 읽기 도구 `get_leave_balance`, `read_policy_file`는 로컬 MCP 서버에서 실행함
- 쓰기 도구 `append_notice`는 실행하지 않고 `pending_approval`과 승인 번호를 돌려줌
- 승인 대기 응답에는 보관해 둔 도구 이름, `filename`, `text`를 그대로 넣음. 긴 내용은 자르지 않고, 길이 상한을 넘는 쓰기는 처음부터 거절함
- 쓰기는 `notice.txt`만 허용함. `policy.txt` 같은 규정 파일은 서비스와 MCP 서버 양쪽에서 막음
- 한 응답에 도구가 여러 개이면 원래 `tool_call_id`로 호출마다 답을 하나씩 넣음. 쓰기 호출이 나오면 그 뒤의 같은 묶음 호출은 실행하지 않고 `실행하지 않음`으로 답함
- `POST /v1/agent/approve`: 보관해 둔 인자로만 쓰기를 실행함. 요청 본문의 다른 인자는 쓰지 않음. `run`과 같은 동시 처리 상한을 씀
- 승인 번호는 한 번만 쓸 수 있고 시간이 지나면 끝남. 만료를 확인하면 대화 원문을 지움. 쓴 승인도 원문을 지움
- 쓰기가 끝난 뒤 모델 호출이 실패하거나, 전체 시간·호출 수 상한·같은 호출 반복으로 멈추면 `write_completed`와 도구 결과를 돌려줌. 파일에 이미 썼는데 실패로만 알리지 않음
- 승인 뒤 도구 결과가 오류이면 `write_failed`와 오류 원문을 `tool_result`에 넣음. 쓰지 못했는데 썼다고 알리지 않음
- MCP 서버가 쓰는 도중에 죽거나 쓰기 호출이 제한 시간에 끊기면 결과를 모르므로 `needs_check`로 구분함
- `GET /v1/agent/trace/{run_id}`: 단계 번호, 종류, 도구 이름, 걸린 시간, 결과 상태를 돌려줌. 인자와 결과 원문은 남기지 않음
- `GET /health`: 업스트림과 MCP 서버가 실제로 응답하는지 확인함. MCP 서버가 죽었으면 다시 띄우지 않고 503을 냄. 서비스를 다시 시작해야 함. 목록 확인이 한 번 시간 초과여도 연결은 버리지 않음. 이번 확인만 503이고, 서버가 다시 응답하면 이후 요청은 이어서 처리함
- 최종 답은 `answer`, `tools_used`, `evidence` 스키마로 검사함. 형식이 틀리면 한 번만 다시 묻고, 그래도 틀리면 오류로 알림
- `tools_used`는 모델이 적은 값이 아니라 실제 실행 기록에서 채움
- `evidence`는 모델이 적은 문장이 아니라 실제 도구 결과에서 채움
- 모델 호출 수, 도구 호출 수, 전체 시간 상한을 넘기거나 같은 도구를 같은 인자로 반복하면 멈추고 `stop_reason`을 적음. 쓰기 뒤에 멈추면 `write_completed` 또는 `write_failed`로 알림
- 허용한 도구 이름만 실행함
- 파일 이름은 `글자.txt` 형식만 받고, 허용 폴더 바로 아래만 다루며, NUL과 대체 스트림을 막음
- 업스트림이 꺼져 있으면 503, 시간 초과면 504, 잘못된 입력이면 400, MCP 서버가 응답하지 않으면 503
- 오류 응답에 내부 경로와 스택을 넣지 않음

## 하지 못하는 것

- 로그인과 권한 구분이 없음. `trace`와 `approve`를 이 주소에 닿는 다른 사람이 부를 수 있음
- 실제로 쓰려면 20장의 키와 역할이 필요함
- 여러 MCP 서버를 동시에 붙이지 않음
- 스트리밍 답을 주지 않음
- 모델이 고른 도구가 항상 맞다고 보장하지 않음
- 모델이 도구를 부르지 않고 `추가했습니다`라고 답할 수 있음. 쓰기를 실행했는지는 모델의 말이 아니라 `tools_used`로 봄
- MCP 서버가 죽은 뒤에는 다시 띄우지 않음

## 시험

모델 없이 가짜 업스트림으로 실행함.

```text
cd ch17/agent_api
uv sync
uv run pytest -q
```
