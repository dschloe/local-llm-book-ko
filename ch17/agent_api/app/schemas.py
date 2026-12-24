from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_ok(cls, value: str) -> str:
        # 빈 질문은 거절함
        if value.strip() == "":
            raise ValueError("question이 비어 있음")
        return value.strip()


class AgentApproveRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    approval_id: str = Field(min_length=16, max_length=128)
    decision: str

    @field_validator("decision")
    @classmethod
    def decision_ok(cls, value: str) -> str:
        # 승인과 거절만 받음
        if value not in {"approve", "reject"}:
            raise ValueError("decision이 올바르지 않음")
        return value


class AgentAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    tools_used: list[str]
    evidence: list[str]


class TraceStep(BaseModel):
    step: int
    kind: str
    tool_name: str | None = None
    elapsed_ms: int
    status: str
