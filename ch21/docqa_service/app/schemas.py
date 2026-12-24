from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=20000)
    department: str = Field(min_length=1, max_length=40)
    access: str = Field(min_length=1, max_length=20)
    reg_no: str = Field(default="", max_length=40)

    @field_validator("access")
    @classmethod
    def access_ok(cls, value: str) -> str:
        allowed = {"public", "hr", "finance", "security", "admin"}
        if value not in allowed:
            raise ValueError("access가 올바르지 않음")
        return value


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    stream: bool = False

    @field_validator("question")
    @classmethod
    def question_ok(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question이 비어 있음")
        return value.strip()


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ask_id: str = Field(min_length=1, max_length=64)
    vote: str
    comment: str = Field(default="", max_length=500)

    @field_validator("vote")
    @classmethod
    def vote_ok(cls, value: str) -> str:
        if value not in {"up", "down"}:
            raise ValueError("vote가 올바르지 않음")
        return value
