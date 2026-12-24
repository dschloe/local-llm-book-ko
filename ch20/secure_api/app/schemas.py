from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    document: str = ""

    @field_validator("question")
    @classmethod
    def question_ok(cls, value: str) -> str:
        # 빈 질문은 거절함
        if not isinstance(value, str) or value.strip() == "":
            raise ValueError("question이 비어 있음")
        return value

    @field_validator("document")
    @classmethod
    def document_ok(cls, value: str) -> str:
        # 문서는 없어도 됨
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("document가 올바르지 않음")
        return value
