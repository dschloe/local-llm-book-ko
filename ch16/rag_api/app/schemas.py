from pydantic import BaseModel, ConfigDict, Field, field_validator


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    use_rerank: bool | None = None

    @field_validator("query")
    @classmethod
    def query_ok(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query가 비어 있음")
        return value


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    stream: bool = False
    use_rerank: bool | None = None
    use_cache: bool = False

    @field_validator("question")
    @classmethod
    def question_ok(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question이 비어 있음")
        return value
