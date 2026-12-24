from pydantic import BaseModel, ConfigDict, Field, field_validator


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=4000)
    adapter: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_new_tokens: int | None = Field(default=None, ge=1, le=256)

    @field_validator("prompt")
    @classmethod
    def prompt_ok(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError("prompt가 비어 있음")
        return value


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=4000)
    adapter: str | None = None

    @field_validator("prompt")
    @classmethod
    def prompt_ok(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError("prompt가 비어 있음")
        return value


class ChoiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    compare_id: int = Field(ge=1)
    picked: str
    source: str = "human"

    @field_validator("picked")
    @classmethod
    def picked_ok(cls, value: str) -> str:
        if value not in {"left", "right", "similar", "both_bad"}:
            raise ValueError("picked는 left, right, similar, both_bad 중 하나")
        return value

    @field_validator("source")
    @classmethod
    def source_ok(cls, value: str) -> str:
        if value not in {"seed", "rule", "human"}:
            raise ValueError("source가 올바르지 않음")
        return value


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response_id: int = Field(ge=1)
    vote: str

    @field_validator("vote")
    @classmethod
    def vote_ok(cls, value: str) -> str:
        if value not in {"like", "dislike"}:
            raise ValueError("vote는 like 또는 dislike")
        return value


class AdapterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
