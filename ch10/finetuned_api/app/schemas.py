from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str

    @field_validator("role")
    @classmethod
    def role_ok(cls, value: str) -> str:
        # 역할 이름을 제한함
        allowed = {"system", "user", "assistant"}
        if value not in allowed:
            raise ValueError("role이 올바르지 않음")
        return value

    @field_validator("content")
    @classmethod
    def content_ok(cls, value: str) -> str:
        # 빈 내용은 거절함
        if not isinstance(value, str) or value.strip() == "":
            raise ValueError("content가 비어 있음")
        return value


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1, le=512)
    seed: int | None = None
    adapter: bool | None = True

    @field_validator("temperature")
    @classmethod
    def temperature_ok(cls, value: float | None) -> float | None:
        # 온도 범위를 확인함
        if value is None:
            return value
        if value < 0 or value > 2:
            raise ValueError("temperature 범위가 아님")
        return value


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1, le=512)
