from dataclasses import dataclass, field


ALLOWED_MODELS = ("gemma4:e4b-it-qat", "gemma4:e4b")


@dataclass
class RuntimeState:
    model: str
    previous_model: str | None = None
    history: list[str] = field(default_factory=list)

    def swap(self, model: str) -> None:
        if model not in ALLOWED_MODELS:
            raise ValueError("허용하지 않은 모델임")
        if model == self.model:
            return
        self.previous_model = self.model
        self.history.append(self.model)
        self.model = model

    def rollback(self) -> str:
        if not self.previous_model:
            raise ValueError("되돌릴 모델이 없음")
        current = self.model
        self.model = self.previous_model
        self.previous_model = current
        return self.model
