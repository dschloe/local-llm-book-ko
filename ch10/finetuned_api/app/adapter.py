class AdapterSwitch:
    def __init__(self, model) -> None:
        self.model = model

    def set_enabled(self, enabled: bool) -> None:
        # PEFT 어댑터를 켜거나 끔
        if enabled:
            if hasattr(self.model, "enable_adapter_layers"):
                self.model.enable_adapter_layers()
            elif hasattr(self.model, "enable_adapters"):
                self.model.enable_adapters()
        else:
            if hasattr(self.model, "disable_adapter_layers"):
                self.model.disable_adapter_layers()
            elif hasattr(self.model, "disable_adapters"):
                self.model.disable_adapters()

    def has_adapter(self) -> bool:
        return hasattr(self.model, "disable_adapter_layers") or hasattr(
            self.model, "peft_config"
        )
