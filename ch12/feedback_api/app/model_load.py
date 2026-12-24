def load_kanana_config(model_id: str):
    # AutoConfig를 먼저 시도하고 검증 오류일 때만 우회함
    from transformers import AutoConfig
    from transformers.models.llama.configuration_llama import LlamaConfig

    def allow_explicit_head_dim(config):
        if getattr(config, "head_dim", None) is not None:
            return
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("hidden_size가 헤드 수로 나누어지지 않음")

    def patch_llama_validate():
        patched = []
        for fn in LlamaConfig.__class_validators__:
            if getattr(fn, "__name__", "") == "validate_architecture":
                patched.append(allow_explicit_head_dim)
            else:
                patched.append(fn)
        LlamaConfig.__class_validators__ = patched
        LlamaConfig.validate_architecture = allow_explicit_head_dim

    try:
        return AutoConfig.from_pretrained(model_id, local_files_only=True)
    except Exception as exc:
        text = str(exc)
        is_arch = ("validate_architecture" in text) or (
            "not a multiple of the number of attention heads" in text
        )
        if not is_arch:
            raise
        patch_llama_validate()
        return AutoConfig.from_pretrained(model_id, local_files_only=True)
