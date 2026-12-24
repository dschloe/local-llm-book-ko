import os
from dataclasses import dataclass

from app.settings import Settings


def patch_kanana_config() -> None:
    # Kanana head_dim 때문에 나는 설정 검사만 우회함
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

    cache_dir = os.environ.get("HF_HUB_CACHE")
    load_kw = {"local_files_only": True}
    if cache_dir:
        load_kw["cache_dir"] = cache_dir
    try:
        AutoConfig.from_pretrained(
            os.environ.get("MODEL_ID", "kakaocorp/kanana-1.5-2.1b-instruct-2505"),
            **load_kw,
        )
    except Exception as exc:
        text = str(exc)
        is_arch = ("validate_architecture" in text) or (
            "not a multiple of the number of attention heads" in text
        )
        if not is_arch:
            raise
        patch_llama_validate()


@dataclass
class LoadedModel:
    model: object
    tokenizer: object
    device: str
    load_in_4bit: bool
    adapter_loaded: bool


def check_adapter_dir(adapter_path: str) -> str:
    # 어댑터 폴더가 쓸 수 있는지 먼저 확인함
    path = (adapter_path or "").strip()
    if not path:
        raise FileNotFoundError("ADAPTER_DIR가 비어 있음")
    if not os.path.isdir(path):
        raise FileNotFoundError("어댑터 폴더가 없음. ADAPTER_DIR를 확인함")
    if not os.path.isfile(os.path.join(path, "adapter_config.json")):
        raise FileNotFoundError("adapter_config.json이 없음")
    return path


class ModelLoader:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def load(self) -> LoadedModel:
        # GPU가 있으면 4bit, 없으면 CPU bf16으로 올림
        adapter_path = check_adapter_dir(self.settings.adapter_dir)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("USE_HUB_KERNELS", "NO")

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        patch_kanana_config()
        cache_dir = os.environ.get("HF_HUB_CACHE")
        load_kw = {"local_files_only": True}
        if cache_dir:
            load_kw["cache_dir"] = cache_dir

        want_cuda = self.settings.device in {"auto", "cuda"} and torch.cuda.is_available()
        if self.settings.device == "cpu":
            want_cuda = False
        use_4bit = bool(self.settings.load_in_4bit and want_cuda)

        tokenizer = AutoTokenizer.from_pretrained(self.settings.model_id, **load_kw)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if use_4bit:
            qconf = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.settings.model_id,
                quantization_config=qconf,
                dtype=torch.bfloat16,
                device_map={"": 0},
                **load_kw,
            )
            device = "cuda"
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.settings.model_id,
                dtype=torch.bfloat16,
                **load_kw,
            )
            device = "cuda" if want_cuda else "cpu"
            model.to(device)

        try:
            model = PeftModel.from_pretrained(model, adapter_path)
        except Exception as exc:
            raise RuntimeError("어댑터를 읽지 못함") from exc
        model.eval()
        return LoadedModel(
            model=model,
            tokenizer=tokenizer,
            device=device,
            load_in_4bit=use_4bit,
            adapter_loaded=True,
        )
