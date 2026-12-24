import json
import threading
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import LlamaConfig, LlamaModel, PreTrainedTokenizerFast
from transformers.masking_utils import create_bidirectional_mask


def find_rerank_dir(cache: str) -> Path:
    if not cache:
        raise FileNotFoundError("HF_HUB_CACHE를 지정함")
    root = Path(cache) / "models--nvidia--llama-nemotron-rerank-1b-v2" / "snapshots"
    snaps = sorted([p for p in root.iterdir() if p.is_dir()]) if root.is_dir() else []
    if not snaps:
        raise FileNotFoundError("재순위화 스냅샷이 없음")
    return snaps[-1]


def llama_config_from_json(raw: dict, device: str) -> LlamaConfig:
    data = dict(raw)
    data["model_type"] = "llama"
    data.pop("auto_map", None)
    data.pop("architectures", None)
    config = LlamaConfig.from_dict(data)
    config._attn_implementation = "sdpa" if device == "cuda" else "eager"
    return config


class NemotronReranker(nn.Module):
    def __init__(self, config: LlamaConfig, temperature: float = 1.0) -> None:
        super().__init__()
        self.inner = LlamaModel(config)
        self.config = config
        self.score = nn.Linear(config.hidden_size, 1, bias=False)
        self.temperature = temperature
        # 교차 인코더이므로 인과 마스크를 끔
        for layer in self.inner.layers:
            layer.self_attn.is_causal = False

    def forward(self, input_ids, attention_mask):
        inputs_embeds = self.inner.embed_tokens(input_ids)
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=None,
            position_ids=position_ids,
        )
        hidden = inputs_embeds
        position_embeddings = self.inner.rotary_emb(hidden, position_ids=position_ids)
        for layer in self.inner.layers:
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
            )
        hidden = self.inner.norm(hidden)
        masked = hidden.masked_fill(~attention_mask[..., None].bool(), 0.0)
        pooled = masked.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
        logits = self.score(pooled) / self.temperature
        return logits.view(-1)


class RerankService:
    def __init__(self, cache_dir: str, device: str) -> None:
        self.cache_dir = cache_dir
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:
                return
            self._load_locked()

    def _load_locked(self) -> None:
        rerank_dir = find_rerank_dir(self.cache_dir)
        cfg_raw = json.loads((rerank_dir / "config.json").read_text(encoding="utf-8"))
        config = llama_config_from_json(cfg_raw, "cuda" if self.device.type == "cuda" else "cpu")
        model = NemotronReranker(config, temperature=float(cfg_raw.get("temperature", 1.0)))
        state = load_file(str(rerank_dir / "model.safetensors"))
        mapped = {}
        for key, value in state.items():
            if key.startswith("model."):
                mapped["inner." + key[len("model.") :]] = value
            else:
                mapped[key] = value
        model.load_state_dict(mapped, strict=False)
        tok_cfg = json.loads((rerank_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(rerank_dir / "tokenizer.json"),
            bos_token=tok_cfg.get("bos_token"),
            eos_token=tok_cfg.get("eos_token"),
            pad_token=tok_cfg.get("pad_token"),
            padding_side="left",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        model.to(device=self.device, dtype=dtype)
        model.eval()
        self.model = model
        self.tokenizer = tokenizer

    def scores(self, query: str, passages: list[str]) -> list[float]:
        self.load()
        texts = [f"question:{query} \n \n passage:{p}" for p in passages]
        with self._lock:
            batch = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.inference_mode():
                out = self.model(batch["input_ids"], batch["attention_mask"])
            return out.float().cpu().tolist()
