"""Kanana 병합 모델을 GGUF로 바꾸는 작은 실행 파일.

llama.cpp의 convert_hf_to_gguf.py를 고치지 않고 부름.
transformers가 hidden_size 1792를 헤드 24로 나누어지지 않는다고 거부하므로
head_dim이 적힌 설정일 때만 그 검사를 건너뜀.

사용: python convert_gguf.py <병합 폴더> --outfile <파일> --outtype bf16
"""

import os
import runpy
import sys
from pathlib import Path


def allow_explicit_head_dim(config) -> None:
    # head_dim이 있으면 hidden_size 나눗셈 검증을 건너뜀
    if getattr(config, "head_dim", None) is not None:
        return
    if config.hidden_size % config.num_attention_heads != 0:
        raise ValueError("hidden_size가 헤드 수로 나누어지지 않음")


def patch_llama_validate() -> None:
    # strict 검증 목록에서 같은 이름 함수만 바꿈
    from transformers.models.llama.configuration_llama import LlamaConfig

    LlamaConfig.__class_validators__ = [
        allow_explicit_head_dim if getattr(fn, "__name__", "") == "validate_architecture" else fn
        for fn in LlamaConfig.__class_validators__
    ]
    LlamaConfig.validate_architecture = allow_explicit_head_dim


def main() -> None:
    src = os.environ.get("LLAMA_CPP_SRC", "").strip()
    if not src:
        sys.exit("LLAMA_CPP_SRC가 비어 있음. llama.cpp 소스 폴더를 정함")
    script = Path(src) / "convert_hf_to_gguf.py"
    if not script.is_file():
        sys.exit("LLAMA_CPP_SRC 폴더에 convert_hf_to_gguf.py가 없음")
    # 받아 둔 소스 폴더에 캐시 파일을 남기지 않음
    sys.dont_write_bytecode = True
    # 변환 스크립트가 옆 폴더 conversion과 gguf-py를 찾게 함
    sys.path.insert(0, str(script.parent))
    patch_llama_validate()
    sys.argv = [str(script), *sys.argv[1:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
