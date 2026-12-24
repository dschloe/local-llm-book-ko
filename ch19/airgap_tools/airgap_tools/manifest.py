"""폴더의 파일 목록, 크기, sha256을 JSON으로 저장함"""

import json
from pathlib import Path

from airgap_tools.hashutil import sha256_file
from airgap_tools.paths import to_posix_rel


def iter_files(root: Path):
    # 하위 폴더까지 파일만 모음
    root_res = root.resolve()
    for path in sorted(root_res.rglob("*")):
        if path.is_file():
            yield path


def build_manifest(root: Path) -> dict:
    root_res = root.resolve()
    if not root_res.is_dir():
        raise FileNotFoundError("대상 폴더가 없음")

    files = []
    for path in iter_files(root_res):
        files.append(
            {
                "path": to_posix_rel(path, root_res),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "algorithm": "sha256",
        "file_count": len(files),
        "files": files,
    }


def write_manifest(root: Path, out_path: Path) -> dict:
    data = build_manifest(root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return data


def validate_manifest(data) -> dict:
    # files가 없거나 형식이 다르면 통과시키지 않음
    if not isinstance(data, dict):
        raise ValueError("목록 형식이 맞지 않음")
    if "files" not in data:
        raise ValueError("목록에 files 항목이 없음")
    files = data["files"]
    if not isinstance(files, list):
        raise ValueError("목록 files 형식이 맞지 않음")
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("목록 files 형식이 맞지 않음")
        path = item.get("path")
        size = item.get("size")
        digest = item.get("sha256")
        if not isinstance(path, str) or type(size) is not int or not isinstance(digest, str):
            raise ValueError("목록 files 형식이 맞지 않음")
    return data


def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return validate_manifest(data)
