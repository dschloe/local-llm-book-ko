"""목록과 실제 파일을 대조해 바뀜, 빠짐, 추가됨을 찾음"""

from pathlib import Path

from airgap_tools.hashutil import sha256_file
from airgap_tools.manifest import iter_files, load_manifest
from airgap_tools.paths import PathEscapeError, resolve_inside, to_posix_rel


def verify_manifest(root: Path, manifest_path: Path) -> dict:
    root_res = root.resolve()
    data = load_manifest(manifest_path)
    listed = {}
    changed = []
    missing = []
    escaped = []

    for item in data["files"]:
        rel = item.get("path", "")
        try:
            target = resolve_inside(root_res, rel)
        except PathEscapeError:
            escaped.append(rel)
            continue

        posix = Path(rel).as_posix()
        listed[posix] = item
        if not target.is_file():
            missing.append(posix)
            continue

        size_now = target.stat().st_size
        hash_now = sha256_file(target)
        if size_now != item.get("size") or hash_now != item.get("sha256"):
            changed.append(posix)

    added = []
    for path in iter_files(root_res):
        try:
            # 심볼릭 링크가 밖을 가리키면 거절 목록에 넣음
            path.resolve().relative_to(root_res)
        except ValueError:
            escaped.append(path.relative_to(root_res).as_posix())
            continue
        rel = to_posix_rel(path, root_res)
        if rel not in listed:
            added.append(rel)

    ok = not (changed or missing or added or escaped)
    return {
        "ok": ok,
        "changed": changed,
        "missing": missing,
        "added": added,
        "escaped": escaped,
    }
