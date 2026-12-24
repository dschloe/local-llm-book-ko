"""대상 폴더 안의 상대 경로만 허용함"""

from pathlib import Path


class PathEscapeError(ValueError):
    """목록 경로가 대상 폴더 밖을 가리킬 때 올림"""


def to_posix_rel(path: Path, root: Path) -> str:
    # 목록에는 슬래시 상대 경로만 넣음
    return path.resolve().relative_to(root.resolve()).as_posix()


def resolve_inside(root: Path, rel: str) -> Path:
    # 빈 값, 절대 경로, 드라이브 문자를 먼저 거절함
    if rel is None:
        raise PathEscapeError("경로가 비어 있음")
    text = str(rel).strip()
    if not text:
        raise PathEscapeError("경로가 비어 있음")
    if text.startswith(("/", "\\")):
        raise PathEscapeError("절대 경로를 거절함")
    if len(text) >= 2 and text[1] == ":":
        raise PathEscapeError("드라이브 경로를 거절함")

    raw = Path(text)
    if raw.is_absolute() or raw.anchor:
        raise PathEscapeError("절대 경로를 거절함")

    root_res = root.resolve()
    candidate = (root_res / raw).resolve()
    try:
        candidate.relative_to(root_res)
    except ValueError as exc:
        raise PathEscapeError("대상 폴더 밖 경로를 거절함") from exc
    return candidate
