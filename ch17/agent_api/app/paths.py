import re
from pathlib import Path

FILENAME_RE = re.compile(r"^[\w\-]+\.txt$")
WRITE_FILES = frozenset({"notice.txt"})


def safe_path(allow_dir: Path, filename: str) -> Path:
    # 파일 이름만 받고 허용 폴더 바로 아래만 다룸
    name = str(filename)
    if "\x00" in name:
        raise ValueError("파일 이름에 NUL이 있음")
    if ":" in name:
        raise ValueError("대체 스트림 이름은 열 수 없음")
    if not FILENAME_RE.fullmatch(name):
        raise ValueError("파일 이름은 글자와 .txt 만 허용함")
    target = (allow_dir / name).resolve()
    allow = allow_dir.resolve()
    if allow not in target.parents and target != allow:
        raise ValueError("허용 폴더 밖 경로는 열 수 없음")
    if target.parent != allow:
        raise ValueError("허용 폴더 바로 아래 파일만 다룸")
    return target


def check_write_file(filename: str) -> str:
    # 쓰기는 공지 파일만 허용함
    name = str(filename)
    if name not in WRITE_FILES:
        raise ValueError("쓰기는 notice.txt 만 허용함")
    return name
