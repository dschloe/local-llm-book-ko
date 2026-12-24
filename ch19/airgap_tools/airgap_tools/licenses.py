"""휠 METADATA에서 이름, 버전, 라이선스 표기를 읽음"""

import zipfile
from email.parser import Parser
from pathlib import Path

NEED_CHECK = "확인 필요"
FULL_TEXT_NOTE = "(전문 있음, 원문 확인)"


def _is_top_level_metadata(name: str) -> bool:
    # 휠 최상위의 <이름>-<버전>.dist-info/METADATA만 고름
    text = name.replace("\\", "/")
    if text.startswith("./"):
        text = text[2:]
    parts = [part for part in text.split("/") if part]
    return len(parts) == 2 and parts[1] == "METADATA" and parts[0].endswith(".dist-info")


def _table_license(text: str) -> str:
    # 표가 깨지지 않게 첫 줄만 쓰고 탭과 줄바꿈을 없앰
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    stripped = normalized.strip()
    if not stripped:
        return NEED_CHECK
    first = stripped.split("\n", 1)[0].replace("\t", " ").strip()
    first = " ".join(first.split())
    if not first:
        return NEED_CHECK
    if "\n" in stripped:
        return f"{first} {FULL_TEXT_NOTE}"
    return first


def _license_text(message) -> str:
    # License-Expression, License, License 분류자 순으로 봄
    expression = (message.get("License-Expression") or "").strip()
    if expression:
        return _table_license(expression)
    license_field = message.get("License") or ""
    if str(license_field).strip():
        return _table_license(str(license_field))
    classifiers = message.get_all("Classifier") or []
    license_cls = [
        item.split("::")[-1].strip()
        for item in classifiers
        if str(item).startswith("License ::")
    ]
    if license_cls:
        return _table_license("; ".join(license_cls))
    return NEED_CHECK


def read_wheel_metadata(wheel_path: Path) -> dict:
    with zipfile.ZipFile(wheel_path) as archive:
        meta_name = None
        for name in archive.namelist():
            if _is_top_level_metadata(name):
                meta_name = name
                break
        if meta_name is None:
            return {
                "file": wheel_path.name,
                "name": NEED_CHECK,
                "version": NEED_CHECK,
                "license": NEED_CHECK,
            }
        raw = archive.read(meta_name).decode("utf-8", errors="replace")

    message = Parser().parsestr(raw)
    name = (message.get("Name") or "").strip() or NEED_CHECK
    version = (message.get("Version") or "").strip() or NEED_CHECK
    name = name.replace("\t", " ").replace("\n", " ").replace("\r", " ")
    version = version.replace("\t", " ").replace("\n", " ").replace("\r", " ")
    return {
        "file": wheel_path.name,
        "name": name,
        "version": version,
        "license": _license_text(message),
    }


def collect_licenses(wheels_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(wheels_dir.glob("*.whl")):
        try:
            rows.append(read_wheel_metadata(path))
        except (OSError, zipfile.BadZipFile):
            rows.append(
                {
                    "file": path.name,
                    "name": NEED_CHECK,
                    "version": NEED_CHECK,
                    "license": NEED_CHECK,
                }
            )
    return rows
