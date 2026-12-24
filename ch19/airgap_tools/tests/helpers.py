"""시험용 작은 휠과 폴더를 만듦"""

import base64
import hashlib
import zipfile
from pathlib import Path


def record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}"


def write_wheel(path: Path, name: str, version: str, license_line: str | None) -> None:
    dist = name.replace("-", "_")
    pkg_init = f'"""{name}"""\nVALUE = 1\n'.encode("utf-8")
    meta_lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
        "Summary: 시험용 패키지",
    ]
    if license_line:
        meta_lines.append(license_line)
    metadata = ("\n".join(meta_lines) + "\n").encode("utf-8")
    wheel_txt = (
        "Wheel-Version: 1.0\n"
        "Generator: airgap-tools-test\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode("utf-8")

    files = {
        f"{dist}/__init__.py": pkg_init,
        f"{dist}-{version}.dist-info/METADATA": metadata,
        f"{dist}-{version}.dist-info/WHEEL": wheel_txt,
    }
    record_lines = []
    for rel, data in files.items():
        record_lines.append(f"{rel},{record_hash(data)},{len(data)}")
    record_name = f"{dist}-{version}.dist-info/RECORD"
    record_lines.append(f"{record_name},,")
    files[record_name] = ("\n".join(record_lines) + "\n").encode("utf-8")

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for rel, data in files.items():
            archive.writestr(rel, data)
