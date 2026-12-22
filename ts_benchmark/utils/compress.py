"""Tar/gzip helpers used by the result recorder."""

from __future__ import annotations

import tarfile
from io import BytesIO


def compress(data: dict[str, str], method: str = "gz") -> bytes:
    """Compress a mapping of filenames to text into a tar.gz payload."""
    if method != "gz":
        raise ValueError(f"Unsupported compression method: {method}")

    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in data.items():
            encoded = content.encode("utf8")
            info = tarfile.TarInfo(name=name)
            info.size = len(encoded)
            archive.addfile(info, fileobj=BytesIO(encoded))
    return buffer.getvalue()


def decompress(data: bytes, method: str = "gz") -> dict[str, str]:
    """Decompress a tar.gz payload into a mapping of filenames to text."""
    if method != "gz":
        raise ValueError(f"Unsupported compression method: {method}")

    result: dict[str, str] = {}
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                fileobj = archive.extractfile(member)
                if fileobj is not None:
                    result[member.name] = fileobj.read().decode("utf8")
    return result


def get_compress_file_ext(method: str) -> str:
    if method != "gz":
        raise ValueError(f"Unsupported compression method: {method}")
    return "tar.gz"


def get_compress_method_from_ext(ext: str) -> str | None:
    """Recognize both ``.tar.gz`` and ``.gz`` suffixes."""
    return "gz" if ext in {".tar.gz", ".gz"} else None
