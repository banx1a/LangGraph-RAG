from pathlib import Path


def source_name(value) -> str:
    """Return the filename from a Windows or POSIX source path."""
    text = str(value or "unknown").replace("\\", "/")
    return Path(text).name or "unknown"
