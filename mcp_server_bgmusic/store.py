"""Finished tracks on disk: an audio file plus a JSON file with its metadata."""

import json
import os
import re
import secrets
from pathlib import Path

from . import config

TRACK_ID = r"^[a-z0-9][a-z0-9-]{0,79}$"
MIME_TYPES = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg", "ogg": "audio/ogg", "m4a": "audio/mp4"}


class StoreError(Exception):
    """A problem worth telling the user about, in words that are safe to show."""


def output_dir() -> Path:
    try:
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StoreError(f"The output directory cannot be created ({exc.strerror}). Set MCP_SERVER_BGMUSIC_OUTPUT_DIR.") from None
    return config.OUTPUT_DIR.resolve()


def new_id(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:60].strip("-")
    return f"{slug or 'track'}-{secrets.token_hex(4)}"


def check_space(needed: int) -> None:
    used = sum(p.stat().st_size for p in output_dir().iterdir() if p.is_file())
    if used + needed > config.MAX_STORAGE_MB * 1024 * 1024:
        raise StoreError(
            f"The output directory holds {used // 2**20} MiB and this file would exceed the limit of "
            f"{config.MAX_STORAGE_MB} MiB. Delete old files there or raise MCP_SERVER_BGMUSIC_MAX_STORAGE_MB."
        )


def save_metadata(track_id: str, data: dict) -> None:
    target = output_dir() / f"{track_id}.json"
    partial = target.with_suffix(".json.part")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(partial, target)


def _read(path: Path) -> dict | None:
    """Metadata of one track, or None when the pair is damaged or foreign."""
    try:
        if path.is_symlink() or path.stat().st_size > 64 * 1024:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        audio = path.with_suffix("." + data["format"])
        if data["track_id"] != path.stem or data["format"] not in MIME_TYPES or audio.is_symlink() or not audio.is_file():
            return None
        return {**data, "path": str(audio), "size_bytes": audio.stat().st_size}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def get(track_id: str) -> dict:
    if not re.fullmatch(TRACK_ID, track_id):
        raise StoreError("Invalid track_id.")
    data = _read(output_dir() / f"{track_id}.json")
    if data is None:
        raise StoreError(f"No track {track_id!r}. Use list_tracks to see the available ones.")
    return data


def listing() -> list[dict]:
    """All tracks, newest first."""
    found = [data for path in output_dir().glob("*.json") if (data := _read(path))]
    return sorted(found, key=lambda d: str(d.get("created", "")), reverse=True)
