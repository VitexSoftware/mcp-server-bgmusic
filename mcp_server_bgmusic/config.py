"""Settings read from the environment. None of them is a secret."""

import logging
import os
from pathlib import Path

logger = logging.getLogger("mcp-server-bgmusic")


def _number(name: str, raw: str | None, default: int, low: int, high: int) -> int:
    if not (raw or "").strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        value = low - 1
    if not low <= value <= high:
        logger.warning("%s must be a whole number from %d to %d; using %d", name, low, high, default)
        return default
    return value


READ_ONLY = os.environ.get("MCP_SERVER_BGMUSIC_READ_ONLY", "").strip().lower() in ("1", "true", "yes", "on")
OUTPUT_DIR = Path(
    os.environ.get("MCP_SERVER_BGMUSIC_OUTPUT_DIR") or Path.home() / ".local/share/mcp-server-bgmusic"
).expanduser()
MEDIA_ROOT = Path(os.environ.get("MCP_SERVER_BGMUSIC_MEDIA_ROOT") or Path.home()).expanduser()
MAX_DURATION = _number("MCP_SERVER_BGMUSIC_MAX_DURATION", os.environ.get("MCP_SERVER_BGMUSIC_MAX_DURATION"), 180, 1, 900)
MAX_STORAGE_MB = _number("MCP_SERVER_BGMUSIC_MAX_STORAGE_MB", os.environ.get("MCP_SERVER_BGMUSIC_MAX_STORAGE_MB"), 2048, 10, 1_000_000)
MAX_INLINE_KB = _number("MCP_SERVER_BGMUSIC_MAX_INLINE_KB", os.environ.get("MCP_SERVER_BGMUSIC_MAX_INLINE_KB"), 512, 1, 16_384)
FFMPEG_TIMEOUT = _number("MCP_SERVER_BGMUSIC_FFMPEG_TIMEOUT", os.environ.get("MCP_SERVER_BGMUSIC_FFMPEG_TIMEOUT"), 120, 5, 3600)
