"""Audio files, and FFmpeg for compressed formats and videos."""

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from . import config
from .store import StoreError
from .synth import SAMPLE_RATE

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm")
ENCODERS = {
    "flac": ["-c:a", "flac"],
    "mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
    "ogg": ["-c:a", "libvorbis", "-q:a", "6"],
    "m4a": ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"],
}
PREVIEW_KBPS = (192, 160, 128, 96, 80, 64, 48)
# A "video" may really be a playlist that points to other files or to the network,
# so only real containers and local files are allowed.
SAFE_INPUT = ["-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm"]


def _run(command: list[str]) -> bytes:
    program = shutil.which(command[0])
    if not program:
        raise StoreError("FFmpeg is not installed on the server. Install the ffmpeg package, or use the wav format.")
    try:
        # stdin must not be inherited: it carries the MCP protocol.
        done = subprocess.run([program, *command[1:]], stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=config.FFMPEG_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise StoreError(f"FFmpeg did not finish in {config.FFMPEG_TIMEOUT} s (MCP_SERVER_BGMUSIC_FFMPEG_TIMEOUT).") from None
    if done.returncode:
        reason = (done.stderr.decode(errors="replace").strip().splitlines() or ["unknown error"])[-1]
        raise StoreError(f"FFmpeg failed: {reason[:300]}")
    return done.stdout


def write_wav(path: Path, audio: np.ndarray) -> None:
    """16-bit stereo WAV with triangular dither."""
    rng = np.random.default_rng(0)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        for start in range(0, len(audio), SAMPLE_RATE * 10):
            block = audio[start:start + SAMPLE_RATE * 10]
            dither = rng.random(block.shape, np.float32) - rng.random(block.shape, np.float32)
            out.writeframes(np.clip(np.round(block * 32767 + dither), -32768, 32767).astype("<i2").tobytes())


def write_audio(target: Path, audio: np.ndarray, audio_format: str, title: str) -> None:
    """Write ``target`` completely or not at all."""
    raw = target.with_name(target.name + ".part.wav")
    encoded = target.with_name(target.stem + ".part." + audio_format)
    try:
        write_wav(raw, audio)
        if audio_format == "wav":
            raw.replace(target)
            return
        _run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), *ENCODERS[audio_format], "-metadata", f"title={title}", str(encoded)])
        encoded.replace(target)
    finally:
        raw.unlink(missing_ok=True)
        encoded.unlink(missing_ok=True)


def mp3_preview(source: Path, duration: float, max_bytes: int) -> tuple[bytes, int] | None:
    """(MP3 data, kbit/s) that fits into max_bytes, or None when it would sound too poor. Writes no file."""
    for rate in PREVIEW_KBPS:
        if duration * rate * 1000 / 8 * 1.02 + 2048 > max_bytes:  # room for padding and headers
            continue
        data = _run(["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:a:0", "-map_metadata", "-1",
                     "-c:a", "libmp3lame", "-b:a", f"{rate}k", "-f", "mp3", "pipe:1"])
        if len(data) <= max_bytes:
            return data, rate
    return None


def resolve_video(raw: str) -> Path:
    """A video file inside MEDIA_ROOT or the output directory; symlinks are resolved first."""
    allowed = [config.MEDIA_ROOT.resolve(), config.OUTPUT_DIR.resolve()]
    try:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = allowed[0] / path
        path = path.resolve()
        inside = any(path.is_relative_to(root) for root in allowed)
        if inside and path.suffix.lower() in VIDEO_SUFFIXES and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    raise StoreError(
        f"No usable video at that path. It must be an existing {', '.join(s[1:] for s in VIDEO_SUFFIXES)} file on the "
        "machine where this server runs, inside MCP_SERVER_BGMUSIC_MEDIA_ROOT."
    )


def probe(video: Path) -> tuple[float, bool]:
    """(duration in seconds, has audio) of a video."""
    data = json.loads(_run([
        "ffprobe", "-v", "error", *SAFE_INPUT, "-show_entries", "format=duration:stream=codec_type,duration", "-of", "json", str(video),
    ]))
    streams = data.get("streams", [])
    pictures = [s for s in streams if s.get("codec_type") == "video"]
    if not pictures:
        raise StoreError("The file has no video stream.")
    try:
        duration = float(pictures[0].get("duration") or data["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        raise StoreError("The length of the video cannot be determined.") from None
    if not 0 < duration < 86_400:
        raise StoreError("The length of the video cannot be determined.")
    return duration, any(s.get("codec_type") == "audio" for s in streams)


def add_music(video: Path, music: Path, target: Path, *, original_audio: str, volume_db: float, fade_out: float) -> tuple[float, str]:
    """Copy the picture, lay the music under it. Returns (duration, what happened to the original sound)."""
    duration, has_audio = probe(video)
    mode = original_audio if has_audio else "none"
    fade = min(fade_out, duration)
    chain = f"[1:a]volume={volume_db}dB,aresample=48000,aformat=channel_layouts=stereo,atrim=0:{duration:.6f}"
    if fade > 0:
        chain += f",afade=t=out:st={duration - fade:.6f}:d={fade:.6f}"
    voice = "[0:a:0]aresample=48000,aformat=channel_layouts=stereo,apad"
    limiter = "alimiter=limit=0.89:level=0:latency=1"
    if mode == "mix":
        chain += f"[m];{voice}[v];[m][v]amix=inputs=2:normalize=0:duration=first,{limiter}[a]"
    elif mode == "duck":
        chain += (f"[m];{voice},asplit[v][key];[m][key]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[low];"
                  f"[low][v]amix=inputs=2:normalize=0:duration=first,{limiter}[a]")
    else:
        chain += "[a]"
    codec = ["-c:a", "libopus", "-b:a", "160k"] if target.suffix == ".webm" else ["-c:a", "aac", "-b:a", "192k"]
    faststart = ["-movflags", "+faststart"] if target.suffix in (".mp4", ".mov") else []
    partial = target.with_name(target.stem + ".part" + target.suffix)
    try:
        _run(["ffmpeg", "-v", "error", "-y", *SAFE_INPUT, "-i", str(video), "-stream_loop", "-1", "-i", str(music),
              "-filter_complex", chain, "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", *codec, *faststart,
              "-t", f"{duration:.6f}", str(partial)])
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return duration, mode
