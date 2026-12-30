"""MCP tools for composing background music."""

import asyncio
import base64
import logging
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ResourceError, ToolError
from fastmcp.resources import ResourceContent, ResourceResult
from fastmcp.tools import ToolResult
from mcp.types import AudioContent, TextContent, ToolAnnotations
from pydantic import Field

from . import __version__, compose, config, media, store
from .store import StoreError

logging.basicConfig(level=logging.INFO, stream=sys.stderr)  # stdout carries the MCP protocol
logger = logging.getLogger("mcp-server-bgmusic")

# Everything happens on the server's own disk, hence no open world. No tool overwrites or deletes anything.
READ_ONLY_ANNOTATIONS = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
CREATE_ANNOTATIONS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)

mcp = FastMCP(
    "bgmusic",
    version=__version__,
    mask_error_details=True,
    instructions=(
        "Composes instrumental background music locally in NumPy, without samples or an AI model. "
        "Pick a style with list_styles, call generate_music, then optionally add_music_to_video. "
        "Pass video_path to generate_music to match the length of a video exactly."
    ),
)
_render_slot = asyncio.Semaphore(1)  # rendering needs hundreds of MB; one at a time

Style = Literal["lofi", "ambient", "cinematic", "corporate", "synthwave", "dub", "chiptune", "cyberhippy"]
Key = Literal["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
Scale = Literal["major", "minor", "dorian", "mixolydian"]
AudioFormat = Literal["wav", "flac", "mp3", "ogg", "m4a"]
TrackId = Annotated[str, Field(description="Track ID returned by generate_music or list_tracks", pattern=store.TRACK_ID)]


def _audio_blocks(track: dict) -> list:
    """The sound itself for the client; a file too big for the model's context becomes an MP3 preview."""
    limit = config.MAX_INLINE_KB * 1024
    if track["size_bytes"] <= limit:
        return [_audio(Path(track["path"]).read_bytes(), track["format"])]
    size = f"the file has {track['size_bytes'] // 1024} KiB and the limit is {config.MAX_INLINE_KB} KiB"
    try:
        preview = media.mp3_preview(Path(track["path"]), track["duration_seconds"], limit)
    except StoreError as exc:  # the track itself is fine, so this is not an error of the tool
        return [TextContent(type="text", text=f"Audio not attached: {size}. No preview: {exc}")]
    if preview is None:
        return [TextContent(type="text", text=f"Audio not attached: {size}, too little even for an MP3 preview. Use the path.")]
    data, rate = preview
    return [TextContent(type="text", text=f"Attached is an MP3 preview ({rate} kbit/s): {size}. The full quality is at the path."),
            _audio(data, "mp3")]


def _audio(data: bytes, audio_format: str) -> AudioContent:
    return AudioContent(type="audio", data=base64.b64encode(data).decode(), mimeType=store.MIME_TYPES[audio_format])


async def _track_result(track: dict, include_audio: bool) -> ToolResult:
    return _result(track, _describe(track), await asyncio.to_thread(_audio_blocks, track) if include_audio else None)


def _result(data: dict, text: str, extra: list | None = None) -> ToolResult:
    return ToolResult(content=[TextContent(type="text", text=text), *(extra or [])], structured_content=data)


def _describe(track: dict) -> str:
    return (
        f"{track['track_id']}: {track['style']}, {track['duration_seconds']:g} s, {track['bpm']:g} BPM, "
        f"{track['key']} {track['scale']}, {'loop, ' if track['loop'] else ''}{track['loudness_lufs']:g} LUFS, seed {track['seed']}\n"
        f"File: {track['path']}"
    )


@mcp.tool(
    title="List Music Styles",
    description="List the available music styles with their default tempo and scale, plus the supported keys, scales and formats.",
    annotations=READ_ONLY_ANNOTATIONS,
)
def list_styles() -> dict:
    return {
        "styles": [{"name": name, "description": s.description, "default_bpm": s.bpm, "default_scale": s.scale}
                   for name, s in compose.STYLES.items()],
        "keys": list(compose.KEYS),
        "scales": list(compose.SCALES),
        "formats": list(store.MIME_TYPES),
        "max_duration_seconds": config.MAX_DURATION,
    }


@mcp.tool(
    title="List Generated Tracks",
    description="List previously generated tracks, newest first, with their settings and file paths.",
    annotations=READ_ONLY_ANNOTATIONS,
)
async def list_tracks(
    limit: Annotated[int, Field(description="Maximum number of tracks to return", ge=1, le=100)] = 20,
) -> dict:
    try:
        tracks = await asyncio.to_thread(store.listing)
    except StoreError as exc:
        raise ToolError(str(exc)) from None
    return {"total": len(tracks), "tracks": tracks[:limit]}


@mcp.tool(
    title="Get Track",
    description="Get the settings and file path of one generated track, optionally with the sound itself.",
    annotations=READ_ONLY_ANNOTATIONS,
    output_schema=None,
)
async def get_track(
    track_id: TrackId,
    include_audio: Annotated[bool, Field(description="Attach the audio to the answer; a file over the size limit is attached as an MP3 preview")] = False,
) -> ToolResult:
    try:
        track = await asyncio.to_thread(store.get, track_id)
        return await _track_result(track, include_audio)
    except StoreError as exc:
        raise ToolError(str(exc)) from None


@mcp.resource(
    "bgmusic://tracks/{track_id}",
    name="track_audio",
    title="Track Audio",
    description="The audio file of a generated track, up to MCP_SERVER_BGMUSIC_MAX_INLINE_KB.",
)
async def track_audio(track_id: str) -> ResourceResult:
    try:
        track = store.get(track_id)
    except StoreError as exc:
        raise ResourceError(str(exc)) from None
    if track["size_bytes"] > config.MAX_INLINE_KB * 1024:
        raise ResourceError(f"The track is larger than {config.MAX_INLINE_KB} KiB; use its file path.")
    return ResourceResult([ResourceContent(Path(track["path"]).read_bytes(), mime_type=store.MIME_TYPES[track["format"]])])


def _generate(duration: float, audio_format: str, title: str | None, settings: dict) -> dict:
    # Uncompressed size: an upper bound for every format, and for the temporary file.
    store.check_space(int(duration * compose.SAMPLE_RATE) * 4)
    track = compose.compose(duration=duration, **settings)
    label = title or f"{settings['style']}-{track.bpm:.0f}bpm"
    track_id = store.new_id(label)
    path = store.output_dir() / f"{track_id}.{audio_format}"
    media.write_audio(path, track.audio, audio_format, label)
    store.save_metadata(track_id, {
        "track_id": track_id, "title": label, "style": settings["style"], "format": audio_format,
        "duration_seconds": round(len(track.audio) / compose.SAMPLE_RATE, 6),
        "bpm": round(track.bpm, 3), "beats": track.beats, "key": track.key, "scale": track.scale,
        "progression": track.progression, "energy": settings["energy"], "melody": settings["melody"],
        "loop": settings["loop"], "loudness_lufs": round(track.loudness, 1), "seed": settings["seed"],
        "created": datetime.now(timezone.utc).isoformat(),
    })
    return store.get(track_id)


async def generate_music(
    style: Annotated[Style, Field(description="Music style; list_styles describes them")],
    duration_seconds: Annotated[float | None, Field(description="Exact length in seconds. Required unless video_path is given", ge=0.5, le=config.MAX_DURATION)] = None,
    video_path: Annotated[str | None, Field(description="Take the length from this video (mp4, mov, mkv, webm) on the server's disk instead of duration_seconds", max_length=4096)] = None,
    bpm: Annotated[float | None, Field(description="Wished tempo. It is nudged so that whole bars or beats fill the length exactly; default depends on the style", ge=40, le=200)] = None,
    key: Annotated[Key | None, Field(description="Root note; chosen by the seed when omitted")] = None,
    scale: Annotated[Scale | None, Field(description="Scale: major is bright, minor is serious; default depends on the style")] = None,
    energy: Annotated[float, Field(description="0 = calm and sparse without drums, 0.5 = normal, 1 = dense and driving", ge=0, le=1)] = 0.5,
    melody: Annotated[bool, Field(description="Include a lead melody. Turn it off for music under speech")] = True,
    loop: Annotated[bool, Field(description="Make the end flow into the start seamlessly, without fades. Use wav, flac or ogg for gapless looping")] = False,
    fade_in_seconds: Annotated[float, Field(description="Fade-in length; not available with loop", ge=0, le=30)] = 0,
    fade_out_seconds: Annotated[float | None, Field(description="Fade-out length; default up to 2 s; not available with loop", ge=0, le=30)] = None,
    loudness_lufs: Annotated[float, Field(description="Integrated loudness: -16 for music alone, about -28 under speech", ge=-40, le=-10)] = -16,
    audio_format: Annotated[AudioFormat, Field(description="File format; everything but wav needs FFmpeg on the server")] = "wav",
    title: Annotated[str | None, Field(description="Name used for the file and its metadata", min_length=1, max_length=100)] = None,
    seed: Annotated[int | None, Field(description="The same seed and settings give the same music; random when omitted", ge=0, le=2**32 - 1)] = None,
    include_audio: Annotated[bool, Field(description="Attach the audio to the answer; a file over the size limit is attached as an MP3 preview")] = False,
) -> ToolResult:
    if (duration_seconds is None) == (video_path is None):
        raise ToolError("Give either duration_seconds or video_path.")
    if loop and (fade_in_seconds or fade_out_seconds):
        raise ToolError("A seamless loop cannot have fades. Leave them out or set loop to false.")
    try:
        if video_path is not None:
            video = media.resolve_video(video_path)
            duration_seconds, _ = await asyncio.to_thread(media.probe, video)
            if not 0.5 <= duration_seconds <= config.MAX_DURATION:
                raise ToolError(
                    f"The video is {duration_seconds:.1f} s long; a track can have 0.5 to {config.MAX_DURATION} s. "
                    "For a longer video generate a loop and let add_music_to_video repeat it.")
        settings = {
            "style": style, "bpm": bpm, "key": key, "scale": scale, "energy": energy, "melody": melody, "loop": loop,
            "fade_in": fade_in_seconds, "fade_out": fade_out_seconds, "target_lufs": loudness_lufs,
            "seed": secrets.randbelow(2**32) if seed is None else seed,
        }
        async with _render_slot:
            track = await asyncio.to_thread(_generate, duration_seconds, audio_format, title, settings)
        return await _track_result(track, include_audio)
    except StoreError as exc:
        raise ToolError(str(exc)) from None
    except OSError as exc:
        logger.error("Writing a track failed: %s", exc)
        raise ToolError(f"The track cannot be written to the output directory ({exc.strerror}).") from None


async def add_music_to_video(
    video_path: Annotated[str, Field(description="Video (mp4, mov, mkv, webm) on the server's disk", min_length=1, max_length=4096)],
    track_id: TrackId,
    original_audio: Annotated[Literal["duck", "mix", "replace"], Field(description="duck = lower the music while the original sound is loud, mix = play both, replace = drop the original sound")] = "duck",
    music_volume_db: Annotated[float, Field(description="Volume change of the music in dB, e.g. -12 under speech", ge=-60, le=12)] = 0,
    fade_out_seconds: Annotated[float, Field(description="Fade the music out at the end of the video; use 0 for videos that loop", ge=0, le=30)] = 1,
) -> ToolResult:
    def work():
        video = media.resolve_video(video_path)
        track = store.get(track_id)
        store.check_space(video.stat().st_size)
        target = store.output_dir() / f"{store.new_id(video.stem + '-music')}{video.suffix.lower()}"
        duration, mode = media.add_music(video, Path(track["path"]), target, original_audio=original_audio,
                                         volume_db=music_volume_db, fade_out=fade_out_seconds)
        return {"path": str(target), "duration_seconds": round(duration, 3), "size_bytes": target.stat().st_size,
                "track_id": track_id, "original_audio": mode, "music_repeated": duration > track["duration_seconds"] + 0.05}

    try:
        async with _render_slot:
            data = await asyncio.to_thread(work)
    except StoreError as exc:
        raise ToolError(str(exc)) from None
    except OSError as exc:
        logger.error("Writing a video failed: %s", exc)
        raise ToolError(f"The video cannot be read or written ({exc.strerror}).") from None
    note = " The video had no sound of its own." if data["original_audio"] == "none" else ""
    return _result(data, f"Video with music, {data['duration_seconds']:g} s: {data['path']}{note}")


if not config.READ_ONLY:
    mcp.tool(
        generate_music,
        title="Generate Background Music",
        description=(
            "Compose instrumental background music and save it as a new audio file on the server. The length is exact to the "
            "sample. Returns the file path, track ID, tempo, key, chords and seed. A three-minute track takes about 15 seconds."
        ),
        annotations=CREATE_ANNOTATIONS,
        output_schema=None,
    )
    mcp.tool(
        add_music_to_video,
        title="Add Music To Video",
        description=(
            "Lay a generated track under a video and save the result as a new video file in the output directory; the original "
            "video is not changed and the picture is not re-encoded. A track shorter than the video repeats. Needs FFmpeg."
        ),
        annotations=CREATE_ANNOTATIONS,
        output_schema=None,
    )


def main() -> None:
    mcp.run(transport="stdio", show_banner=False)
