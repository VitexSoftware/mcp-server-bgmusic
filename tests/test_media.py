"""FFmpeg: formats and videos."""

import base64
import importlib
import shutil
import subprocess
from pathlib import Path

import pytest

from test_server import call, load, text  # noqa: F401

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")


def ffmpeg(*arguments):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *arguments], check=True, stdin=subprocess.DEVNULL, capture_output=True)


def video(path, sound, seconds=3):
    tone = ["-f", "lavfi", "-i", f"sine=1000:d={seconds}"] if sound else []
    codec = ["-c:v", "libvpx", "-c:a", "libopus"] if path.suffix == ".webm" else ["-c:v", "mpeg4"]
    ffmpeg("-f", "lavfi", "-i", f"testsrc=s=64x64:r=16:d={seconds}", *tone, *codec, str(path))
    return path


def frames(path):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-f", "framemd5", "-"],
                          check=True, capture_output=True, text=True).stdout.splitlines()[-1].split()[-1]


@pytest.mark.parametrize("audio_format", ["wav", "flac", "mp3", "ogg", "m4a"])
def test_formats(load, audio_format):  # noqa: F811
    result = call(load(), "generate_music", style="chiptune", duration_seconds=2, audio_format=audio_format, include_audio=True)
    assert not result.is_error, text(result)
    path = Path(result.structured_content["path"])
    assert path.suffix == "." + audio_format and path.stat().st_size > 5000
    assert len(list(path.parent.iterdir())) == 2  # no temporary files left


@pytest.mark.parametrize("audio_format", ["wav", "flac"])
def test_oversized_audio_becomes_a_preview(load, tmp_path, audio_format):  # noqa: F811
    server = load(MAX_INLINE_KB=100)
    track = call(server, "generate_music", style="cyberhippy", duration_seconds=8, audio_format=audio_format).structured_content
    files = sorted((tmp_path / "out").iterdir())
    result = call(server, "get_track", track_id=track["track_id"], include_audio=True)
    audio = [c for c in result.content if c.type == "audio"]
    assert len(audio) == 1 and audio[0].mime_type == "audio/mpeg" and "MP3 preview" in text(result)
    data = base64.b64decode(audio[0].data)
    assert 40 * 1024 < len(data) <= 100 * 1024
    assert sorted((tmp_path / "out").iterdir()) == files  # get_track is read-only
    preview = tmp_path / "preview.mp3"
    preview.write_bytes(data)
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(preview), "-f", "s16le", "-ac", "1", "-ar", "48000", "-"],
                         check=True, capture_output=True).stdout
    assert len(pcm) / 96000 == pytest.approx(8, abs=0.1)


def test_no_preview_when_it_would_sound_too_poor(load):  # noqa: F811
    result = call(load(MAX_INLINE_KB=10), "generate_music", style="lofi", duration_seconds=5, include_audio=True)
    assert not result.is_error and "not attached" in text(result)
    assert all(c.type == "text" for c in result.content)


@pytest.mark.parametrize("name,sound,mode,expected", [
    ("a.mp4", True, "duck", "duck"), ("b.mkv", True, "mix", "mix"), ("c.webm", True, "replace", "replace"), ("d.mp4", False, "duck", "none"),
])
def test_music_under_video(load, tmp_path, name, sound, mode, expected):  # noqa: F811
    server = load()
    source = video(tmp_path / name, sound)
    before = source.read_bytes()
    made = call(server, "generate_music", style="lofi", video_path=str(source), loop=True)
    assert not made.is_error, text(made)
    assert made.structured_content["duration_seconds"] == pytest.approx(3, abs=0.03)
    short = call(server, "generate_music", style="lofi", duration_seconds=1, loop=True).structured_content
    result = call(server, "add_music_to_video", video_path=name, track_id=short["track_id"], original_audio=mode)
    assert not result.is_error, text(result)
    data = result.structured_content
    assert data["original_audio"] == expected and data["music_repeated"]
    media = importlib.import_module("mcp_server_bgmusic.media")
    duration, has_audio = media.probe(Path(data["path"]))
    assert has_audio and duration == pytest.approx(3, abs=0.07)
    assert frames(data["path"]) == frames(source) and source.read_bytes() == before


def test_disguised_playlist_is_refused(load, tmp_path):  # noqa: F811
    video(tmp_path / "real.mp4", False)
    (tmp_path / "list.mp4").write_text("#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\nhttp://127.0.0.1:9/x.ts\n#EXT-X-ENDLIST\n")
    (tmp_path / "concat.mp4").write_text(f"ffconcat version 1.0\nfile {tmp_path}/real.mp4\n")
    server = load()
    for name in ("list.mp4", "concat.mp4"):
        assert call(server, "generate_music", style="lofi", video_path=name).is_error


def test_symlink_out_of_the_root_is_refused(load, tmp_path):  # noqa: F811
    root = tmp_path / "root"
    root.mkdir()
    (root / "link.mp4").symlink_to(video(tmp_path / "outside.mp4", False))
    result = call(load(MEDIA_ROOT=root), "generate_music", style="lofi", video_path="link.mp4")
    assert result.is_error and "MEDIA_ROOT" in text(result)
