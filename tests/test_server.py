"""Rules of MCP-SERVER-STANDARDS.md: annotations, read-only mode, manifest, safe errors."""

import ast
import asyncio
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp import Client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREFIX = "MCP_SERVER_BGMUSIC_"
MANIFEST = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
EXTENSION = MANIFEST["_meta"]["io.modelcontextprotocol.registry/publisher-provided"]["cz.vitexsoftware.mcp"]
SERVER_UUID = "9cc58126-0c64-48c6-a9f7-6bf8952dca0a"  # never change it


@pytest.fixture
def load(monkeypatch, tmp_path):
    def _load(**env):
        for name in list(os.environ):
            if name.startswith(PREFIX):
                monkeypatch.delenv(name)
        for name, value in {"OUTPUT_DIR": tmp_path / "out", "MEDIA_ROOT": tmp_path, **env}.items():
            monkeypatch.setenv(PREFIX + name, str(value))
        for name in ("config", "store", "media", "server"):
            module = importlib.reload(importlib.import_module(f"mcp_server_bgmusic.{name}"))
        return module
    return _load


def call(server, tool, **arguments):
    async def run():
        async with Client(server.mcp) as client:
            return await client.call_tool(tool, arguments, raise_on_error=False)
    return asyncio.run(run())


def text(result):
    return " ".join(getattr(c, "text", "") for c in result.content)


def test_every_tool_is_annotated(load):
    for tool in asyncio.run(load().mcp.list_tools()):
        assert tool.title and tool.title != tool.name and tool.description
        hints = tool.annotations
        assert None not in (hints.read_only_hint, hints.destructive_hint, hints.idempotent_hint, hints.open_world_hint)
        assert not (hints.read_only_hint and hints.destructive_hint)
        if tool.name.startswith(("get_", "list_", "search_")):
            assert hints.read_only_hint
        if "delete" in tool.name or "remove" in tool.name:
            assert hints.destructive_hint
        assert all(p.get("description") for p in tool.parameters.get("properties", {}).values())


def test_read_only_mode(load):
    tools = asyncio.run(load(READ_ONLY="true").mcp.list_tools())
    assert {t.name for t in tools} == {"list_styles", "list_tracks", "get_track"}
    assert all(t.annotations.read_only_hint for t in tools)


def test_manifest_matches_the_code(load):
    from mcp_server_bgmusic import __version__

    assert EXTENSION["uuid"] == SERVER_UUID
    assert MANIFEST["version"] == MANIFEST["packages"][0]["version"] == __version__
    tools = {t.name: t for t in asyncio.run(load().mcp.list_tools())}
    assert {t["name"] for t in EXTENSION["tools"]} == set(tools)
    for entry in EXTENSION["tools"]:
        assert entry["inputSchema"] == tools[entry["name"]].parameters
        assert entry["annotations"] == tools[entry["name"]].annotations.model_dump(by_alias=True, exclude_none=True)
    source = ast.parse((ROOT / "mcp_server_bgmusic/config.py").read_text())
    read = {n.args[0].value for n in ast.walk(source) if isinstance(n, ast.Call) and ast.unparse(n.func) == "os.environ.get"}
    assert read == {v["name"] for v in MANIFEST["packages"][0]["environmentVariables"]}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert all(re.search(rf"^\| `{name}` \|", readme, re.MULTILINE) for name in read)
    assert all(f"`{name}`" in readme for name in tools)


def test_manifest_validator():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("PYTHONPATH"), "/usr/lib/mcprack"])))
    if subprocess.run([sys.executable, "-c", "import mcprack.manifest"], env=env, capture_output=True).returncode:
        pytest.skip("mcprack is not installed")
    done = subprocess.run([sys.executable, "-m", "mcprack.manifest", "validate", str(ROOT / "server.json")],
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_choices_match_the_composer(load):
    from typing import get_args

    from mcp_server_bgmusic import compose
    server = load()
    assert set(get_args(server.Style)) == set(compose.STYLES)
    assert get_args(server.Key) == compose.KEYS
    assert set(get_args(server.Scale)) == set(compose.SCALES) == set(compose.PROGRESSIONS)


def test_generate_list_and_get(load, tmp_path):
    server = load()
    made = call(server, "generate_music", style="lofi", duration_seconds=5, bpm=96, seed=1, loop=True, title="../Kocour Kevin!")
    assert not made.is_error, text(made)
    track = made.structured_content
    path = Path(track["path"])
    assert path.parent == (tmp_path / "out").resolve() and path.name.startswith("kocour-kevin-")
    assert (track["bpm"], track["beats"], track["duration_seconds"]) == (96, 8, 5)
    assert path.stat().st_size == 44 + 5 * 48000 * 4
    assert call(server, "list_tracks").structured_content["tracks"][0]["track_id"] == track["track_id"]
    assert sorted(p.suffix for p in path.parent.iterdir()) == [".json", ".wav"]


def test_inline_audio_and_resource(load):
    server = load()
    made = call(server, "generate_music", style="dub", duration_seconds=1, include_audio=True)
    audio = [c for c in made.content if c.type == "audio"]
    assert len(audio) == 1 and audio[0].mime_type == "audio/wav"

    async def read():
        async with Client(server.mcp) as client:
            return await client.read_resource(f"bgmusic://tracks/{made.structured_content['track_id']}")
    assert asyncio.run(read())[0].blob == audio[0].data


def test_oversized_audio_without_ffmpeg(load, monkeypatch):
    server = load(MAX_INLINE_KB=100)
    monkeypatch.setattr(server.media.shutil, "which", lambda name: None)
    result = call(server, "generate_music", style="lofi", duration_seconds=2, include_audio=True)
    assert not result.is_error and "not attached" in text(result) and "FFmpeg is not installed" in text(result)
    assert all(c.type == "text" for c in result.content)


@pytest.mark.parametrize("arguments", [
    {}, {"duration_seconds": 0}, {"duration_seconds": 99999}, {"duration_seconds": 2, "style": "polka"},
    {"duration_seconds": 2, "video_path": "a.mp4"}, {"duration_seconds": 2, "loop": True, "fade_out_seconds": 1},
    {"duration_seconds": 2, "energy": 2}, {"video_path": "/etc/passwd"},
])
def test_bad_input_writes_nothing(load, tmp_path, arguments):
    assert call(load(), "generate_music", **{"style": "lofi", **arguments}).is_error
    assert not list(tmp_path.rglob("*.*"))


@pytest.mark.parametrize("track_id", ["../secret", "..", "a/b", "", "A"])
def test_track_id_cannot_leave_the_directory(load, tmp_path, track_id):
    (tmp_path / "secret.json").write_text("{}")
    assert call(load(), "get_track", track_id=track_id).is_error


def test_storage_limit(load, tmp_path):
    server = load(MAX_STORAGE_MB=10)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old.bin").write_bytes(bytes(10 * 2**20))
    result = call(server, "generate_music", style="lofi", duration_seconds=2)
    assert result.is_error and "MAX_STORAGE_MB" in text(result)


def test_internal_errors_are_masked(load, monkeypatch):
    server = load()

    def fail(*args, **kwargs):
        raise RuntimeError("private detail")
    monkeypatch.setattr(server, "_generate", fail)
    result = call(server, "generate_music", style="lofi", duration_seconds=2)
    assert result.is_error and "private detail" not in text(result)


def test_stdio_handshake_and_version(tmp_path):
    env = dict(os.environ, **{PREFIX + "OUTPUT_DIR": str(tmp_path), "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])})
    base = [sys.executable, "-m", "mcp_server_bgmusic"]
    assert subprocess.run([*base, "--version"], env=env, capture_output=True, text=True).stdout.startswith("mcp-server-bgmusic ")
    hello = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}
    with subprocess.Popen(base, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as process:
        process.stdin.write(json.dumps(hello) + "\n")
        process.stdin.flush()
        assert json.loads(process.stdout.readline())["result"]["serverInfo"]["name"] == "bgmusic"
        process.terminate()
