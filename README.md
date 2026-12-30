# mcp-server-bgmusic

MCP server that composes instrumental background music. Everything is synthesised on the CPU in
[NumPy](https://numpy.org/): no samples, no AI model, no network access. FFmpeg adds compressed formats, previews
and music under videos; the Debian package installs it, from source it is optional.

- **Exact length.** The tempo is nudged so that whole bars (or beats) fill the length: 2 bars at 96 BPM = 5.000 s.
- **Seamless loops.** Echo and reverb from the end flow into the start.
- **Set loudness.** Integrated loudness in LUFS (ITU-R BS.1770), peaks held at -1.5 dBFS.
- **Reproducible.** The same seed and settings give the same track.

Styles: `lofi`, `ambient`, `cinematic`, `corporate`, `synthwave`, `dub`, `chiptune`, `cyberhippy`.

## Installation

```sh
apt install mcp-server-bgmusic            # the server
apt install mcprack-mcp-server-bgmusic    # also registers it in the local mcprack
```

From source, Python 3.11 or newer: `pip install .`

A client without mcprack starts it over stdio:

```json
{"mcpServers": {"bgmusic": {"command": "/usr/bin/mcp-server-bgmusic"}}}
```

## Tools

| Tool | What it does | Class |
|---|---|---|
| `list_styles` | Styles, keys, scales and formats | READ_ONLY |
| `list_tracks` | Generated tracks, newest first | READ_ONLY |
| `get_track` | Settings, path and optionally the sound of one track | READ_ONLY |
| `generate_music` | Composes a track into a new file | CREATE |
| `add_music_to_video` | Puts a track under a video, into a new file; the picture is not re-encoded | CREATE |

The resource `bgmusic://tracks/{track_id}` returns the audio file for clients on another machine.

No tool overwrites or deletes files, so the mcprack companion package registers the server with all tools enabled.
All paths are on the machine where the server runs; under mcprack that means files the `mcprack` user can read.
The mcprack service runs with `ProtectHome=true` and `PrivateTmp=true`, so it sees neither `/home` nor your `/tmp`. Put
videos into `/var/lib/mcprack` (the default media root there), or set `MCP_SERVER_BGMUSIC_MEDIA_ROOT` to a readable
directory outside `/home`.

### Example

"Make a 5-second dub loop and put it under kevin.mp4":

```
generate_music(style="dub", video_path="kevin.mp4", loop=true)
add_music_to_video(video_path="kevin.mp4", track_id="dub-72bpm-1a2b3c4d", original_audio="replace", fade_out_seconds=0)
```

## Configuration

No variable is secret and none is required.

| Variable | Default | Meaning |
|---|---|---|
| `MCP_SERVER_BGMUSIC_READ_ONLY` | `false` | `true` offers only the `list_`/`get_` tools and writes no music |
| `MCP_SERVER_BGMUSIC_OUTPUT_DIR` | `~/.local/share/mcp-server-bgmusic` | Generated tracks and videos |
| `MCP_SERVER_BGMUSIC_MEDIA_ROOT` | home directory | Videos are read only from here and from the output directory |
| `MCP_SERVER_BGMUSIC_MAX_DURATION` | `180` | Longest track in seconds (1-900); memory use grows by about 4 MB per second |
| `MCP_SERVER_BGMUSIC_MAX_STORAGE_MB` | `2048` | New files are refused above this size of the output directory |
| `MCP_SERVER_BGMUSIC_MAX_INLINE_KB` | `512` | Largest audio attached to an answer or served as a resource. A bigger track is attached as an MP3 preview of 48-192 kbit/s that fits |
| `MCP_SERVER_BGMUSIC_FFMPEG_TIMEOUT` | `120` | Seconds for one FFmpeg run (5-3600) |

## Development

```sh
python3 -m pytest tests/
python3 -m mcprack.manifest sync server.json -- python3 -m mcp_server_bgmusic    # after changing tools
python3 -m mcprack.manifest validate server.json
```

`compose.py` holds the styles and the composition, `synth.py` the instruments, effects and mastering. A new style is one
`Style(...)` entry in `STYLES` plus its name in `Style` in `server.py`.

## License

MIT. The generated music contains no third-party material and the authors of this server claim no rights to it.
