---
name: background-music
description: Compose instrumental background music with the mcp-server-bgmusic MCP server and put it under videos. Use when a user wants music for a video, presentation, podcast, game or loop, without samples or licensing trouble.
---

# Background music

1. Pick a style. `list_styles` describes them: lofi, ambient, cinematic, corporate, synthwave, dub, chiptune, cyberhippy.
2. Call `generate_music`.
   - For a video on the server's disk pass `video_path`; the track then has exactly its length. Otherwise pass `duration_seconds`.
   - Under speech: `melody=false`, `energy` 0.2-0.4, `loudness_lufs=-28`.
   - For a clip that repeats (social media, game): `loop=true`, format wav, flac or ogg.
   - Leave `bpm` out unless the user asks. The tempo is nudged so that bars fill the length exactly; report the `bpm` you get back.
3. If the user does not like it, change `seed` for another composition, or keep the `seed` and change `energy`, `key` or `scale`.
   With the same seed and settings the music is identical.
4. `add_music_to_video` writes a new video. `original_audio`: `duck` keeps speech on top, `mix` plays both, `replace` drops it.
   For a looping clip use `fade_out_seconds=0`. A video longer than the track limit: generate a loop, it repeats.

You cannot hear the result. Say what you generated (style, tempo, key, length, file) and let the user judge the sound.

Paths are on the machine where the server runs. If the user is elsewhere, use `include_audio=true`: a file over
the size limit comes as an MP3 preview, so never generate it again in another format. Or read the resource `bgmusic://tracks/{track_id}`.

The server never deletes anything. When the storage limit is reached, ask the user to clean the output directory.
