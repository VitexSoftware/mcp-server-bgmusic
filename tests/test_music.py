"""The sound itself: length, loudness, loops, reproducibility, pitch."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_server_bgmusic import compose, synth  # noqa: E402


@pytest.mark.parametrize("style", compose.STYLES)
@pytest.mark.parametrize("loop", [True, False])
def test_every_style(style, loop):
    track = compose.compose(style, 5, seed=3, energy=0.8, loop=loop)
    audio = track.audio
    assert audio.shape == (5 * 48000, 2) and np.isfinite(audio).all()
    assert np.abs(audio).max() <= synth.CEILING + 1e-6
    assert track.loudness == pytest.approx(-16, abs=0.5)
    if loop:  # the seam is no bigger a step than the music makes anyway
        steps = np.abs(np.diff(audio, axis=0)).max(axis=1)
        assert np.abs(audio[0] - audio[-1]).max() <= np.quantile(steps, 0.999) + 0.01
    else:
        assert np.abs(audio[-1]).max() < 1e-3


def test_loop_keeps_the_tail_of_its_last_notes():
    """A loop starts with the ringing of its end, a plain track starts from silence."""
    looped = compose.compose("ambient", 5, seed=3, loop=True).audio
    plain = compose.compose("ambient", 5, seed=3, loop=False).audio
    early = slice(0, 480)  # 10 ms, before the first chord has faded in
    assert np.sqrt(np.mean(looped[early] ** 2)) > 3 * np.sqrt(np.mean(plain[early] ** 2))


@pytest.mark.parametrize("duration,bpm,expected", [(5, 96, (8, 96)), (5, 100, (8, 96)), (60, 120, (120, 120)), (0.5, 60, (1, 120))])
def test_tempo_fits_the_length(duration, bpm, expected):
    assert compose.fit_tempo(duration, bpm) == pytest.approx(expected)


def test_seed_decides():
    def render(seed):
        return compose.compose("lofi", 4, seed=seed).audio
    assert np.array_equal(render(1), render(1))
    assert not np.array_equal(render(1), render(2))


@pytest.mark.parametrize("duration", [0.5, 1.37, 3.3333, 7.77])
@pytest.mark.parametrize("loop", [True, False])
def test_odd_lengths(duration, loop):
    assert len(compose.compose("dub", duration, seed=1, loop=loop).audio) == round(duration * 48000)


@pytest.mark.parametrize("instrument", synth.INSTRUMENTS)
def test_instruments_are_in_tune(instrument):
    wave = synth.note(instrument, 57, 1000)  # A3 = 220 Hz
    mono = wave if wave.ndim == 1 else wave.sum(axis=1)
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1 << 18))
    freqs = np.fft.rfftfreq(1 << 18, 1 / 48000)
    near = (freqs > 190) & (freqs < 250)
    assert abs(1200 * np.log2(freqs[near][np.argmax(spectrum[near])] / 220)) < 12  # cents


def test_scales_hold():
    track = compose.compose("corporate", 9, key="C", scale="major", seed=5)
    assert track.key == "C" and set("".join(track.progression)) <= set("CDEFGABm")


def test_loudness_reference():
    """BS.1770: a stereo 997 Hz sine at -20 dBFS peak reads -20 LUFS."""
    t = np.arange(48000 * 5) / 48000
    sine = np.repeat((0.1 * np.sin(2 * np.pi * 997 * t))[:, None], 2, axis=1).astype(np.float32)
    assert synth.loudness(sine) == pytest.approx(-20, abs=0.1)
