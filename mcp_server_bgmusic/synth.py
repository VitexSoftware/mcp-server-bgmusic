"""Instruments and audio processing in plain NumPy (no samples, no models).

Every instrument returns float32 audio at SAMPLE_RATE, mono ``(n,)`` or stereo
``(n, 2)``, including its release tail. Rendered notes are cached, because
background music repeats the same few notes many times.
"""

from functools import lru_cache

import numpy as np

SAMPLE_RATE = 48_000
TABLE_SIZE = 4096
TAU = 2 * np.pi


def midi_to_hz(note: float) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def _time(seconds: float) -> np.ndarray:
    return np.arange(max(1, int(seconds * SAMPLE_RATE)), dtype=np.float32) / SAMPLE_RATE


def _envelope(n: int, attack: float, release: float) -> np.ndarray:
    """Raised-cosine attack and release (seconds), flat between them."""
    env = np.ones(n, dtype=np.float32)
    a = min(n // 2, max(1, int(attack * SAMPLE_RATE)))
    r = min(n - a, max(1, int(release * SAMPLE_RATE)))
    env[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    env[n - r:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(1, r + 1) / r)
    return env


@lru_cache(maxsize=512)
def _table(shape: str, harmonics: int, slope: float) -> np.ndarray:
    """One band-limited cycle; harmonic k has amplitude 1 / k**slope."""
    k = np.arange(1, harmonics + 1)
    amps = 1.0 / k ** slope
    if shape == "square":
        amps = np.where(k % 2 == 1, amps, 0)
    elif shape == "pulse":  # 25 % duty cycle
        amps = amps * np.sin(np.pi * k * 0.25)
    spectrum = np.zeros(TABLE_SIZE // 2 + 1, dtype=complex)
    spectrum[1:harmonics + 1] = -0.5j * amps * TABLE_SIZE
    wave = np.fft.irfft(spectrum, TABLE_SIZE).astype(np.float32)
    wave /= np.abs(wave).max()
    return np.append(wave, wave[0])


def _osc(freq: float, phase: np.ndarray, shape: str = "saw", slope: float = 1.0, cutoff: float = 18_000) -> np.ndarray:
    """Wavetable oscillator; ``phase`` is in cycles."""
    harmonics = int(np.clip(min(cutoff, 0.45 * SAMPLE_RATE) / freq, 1, 256))
    table = _table(shape, harmonics, slope)
    position = (phase % 1.0) * TABLE_SIZE
    index = position.astype(np.int32)
    np.clip(index, 0, TABLE_SIZE - 1, out=index)
    fraction = (position - index).astype(np.float32)
    return table[index] * (1 - fraction) + table[index + 1] * fraction


def _phase(freq: float, t: np.ndarray, start: float = 0.0) -> np.ndarray:
    return freq * t.astype(np.float64) + start


def _epiano(freq, dur):
    t = _time(dur + 0.35)
    body = np.sin(TAU * _phase(freq, t) + 1.1 * np.exp(-3.5 * t) * np.sin(TAU * _phase(freq, t)))
    tine = 0.12 * np.exp(-14 * t) * np.sin(TAU * _phase(min(freq * 7, 9000), t))
    tremolo = 1 + 0.12 * np.sin(TAU * 4.6 * t)
    return (body + tine) * np.exp(-1.1 * t) * tremolo * _envelope(len(t), 0.004, 0.35) * 0.55


def _keys(freq, dur):
    t = _time(dur + 0.5)
    out = np.zeros_like(t)
    for k in range(1, 13):
        partial = freq * k * np.sqrt(1 + 0.0004 * k * k)
        if partial > 16_000:
            break
        out += np.exp(-(0.9 + 0.55 * k) * t) * np.sin(TAU * _phase(partial, t)).astype(np.float32) / k ** 1.35
    return out * _envelope(len(t), 0.003, 0.45) * 0.42


def _pluck(freq, dur):
    t = _time(min(dur, 1.2) + 0.5)
    out = np.zeros_like(t)
    for k in range(1, 15):
        if freq * k > 16_000:
            break
        amp = abs(np.sin(np.pi * k * 0.22)) / k
        out += amp * np.exp(-(3 + 1.6 * k) * t) * np.sin(TAU * _phase(freq * k, t)).astype(np.float32)
    return out * _envelope(len(t), 0.002, 0.3) * 0.75


def _bell(freq, dur):
    t = _time(dur + 1.8)
    mod = 1.6 * np.exp(-2.2 * t) * np.sin(TAU * _phase(freq * 3.5, t))
    return np.sin(TAU * _phase(freq, t) + mod) * np.exp(-1.9 * t) * _envelope(len(t), 0.004, 0.6) * 0.4


def _wide(freq, dur, slope, cutoff, attack, release, vibrato):
    """Detuned stereo saw ensemble for pads and strings."""
    t = _time(dur + release)
    wobble = vibrato * np.sin(TAU * 5.1 * t) / (TAU * 5.1)
    sides = []
    for detunes, start in (((-0.0031, 0.0007, 0.0042), 0.13), ((-0.0044, -0.0009, 0.0029), 0.58)):
        side = np.zeros_like(t)
        for i, detune in enumerate(detunes):
            f = freq * (1 + detune)
            side += _osc(freq, _phase(f, t, start + 0.37 * i) + f * wobble, "saw", slope, cutoff)
        sides.append(side)
    return np.stack(sides, axis=1) * _envelope(len(t), attack, release)[:, None] * 0.24


def _pad(freq, dur):
    return _wide(freq, dur, 1.7, 3500, min(0.7, dur * 0.4), 1.2, 0.0)


def _strings(freq, dur):
    return _wide(freq, dur, 1.25, 7000, min(0.35, dur * 0.4), 0.8, 0.004)


def _bass(freq, dur):
    t = _time(dur + 0.08)
    out = np.sin(TAU * _phase(freq, t)) + 0.35 * np.exp(-5 * t) * np.sin(TAU * _phase(2 * freq, t))
    out = out + 0.12 * np.exp(-9 * t) * np.sin(TAU * _phase(3 * freq, t))
    return np.tanh(1.3 * out) * np.exp(-0.7 * t) * _envelope(len(t), 0.006, 0.08) * 0.75


def _synthbass(freq, dur):
    t = _time(dur + 0.05)
    phase = _phase(freq, t)
    bright = np.exp(-11 * t)
    out = _osc(freq, phase, "saw", 1.0, 2600) * bright + _osc(freq, phase, "saw", 1.3, 420) * (1 - bright)
    return (out + 0.5 * np.sin(TAU * phase)) * _envelope(len(t), 0.003, 0.05) * 0.5


def _lead(freq, dur):
    t = _time(dur + 0.25)
    wobble = 0.006 * np.clip(t * 3 - 0.6, 0, 1) * np.sin(TAU * 5.4 * t) / (TAU * 5.4)
    out = sum(_osc(freq, _phase(freq * d, t, s) + freq * wobble, "saw", 1.25, 5000) for d, s in ((0.998, 0), (1.003, 0.4)))
    return out * _envelope(len(t), 0.02, 0.25) * 0.3


def _chip(freq, dur):
    t = _time(dur)
    return _osc(freq, _phase(freq, t), "pulse") * np.exp(-2.5 * t) * _envelope(len(t), 0.002, 0.02) * 0.4


def _chipbass(freq, dur):
    t = _time(dur)
    return _osc(freq, _phase(freq, t), "square", 1.6, 3000) * _envelope(len(t), 0.002, 0.02) * 0.5


def _skank(freq, dur):
    t = _time(min(dur, 0.16) + 0.06)
    out = _osc(freq, _phase(freq, t), "square", 1.3, 4500) + 0.6 * np.sin(TAU * _phase(freq * 2, t))
    return out * np.exp(-9 * t) * _envelope(len(t), 0.003, 0.06) * 0.4


def _sitar(freq, dur):
    """Plucked string; the bridge makes a buzz that slides down through the harmonics."""
    t = _time(dur + 1.2)
    phase = _phase(freq, t) - 0.02 * freq * (1 - np.exp(-45 * t)) / 45  # starts slightly flat, settles in 50 ms
    centre = 4 + 18 * np.exp(-2.5 * t)
    out = np.zeros_like(t)
    for k in range(1, 31):
        if freq * k > 16_000:
            break
        buzz = 0.3 * np.exp(-(((k - centre) / 3) ** 2)) * np.exp(-1.6 * t)
        amp = np.exp(-(1.2 + 0.35 * k) * t) / k ** 1.1 + buzz / k ** 0.4
        out += (amp * np.sin(TAU * k * phase)).astype(np.float32)
    return out * _envelope(len(t), 0.002, 0.5) * 0.4


def _drone(freq, dur):
    """Didgeridoo-like: a vowel formant that opens and closes four times per note."""
    t = _time(dur + 0.25)
    formant = 520 + 330 * np.sin(TAU * (4 * t / dur - 0.25))
    out = np.zeros_like(t)
    for k in range(1, 25):
        if freq * k > 1800:
            break
        amp = (0.3 + 2 * np.exp(-(((freq * k - formant) / 170) ** 2))) / k
        out += (amp * np.sin(TAU * _phase(freq * k, t))).astype(np.float32)
    return out * _envelope(len(t), 0.25, 0.25) * 0.5


def _acid(freq, dur, cutoff):
    """Saw through a resonant low-pass whose cutoff drops quickly after the attack."""
    t = _time(dur + 0.03)
    sweep = cutoff * (1 + 2.2 * np.exp(-16 * t))
    out = np.zeros_like(t)
    for k in range(1, 65):
        if freq * k > 9000:
            break
        ratio = (freq * k / sweep) ** 2
        out += (np.sin(TAU * _phase(freq * k, t)) / k / np.sqrt((1 - ratio) ** 2 + ratio / 20)).astype(np.float32)
    return np.tanh(0.7 * out) * np.exp(-6 * t) * _envelope(len(t), 0.004, 0.03) * 0.5


INSTRUMENTS = {
    "epiano": _epiano, "keys": _keys, "pluck": _pluck, "bell": _bell, "pad": _pad, "strings": _strings,
    "bass": _bass, "synthbass": _synthbass, "lead": _lead, "chip": _chip, "chipbass": _chipbass, "skank": _skank,
    "sitar": _sitar, "drone": _drone, "acid_dark": lambda f, d: _acid(f, d, 380), "acid": lambda f, d: _acid(f, d, 750),
    "acid_bright": lambda f, d: _acid(f, d, 1400),
}


@lru_cache(maxsize=256)
def note(instrument: str, midi: int, duration_ms: int) -> np.ndarray:
    wave = INSTRUMENTS[instrument](midi_to_hz(midi), duration_ms / 1000).astype(np.float32)
    wave.setflags(write=False)
    return wave


def _noise(seconds: float, low: float, high: float, seed: int) -> np.ndarray:
    """Band-limited noise with smooth band edges, RMS about 0.3."""
    n = max(64, int(seconds * SAMPLE_RATE))
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1 / SAMPLE_RATE), 1e-3)
    spectrum *= 1 / np.sqrt((1 + (low / f) ** 6) * (1 + (f / high) ** 6))
    out = np.fft.irfft(spectrum, n)
    return (out / (np.sqrt(np.mean(out ** 2)) + 1e-12) * 0.3).astype(np.float32)


def _kick(low=46, drop=110, decay=9.0, seconds=0.45, click=0.25):
    t = _time(seconds)
    phase = low * t + drop / 32 * (1 - np.exp(-32 * t))
    tick = click * _noise(seconds, 1500, 6000, 1)[:len(t)] * np.exp(-220 * t)
    return (np.sin(TAU * phase) * np.exp(-decay * t) + tick) * _envelope(len(t), 0.001, 0.05)


def _snare(tone=190, noise_low=1200, decay=17, seconds=0.32, body=0.5):
    t = _time(seconds)
    drum = body * np.sin(TAU * (tone * t + 1.2 * (1 - np.exp(-40 * t)))) * np.exp(-24 * t)
    return (drum + 1.5 * _noise(seconds, noise_low, 9000, 2)[:len(t)] * np.exp(-decay * t)) * _envelope(len(t), 0.001, 0.04) * 0.8


def _hat(decay, seconds, seed=3):
    t = _time(seconds)
    return _noise(seconds, 7500, 15000, seed)[:len(t)] * np.exp(-decay * t) * _envelope(len(t), 0.001, 0.02)


def _clap():
    t = _time(0.3)
    bursts = sum(np.where(t >= d, np.exp(-160 * np.maximum(t - d, 0)), 0) for d in (0, 0.011, 0.023))
    tail = np.where(t >= 0.03, np.exp(-20 * np.maximum(t - 0.03, 0)), 0)
    return _noise(0.3, 900, 5500, 4)[:len(t)] * (0.6 * bursts + tail) * _envelope(len(t), 0.001, 0.05) * 1.2


def _rim():
    t = _time(0.09)
    return (np.sin(TAU * 820 * t) + 0.6 * np.sin(TAU * 1730 * t)) * np.exp(-65 * t) * _envelope(len(t), 0.0005, 0.02) * 0.6


DRUMS = {
    "kick": lambda: _kick(),
    "softkick": lambda: _kick(44, 70, 10, 0.4, 0.08),
    "boom": lambda: _kick(34, 60, 2.6, 1.8, 0.12),
    "snare": lambda: _snare(),
    "softsnare": lambda: _snare(170, 800, 20, 0.28, 0.4) * 0.8,
    "bigsnare": lambda: _snare(160, 700, 8, 0.6, 0.7),
    "clap": _clap,
    "rim": _rim,
    "hat": lambda: _hat(75, 0.09),
    "openhat": lambda: _hat(13, 0.35),
    "shaker": lambda: _noise(0.1, 5000, 11000, 5) * _envelope(int(0.1 * SAMPLE_RATE), 0.035, 0.06) * 0.7,
    "crash": lambda: _hat(2.4, 2.2, 6),
}


@lru_cache(maxsize=None)
def drum(name: str) -> np.ndarray:
    wave = np.asarray(DRUMS[name](), dtype=np.float32)
    wave.setflags(write=False)
    return wave


@lru_cache(maxsize=1)
def reverb_ir() -> np.ndarray:
    """Stereo impulse response: decaying noise that gets darker, 20 ms pre-delay."""
    seconds = 2.4
    t = _time(seconds)
    pre = int(0.02 * SAMPLE_RATE)
    sides = []
    for seed in (11, 12):
        tail = _noise(seconds, 180, 2500, seed) * np.exp(-2.6 * t) + 0.6 * _noise(seconds, 2000, 8000, seed + 10) * np.exp(-6 * t)
        tail *= _envelope(len(t), 0.004, 0.3)
        sides.append(np.concatenate([np.zeros(pre, np.float32), tail / np.sqrt(np.sum(tail ** 2))]))
    return np.stack(sides, axis=1).astype(np.float32)


def convolve(signal: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Overlap-add FFT convolution of ``(n, 2)`` audio, cut to n samples."""
    size = 1 << max(16, (2 * len(ir)).bit_length())
    block = size - len(ir) + 1
    out = np.zeros_like(signal)
    for channel in range(2):  # contiguous channels transform much faster than interleaved ones
        source = np.ascontiguousarray(signal[:, channel])
        response = np.fft.rfft(ir if ir.ndim == 1 else ir[:, channel], size).astype(np.complex64)
        for start in range(0, len(source), block):
            wet = np.fft.irfft(np.fft.rfft(source[start:start + block], size) * response, size)
            end = min(len(source), start + size)
            out[start:end, channel] += wet[:end - start].astype(np.float32)
    return out


@lru_cache(maxsize=1)
def _k_weighting_ir() -> np.ndarray:
    """Impulse response of the ITU-R BS.1770 K-weighting filters at 48 kHz."""
    n = 1 << 15
    z = np.exp(-1j * TAU * np.arange(n // 2 + 1) / n)
    shelf = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z ** 2) / (1 - 1.69065929318241 * z + 0.73248077421585 * z ** 2)
    highpass = (1 - 2 * z + z ** 2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z ** 2)
    return np.fft.irfft(shelf * highpass, n).astype(np.float32)


def loudness(audio: np.ndarray) -> float:
    """Integrated loudness in LUFS (BS.1770-4, gated 400 ms blocks)."""
    weighted = convolve(audio, _k_weighting_ir())
    hop = SAMPLE_RATE // 10
    if len(weighted) < 4 * hop:
        powers = np.array([np.mean(weighted ** 2, axis=0).sum()])
    else:
        count = len(weighted) // hop
        steps = (weighted[:count * hop] ** 2).reshape(count, hop, 2).mean(axis=1).sum(axis=1)
        powers = np.convolve(steps, np.ones(4) / 4, "valid")
    powers = powers[powers > 10 ** ((-70 + 0.691) / 10)]
    if not len(powers):
        return -70.0
    gated = powers[powers > 0.1 * powers.mean()]
    return float(-0.691 + 10 * np.log10(gated.mean()))


CEILING = 10 ** (-1.5 / 20)  # leaves headroom for inter-sample peaks and lossy encoders


def _soft_clip(audio: np.ndarray) -> np.ndarray:
    """Leave quiet samples alone and bend peaks smoothly below CEILING."""
    knee = 0.6 * CEILING
    room = CEILING - knee
    magnitude = np.abs(audio)
    return np.where(magnitude <= knee, audio, np.sign(audio) * (knee + room * np.tanh((magnitude - knee) / room))).astype(np.float32)


def master(audio: np.ndarray, target_lufs: float) -> tuple[np.ndarray, float]:
    """Bring audio to the target loudness; returns it with the reached LUFS."""
    current = loudness(audio)
    if current <= -70:
        return audio, current
    gain = 10 ** ((target_lufs - current) / 20)
    out = _soft_clip(audio * gain)
    reached = loudness(out)
    if abs(reached - target_lufs) > 0.2:  # the clipper took some level; correct once
        out = _soft_clip(audio * gain * 10 ** ((target_lufs - reached) / 20))
        reached = loudness(out)
    return out, reached
