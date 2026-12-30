"""Composition: turns a style, key, length and seed into a finished track.

The tempo is nudged so that a whole number of bars fills the requested length
exactly (2 bars at 96 BPM = 5.000 s). That is what makes seamless loops and
clean endings possible at any length.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from . import synth
from .synth import SAMPLE_RATE

KEYS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
}
# Chord roots as scale degrees (0 = tonic), one per bar. No diminished chords.
PROGRESSIONS = {
    "major": ((0, 4, 5, 3), (0, 5, 3, 4), (3, 0, 4, 5), (0, 2, 3, 4)),
    "minor": ((0, 5, 2, 6), (0, 3, 5, 4), (0, 6, 5, 6), (0, 5, 3, 4)),
    "dorian": ((0, 3, 0, 3), (0, 6, 3, 0), (0, 2, 3, 6)),
    "mixolydian": ((0, 6, 3, 0), (0, 3, 6, 0), (0, 4, 6, 3)),
}
TAIL_SECONDS = 4.0


@dataclass(frozen=True)
class Style:
    description: str
    bpm: float
    scale: str
    chords: str                       # chord instrument
    chord_steps: tuple                # 16th steps where chords are struck
    chord_length: float               # beats
    bass: str
    bass_steps: tuple                 # (step, length in beats, 0 = root / 1 = fifth / 2 = octave)
    melody: str
    drums: dict = field(default_factory=dict)        # name -> ((step, gain), ...)
    extra_drums: dict = field(default_factory=dict)  # added when energy >= 0.6
    pad: str = ""                     # sustained layer under the chords
    drone: str = ""                   # tonic held through all chords
    arp: tuple = ()                   # arpeggio instruments, dark to bright; the track sweeps through them and back
    arp_octave: int = 1               # relative to the chords
    arp_sixteenths: bool = False      # 16ths at any energy, otherwise only when energy >= 0.6
    melody_octave: int = 2            # relative to the root below middle C
    sevenths: bool = False
    swing: float = 0.0                # share of a 16th that off 16ths are late
    reverb: float = 0.2
    echo: float = 0.0
    pump: float = 0.0                 # how much the kick ducks the music
    crackle: float = 0.0
    levels: dict = field(default_factory=dict)


def _hits(steps, gain=1.0):
    return tuple((s, gain) for s in steps)


STYLES = {
    "lofi": Style(
        "Relaxed lo-fi hip hop: electric piano, soft swung drums, vinyl crackle", 78, "dorian",
        "epiano", (0, 10), 2.2, "bass", ((0, 1.4, 0), (7, 0.5, 0), (10, 1.2, 1)), "epiano",
        {"softkick": ((0, 1), (7, 0.6), (10, 0.85)), "softsnare": _hits((4, 12)), "hat": tuple((s, 0.7 if s % 4 else 1) for s in range(0, 16, 2))},
        {"hat": ((3, 0.4), (11, 0.4)), "rim": ((15, 0.4),)},
        sevenths=True, swing=0.28, reverb=0.16, pump=0.25, crackle=1.0,
    ),
    "ambient": Style(
        "Calm beatless pads with sparse bells, good under narration", 62, "major",
        "pad", (0,), 4.0, "bass", ((0, 3.8, 0),), "bell", reverb=0.55, echo=0.25, sevenths=True,
        levels={"bass": 0.55, "melody": 0.6},
    ),
    "cinematic": Style(
        "Dramatic strings with a low pulse and deep booms", 84, "minor",
        "strings", (0,), 4.0, "synthbass", tuple((s, 0.4, 0) for s in range(0, 16, 2)), "keys",
        {"boom": ((0, 1), (10, 0.55))}, {"boom": ((6, 0.45),), "bigsnare": ((12, 0.5),), "shaker": _hits(range(0, 16, 2), 0.6)},
        reverb=0.42, levels={"bass": 0.6, "chords": 1.1},
    ),
    "corporate": Style(
        "Optimistic and tidy: piano, plucked arpeggio, light claps; for product videos", 112, "major",
        "keys", (0, 6, 12), 1.4, "bass", ((0, 1.4, 0), (6, 1.4, 0), (12, 0.9, 1)), "bell",
        {"softkick": _hits((0, 8)), "clap": _hits((4, 12), 0.55), "shaker": _hits(range(0, 16, 2), 0.8)},
        {"softkick": _hits((4, 12), 0.8), "openhat": _hits((2, 6, 10, 14), 0.4)},
        pad="pad", arp=("pluck",), reverb=0.25, echo=0.12, levels={"melody": 0.6},
    ),
    "synthwave": Style(
        "Retro eighties synths: driving bass, arpeggio, gated snare", 96, "minor",
        "pad", (0,), 4.0, "synthbass", tuple((s, 0.42, 2 if s % 4 == 2 else 0) for s in range(0, 16, 2)), "lead",
        {"kick": _hits((0, 8)), "bigsnare": _hits((4, 12), 0.75), "hat": _hits(range(0, 16, 2), 0.8)},
        {"kick": _hits((4, 12), 0.9), "hat": _hits(range(1, 16, 2), 0.5), "openhat": _hits((14,), 0.6)},
        arp=("pluck",), reverb=0.25, echo=0.22, pump=0.45, levels={"chords": 1.2},
    ),
    "dub": Style(
        "Laid-back reggae dub: off-beat skank, heavy bass, one-drop drums, long echoes", 72, "minor",
        "skank", (2, 6, 10, 14), 0.2, "bass", ((0, 0.9, 0), (6, 0.45, 0), (8, 0.7, 1), (11, 0.45, 2), (14, 0.45, 0)), "bell",
        {"kick": _hits((8,)), "rim": _hits((8,), 0.9), "hat": tuple((s, 0.9 if s % 4 == 2 else 0.5) for s in range(0, 16, 2))},
        {"rim": ((3, 0.4), (13, 0.45)), "openhat": ((14, 0.4),)},
        swing=0.12, reverb=0.25, echo=0.5, levels={"chords": 1.5, "melody": 0.7},
    ),
    "chiptune": Style(
        "Playful 8-bit game music: pulse-wave arpeggios and square bass", 138, "major",
        "", (), 0, "chipbass", tuple((s, 0.4, 2 if s % 8 == 6 else 0) for s in range(0, 16, 2)), "chip",
        {"kick": _hits((0, 8), 0.8), "snare": _hits((4, 12), 0.6), "hat": _hits(range(2, 16, 4), 0.8)},
        {"hat": _hits(range(0, 16, 2), 0.5)}, arp=("chip",), arp_sixteenths=True, reverb=0.05, echo=0.1,
        levels={"bass": 0.5, "arp": 1.5, "melody": 1.4},
    ),
    "cyberhippy": Style(
        "Psychedelic dub: sitar over a didgeridoo-like drone, bubbling acid line, skank and long echoes", 72, "dorian",
        "skank", (2, 6, 10, 14), 0.2, "bass", ((0, 0.9, 0), (6, 0.45, 0), (8, 0.7, 1), (11, 0.45, 2), (14, 0.45, 0)), "sitar",
        {"kick": _hits((0, 8)), "rim": _hits((8,), 0.9), "hat": tuple((s, 0.9 if s % 4 == 2 else 0.5) for s in range(0, 16, 2))},
        {"kick": _hits((4, 12), 0.8), "shaker": _hits(range(1, 16, 2), 0.6), "openhat": ((14, 0.4),)},
        pad="pad", drone="drone", arp=("acid_dark", "acid", "acid_bright"), arp_octave=-1, arp_sixteenths=True, melody_octave=1,
        swing=0.12, reverb=0.3, echo=0.4, pump=0.2, levels={"melody": 1.5, "arp": 1.7, "pad": 0.6},
    ),
}

LEVELS = {"chords": 0.5, "pad": 0.22, "drone": 0.3, "bass": 0.5, "arp": 0.32, "melody": 0.38, "drums": 0.65}
DRUM_PAN = {"hat": 0.25, "openhat": 0.25, "shaker": -0.3, "rim": -0.2}
DRUM_GAIN = {"hat": 0.55, "openhat": 0.45, "shaker": 0.55, "crash": 0.4, "snare": 0.7, "softsnare": 0.75, "bigsnare": 0.7, "rim": 0.7, "clap": 0.7}


@dataclass
class Track:
    audio: np.ndarray      # (n, 2) float32
    bpm: float
    beats: int
    key: str
    scale: str
    progression: list
    loudness: float


def fit_tempo(duration: float, bpm: float) -> tuple[int, float]:
    """(beats, bpm) near ``bpm`` that fill ``duration`` exactly.

    Whole 4/4 bars when that moves the tempo by at most 15 %, otherwise whole beats.
    """
    beats = 4 * max(1, round(duration * bpm / 240))
    if abs(beats * 60 / duration / bpm - 1) > 0.15:
        beats = max(1, round(duration * bpm / 60))
    return beats, beats * 60 / duration


class _Mixer:
    """Stereo buses with a tail that is long enough for releases and echoes."""

    def __init__(self, length: int):
        size = length + int(TAIL_SECONDS * SAMPLE_RATE)
        self.length = length
        self.music = np.zeros((size, 2), np.float32)
        self.low = np.zeros((size, 2), np.float32)     # bass and drums: kept dry
        self.reverb = np.zeros((size, 2), np.float32)
        self.echo = np.zeros((size, 2), np.float32)

    def add(self, wave, start, gain, pan=0.0, bus="music", reverb=0.0, echo=0.0):
        if not 0 <= start < self.length:
            return
        end = min(len(self.music), start + len(wave))
        part = wave[:end - start]
        if part.ndim == 1:
            part = part[:, None]
        angle = (pan + 1) * math.pi / 4
        part = part * np.array([math.cos(angle), math.sin(angle)], np.float32) * np.float32(gain * math.sqrt(2))
        getattr(self, bus)[start:end] += part
        if reverb:
            self.reverb[start:end] += part * np.float32(reverb)
        if echo:
            self.echo[start:end] += part * np.float32(echo)


def _voicing(pitches, previous, centre):
    """Place chord tones close to the previous chord, or around ``centre``."""
    if not previous:
        return sorted(centre + (p - centre + 6) % 12 - 6 for p in pitches)
    middle = 0.5 * sum(previous) / len(previous) + 0.5 * centre
    return sorted(int(p + 12 * round((middle - p) / 12)) for p in pitches)


def _layers(bar: int, bars: int, energy: float, loop: bool) -> dict:
    """Which layers play in a bar: an intro and a break keep long tracks moving."""
    on = {"drums": energy >= 0.2, "extra": energy >= 0.6, "arp": energy >= 0.3, "melody": True}
    if bars >= 12:
        if bar < 4 and not loop:
            on.update(drums=False, melody=False)
        elif bar < 4:
            on.update(melody=False)
        elif (bar // 8) % 4 == 3:  # break in every fourth 8-bar section
            on.update(drums=False, extra=False)
        elif (bar // 4) % 4 == 2:
            on.update(melody=False)
    return on


def compose(style: str, duration: float, *, bpm=None, key=None, scale=None, energy=0.5, seed=0,
            melody=True, loop=False, fade_in=0.0, fade_out=None, target_lufs=-16.0) -> Track:
    """Render a track. The same arguments always give the same audio."""
    spec = STYLES[style]
    rng = np.random.default_rng(seed)
    key = key or KEYS[int(rng.integers(12))]
    scale = scale or spec.scale
    beats, bpm = fit_tempo(duration, bpm or spec.bpm)
    length = round(duration * SAMPLE_RATE)
    beat = length / beats
    bars = math.ceil(beats / 4)
    ending = not loop and bars >= 4 and beats % 4 == 0  # last bar: a held tonic chord
    level = {name: value * spec.levels.get(name, 1.0) for name, value in LEVELS.items()}

    options = PROGRESSIONS[scale]
    progression = options[int(rng.integers(len(options)))]
    steps = SCALES[scale]
    root = 48 + KEYS.index(key)

    def pitch(degree):
        return root + 12 * (degree // 7) + steps[degree % 7]

    mix = _Mixer(length)
    kicks = []

    def at(bar, step, human=0.0):
        late = spec.swing if step % 2 or (spec.swing > 0.2 and step % 4 == 2) else 0.0
        jitter = abs(rng.normal(0, human)) * SAMPLE_RATE if human else 0
        return int((bar * 4 + (step + late) / 4) * beat + jitter)

    def play(instrument, midi, beats_long, *args, **kwargs):
        milliseconds = max(30, round(beats_long * beat / SAMPLE_RATE * 1000))
        mix.add(synth.note(instrument, int(midi), milliseconds), *args, **kwargs)

    # A two-bar rhythm that the melody keeps repeating, so that it sounds like a tune.
    density = 0.25 + 0.25 * energy
    motif = [[s for s in range(0, 16, 2) if rng.random() < density * (1.5 if s % 4 == 0 else 0.8)] or [0] for _ in range(2)]
    contour = [int(v) for v in rng.integers(-2, 3, 32)]
    arp_order = [int(v) for v in rng.permutation(4)] if rng.random() < 0.5 else [0, 1, 2, 3]
    voicing, position, used = [], 0, []

    for bar in range(bars):
        last = ending and bar == bars - 1
        degree = 0 if last else progression[bar % len(progression)]
        used.append(degree)
        on = _layers(bar, bars, energy, loop)
        tones = [pitch(degree + d) for d in ((0, 2, 4, 6) if spec.sevenths and not last else (0, 2, 4))]
        voicing = _voicing(tones, voicing, 60)
        bar_beats = min(4, beats - bar * 4)

        def inside(step):
            return step < bar_beats * 4

        # Chords and the sustained pad below them
        if spec.chords:
            for step in ((0,) if last else spec.chord_steps):
                if not inside(step):
                    continue
                long = 4.0 if last else min(spec.chord_length, 4 - step / 4)
                hit = at(bar, step, 0.004)
                for i, midi in enumerate(voicing):
                    play(spec.chords, midi, long, hit + int(i * 0.006 * SAMPLE_RATE), level["chords"] * (0.9 + 0.1 * rng.random()),
                         pan=0.25 * (i / max(1, len(voicing) - 1) * 2 - 1), reverb=spec.reverb, echo=spec.echo * (0.8 if spec.chords == "skank" else 0.3))
        if spec.pad:
            for midi in voicing:
                play(spec.pad, midi, 4.0, at(bar, 0), level["pad"], reverb=spec.reverb)

        if spec.drone:
            play(spec.drone, root - 12, bar_beats, at(bar, 0), level["drone"], reverb=spec.reverb)

        # Bass around E1-D#2
        low = 28 + (pitch(degree) - 28) % 12
        for step, long, kind in (((0, 4.0, 0),) if last else spec.bass_steps):
            if inside(step):
                play(spec.bass, low + (0, 7, 12)[kind], long, at(bar, step), level["bass"], bus="low")

        # Arpeggio over two octaves
        if spec.arp and on["arp"] and not last:
            notes = [m + 12 * spec.arp_octave for m in voicing[:3]] + [voicing[0] + 12 * (spec.arp_octave + 1)]
            sweep = 1 - abs(2 * (bar + 0.5) / bars - 1)  # 0 at both ends of the track, 1 in the middle
            instrument = spec.arp[min(len(spec.arp) - 1, int(sweep * len(spec.arp)))]
            for i, step in enumerate(range(0, 16, 1 if energy >= 0.6 or spec.arp_sixteenths else 2)):
                if inside(step):
                    play(instrument, notes[arp_order[i % 4]], 0.3, at(bar, step, 0.002), level["arp"] * (1.0 if step % 4 == 0 else 0.75),
                         pan=0.4 * math.sin(i * 1.3), reverb=spec.reverb, echo=spec.echo)

        # Melody: chord tones on the beat, neighbouring scale tones between them
        if melody and on["melody"] and not last:
            rhythm = motif[bar % 2]
            for i, step in enumerate(rhythm):
                if not inside(step):
                    continue
                position = int(np.clip(position + contour[(bar % 2) * 16 + i], -3, 7))
                candidate = position
                if step % 4 == 0:
                    candidate = min((degree + d + 7 * o for d in (0, 2, 4) for o in range(-2, 2)), key=lambda c: abs(c - position))
                    position = candidate
                following = rhythm[i + 1] if i + 1 < len(rhythm) else 16
                play(spec.melody, pitch(candidate) + 12 * spec.melody_octave, min(1.5, (following - step) / 4), at(bar, step, 0.005),
                     level["melody"] * (0.8 + 0.2 * rng.random()), pan=-0.12, reverb=spec.reverb * 1.3, echo=spec.echo)

        # Drums
        if on["drums"] and spec.drums:
            volume = level["drums"] * (0.55 + 0.45 * energy)
            if last:
                hits = [(next(iter(spec.drums)), 0, 1.0)]
            else:
                hits = [(name, s, g) for name, pattern in spec.drums.items() for s, g in pattern]
                if on["extra"]:
                    hits += [(name, s, g) for name, pattern in spec.extra_drums.items() for s, g in pattern]
                if on["extra"] and bars >= 8 and bar % 8 == 0:
                    hits.append(("crash", 0, 1.0))
            for name, step, gain in hits:
                if not inside(step):
                    continue
                start = at(bar, step)
                if "kick" in name:
                    kicks.append(start)
                mix.add(synth.drum(name), start, volume * gain * DRUM_GAIN.get(name, 1.0) * (0.92 + 0.08 * rng.random()),
                        pan=DRUM_PAN.get(name, 0.0), bus="low", reverb=0.0 if "kick" in name else 0.35 * spec.reverb)

    audio = _finish(mix, spec, beat, kicks, rng, loop)
    if loop:
        fade_in = fade_out = 0.0
    elif fade_out is None:
        fade_out = min(2.0, duration * 0.15)
    audio, reached = synth.master(_fade(audio, fade_in, fade_out), target_lufs)
    return Track(audio, bpm, beats, key, scale, [_chord_name(root, steps, d) for d in used[:4]], reached)


def _finish(mix, spec, beat, kicks, rng, loop):
    """Echo, reverb, pumping and crackle; then fold the tail back for loops."""
    if spec.echo:
        delay = int(0.75 * beat)
        for tap in range(1, 6):
            shift = tap * delay
            if shift >= len(mix.echo):
                break
            wet = mix.echo[:-shift] * np.float32(0.55 ** (tap - 1))
            balance = np.array([1.0, 0.45] if tap % 2 else [0.45, 1.0], np.float32)
            mix.music[shift:] += wet * balance
            mix.reverb[shift:] += wet * np.float32(0.2)
    mix.music += synth.convolve(mix.reverb, synth.reverb_ir())
    if spec.pump and kicks:
        shape_length = int(min(0.28 * SAMPLE_RATE, beat))
        x = np.arange(shape_length) / shape_length
        dip = (1 - spec.pump * np.sin(np.pi * np.minimum(1, x * 8) / 2) * (1 - x) ** 1.5).astype(np.float32)[:, None]
        for start in kicks:
            part = mix.music[start:start + shape_length]
            part *= dip[:len(part)]
    audio = mix.music
    audio += mix.low
    if spec.crackle:
        n = mix.length
        clicks = np.zeros((n, 2), np.float32)
        count = max(1, int(n / SAMPLE_RATE * 9))
        clicks[rng.integers(0, n, count), rng.integers(0, 2, count)] = rng.normal(0, 0.05, count) * spec.crackle
        kernel = np.exp(-np.arange(48) / 7, dtype=np.float32) * np.cos(np.arange(48) * 0.7, dtype=np.float32)
        clicks = synth.convolve(clicks, kernel)
        clicks += (rng.standard_normal((n, 2), np.float32) * np.float32(0.0012 * spec.crackle))
        audio[:n] += clicks

    # The end of the tail must be silent before it is folded or cut.
    closing = int(0.25 * SAMPLE_RATE)
    audio[-closing:] *= np.linspace(1, 0, closing, dtype=np.float32)[:, None]
    n = mix.length
    if not loop:
        return audio[:n].copy()
    out = audio[:n].copy()
    for start in range(n, len(audio), n):  # a loop shorter than the tail wraps repeatedly
        part = audio[start:start + n]
        out[:len(part)] += part
    return out


def _fade(audio, fade_in, fade_out):
    for seconds, fading_in in ((fade_in, True), (fade_out, False)):
        n = min(len(audio), int((seconds or 0) * SAMPLE_RATE))
        if n:
            curve = (0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)).astype(np.float32)[:, None]
            if fading_in:
                audio[:n] *= curve
            else:
                audio[-n:] *= curve[::-1]
    return audio


def _chord_name(root, steps, degree):
    def semitone(d):
        return 12 * (d // 7) + steps[d % 7]

    third = semitone(degree + 2) - semitone(degree)
    return KEYS[(root + semitone(degree)) % 12] + ("m" if third == 3 else "")
