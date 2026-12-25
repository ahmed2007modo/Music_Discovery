"""Deterministic original audio synthesis for the built-in catalog.

Every catalog song has a compact recipe in ``data/audio_recipes.json``. The
recipe is rendered on demand into a real 16-bit PCM WAV file under
``user_data/audio/`` using only NumPy and SoundFile. No copyrighted sound
recordings, downloads or pretrained models are involved: the 100 modern
originals are algorithmic compositions, and the 100 public-domain classics
are original synthesized performances of public-domain compositions.

Because the audio is real, both the DJ engine and the catalog's measured
feature tables analyze actual waveforms rather than hand-authored numbers.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from app.config import SETTINGS, Settings
from app.models import CAMELOT_TO_KEY

CATALOG_SAMPLE_RATE = 22050
RECIPES_FILENAME = "audio_recipes.json"

_PITCH_TO_SEMITONE = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
_MAJOR_PROGRESSION = (0, 4, 5, 3)
_MINOR_PROGRESSION = (0, 5, 2, 6)

STYLES = (
    "electronic",
    "dream_pop",
    "neo_soul",
    "jazz",
    "ambient",
    "funk_disco",
    "classical",
    "ragtime",
)


@dataclass(frozen=True)
class AudioRecipe:
    """Compact deterministic recipe for one original synthesized track."""

    bpm: float
    camelot: str
    style: str
    seed: int
    energy: float = 0.65
    intro_level: float = 0.45
    outro_level: float = 0.72
    duration_sec: float = 14.0
    title: str = ""

    @classmethod
    def from_dict(cls, payload: dict) -> "AudioRecipe":
        return cls(
            bpm=float(payload["bpm"]),
            camelot=str(payload["camelot"]),
            style=str(payload["style"]),
            seed=int(payload["seed"]),
            energy=float(payload.get("energy", 0.65)),
            intro_level=float(payload.get("intro_level", 0.45)),
            outro_level=float(payload.get("outro_level", 0.72)),
            duration_sec=float(payload.get("duration_sec", 14.0)),
            title=str(payload.get("title", "")),
        )

    def to_dict(self) -> dict:
        return asdict(self)


class CatalogAudioError(ValueError):
    """Raised when a catalog audio recipe cannot be rendered."""


_recipe_lock = threading.RLock()
_recipe_cache: dict[Path, dict[str, AudioRecipe]] = {}


def recipes_path(settings: Settings = SETTINGS) -> Path:
    return settings.data_dir / RECIPES_FILENAME


def load_recipes(settings: Settings = SETTINGS) -> dict[str, AudioRecipe]:
    """Load and cache the song_id -> recipe map from ``data/audio_recipes.json``."""

    path = recipes_path(settings)
    with _recipe_lock:
        cached = _recipe_cache.get(path)
        if cached is not None:
            return cached
        if not path.is_file():
            _recipe_cache[path] = {}
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise CatalogAudioError(f"{path} must contain a JSON object")
        recipes = {
            str(song_id): AudioRecipe.from_dict(payload)
            for song_id, payload in raw.items()
            if isinstance(payload, dict)
        }
        _recipe_cache[path] = recipes
        return recipes


def clear_recipe_cache() -> None:
    with _recipe_lock:
        _recipe_cache.clear()


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _scale_notes(camelot: str) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    if camelot not in CAMELOT_TO_KEY:
        raise CatalogAudioError(f"Unknown Camelot code {camelot!r}")
    tonic, mode = CAMELOT_TO_KEY[camelot]
    root = _PITCH_TO_SEMITONE[tonic]
    if mode == "major":
        return root, _MAJOR_SCALE, _MAJOR_PROGRESSION
    return root, _MINOR_SCALE, _MINOR_PROGRESSION


def _tone(
    freq: float,
    duration: float,
    timbre: str,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate one short monophonic voice."""

    size = max(1, int(round(duration * sr)))
    t = np.arange(size, dtype=np.float64) / sr
    phase_seed = float(rng.uniform(0.0, 2.0 * math.pi))

    if timbre == "kick":
        freq_curve = 46.0 + 115.0 * np.exp(-t * 30.0)
        phase = 2.0 * math.pi * np.cumsum(freq_curve) / sr
        env = np.exp(-t * 15.0) * (1.0 - np.exp(-t * 500.0))
        return np.sin(phase) * env

    if timbre == "snare":
        noise = rng.normal(0.0, 1.0, size)
        high = np.diff(np.concatenate(([0.0], noise)))
        body = np.sin(2.0 * math.pi * 185.0 * t) * np.exp(-t * 32.0) * 0.35
        return (high * 0.35 + body) * np.exp(-t * 22.0)

    if timbre == "hat":
        noise = rng.normal(0.0, 1.0, size)
        high = np.diff(np.concatenate(([0.0], noise)))
        return high * np.exp(-t * 95.0) * 0.22

    if timbre == "bass":
        harmonics = ((1.0, 1.0), (2.0, 0.22), (3.0, 0.08))
        attack = np.minimum(1.0, t / 0.008)
        env = attack * np.exp(-t * 2.6)
    elif timbre == "pad":
        harmonics = ((1.0, 1.0), (2.0, 0.35), (3.0, 0.16), (4.0, 0.07))
        attack = np.minimum(1.0, t / 0.12)
        release = np.minimum(1.0, np.maximum(0.0, duration - t) / 0.30)
        env = attack * release
    elif timbre == "bell":
        harmonics = ((1.0, 1.0), (2.0, 0.30), (3.0, 0.12), (4.76, 0.05))
        attack = np.minimum(1.0, t / 0.004)
        env = attack * np.exp(-t * 3.4)
    elif timbre == "bowed":
        harmonics = ((1.0, 1.0), (2.0, 0.42), (3.0, 0.20), (4.0, 0.10))
        attack = np.minimum(1.0, t / 0.22)
        release = np.minimum(1.0, np.maximum(0.0, duration - t) / 0.25)
        vibrato = 1.0 + 0.003 * np.sin(2.0 * math.pi * 5.2 * t)
        phase = 2.0 * math.pi * np.cumsum(freq * vibrato) / sr
        sig = sum(
            amp * np.sin(h * phase + phase_seed / h) for h, amp in harmonics
        )
        return sig * attack * release * 0.65
    elif timbre == "pluck":
        harmonics = ((1.0, 1.0), (2.0, 0.45), (3.0, 0.22), (5.0, 0.08))
        attack = np.minimum(1.0, t / 0.003)
        env = attack * np.exp(-t * 6.5)
    else:
        raise CatalogAudioError(f"Unknown timbre {timbre!r}")

    sig = sum(
        amp * np.sin(2.0 * math.pi * freq * h * t + phase_seed / h)
        for h, amp in harmonics
    )
    return sig * env * 0.65


def _add(buffer: np.ndarray, start_sec: float, voice: np.ndarray, gain: float) -> None:
    start = max(0, int(round(start_sec * CATALOG_SAMPLE_RATE)))
    end = min(buffer.size, start + voice.size)
    if end > start:
        buffer[start:end] += voice[: end - start] * gain


def _style_config(style: str) -> dict[str, object]:
    if style not in STYLES:
        raise CatalogAudioError(f"Unknown catalog style {style!r}")
    return {
        "electronic": {
            "pad": "pad", "lead": "pluck", "chord": "pad", "bass": "bass",
            "kick": (1, 1, 1, 1), "snare": (0, 1, 0, 1),
            "hat": (1, 1, 1, 1), "melody_div": 2, "chord_mode": "bar",
        },
        "dream_pop": {
            "pad": "pad", "lead": "bell", "chord": "pad", "bass": "bass",
            "kick": (1, 0, 1, 0), "snare": (0, 1, 0, 1),
            "hat": (0, 1, 0, 1), "melody_div": 2, "chord_mode": "bar",
        },
        "neo_soul": {
            "pad": "bell", "lead": "bell", "chord": "bell", "bass": "bass",
            "kick": (1, 0, 1, 0), "snare": (0, 1, 0, 1),
            "hat": (1, 1, 1, 1), "melody_div": 2, "chord_mode": "offbeat",
        },
        "jazz": {
            "pad": "bell", "lead": "pluck", "chord": "bell", "bass": "pluck",
            "kick": (1, 0, 0, 0), "snare": (0, 1, 0, 1),
            "hat": (1, 1, 1, 1), "melody_div": 2, "chord_mode": "offbeat",
        },
        "ambient": {
            "pad": "bowed", "lead": "bell", "chord": "bowed", "bass": "bass",
            "kick": (0, 0, 0, 0), "snare": (0, 0, 0, 0),
            "hat": (0, 0, 0, 0), "melody_div": 2, "chord_mode": "bar",
        },
        "funk_disco": {
            "pad": "pluck", "lead": "pluck", "chord": "pluck", "bass": "bass",
            "kick": (1, 1, 1, 1), "snare": (0, 1, 0, 1),
            "hat": (1, 1, 1, 1), "melody_div": 2, "chord_mode": "offbeat",
        },
        "classical": {
            "pad": "bowed", "lead": "bell", "chord": "bell", "bass": "bass",
            "kick": (0, 0, 0, 0), "snare": (0, 0, 0, 0),
            "hat": (0, 0, 0, 0), "melody_div": 2, "chord_mode": "arpeggio",
        },
        "ragtime": {
            "pad": "bell", "lead": "bell", "chord": "bell", "bass": "pluck",
            "kick": (1, 0, 1, 0), "snare": (0, 1, 0, 1),
            "hat": (1, 1, 1, 1), "melody_div": 2, "chord_mode": "offbeat",
        },
    }[style]


def synthesize(recipe: AudioRecipe) -> np.ndarray:
    """Render a recipe into a deterministic mono float64 waveform."""

    sr = CATALOG_SAMPLE_RATE
    total_samples = int(round(recipe.duration_sec * sr))
    buffer = np.zeros(total_samples, dtype=np.float64)
    rng = np.random.default_rng(recipe.seed)

    root_pc, scale, progression = _scale_notes(recipe.camelot)
    cfg = _style_config(recipe.style)
    beat_sec = 60.0 / recipe.bpm
    beat_count = int(math.ceil(recipe.duration_sec / beat_sec))
    melody_degrees = rng.integers(0, 7, size=32)
    motif_step = int(rng.integers(0, 7))

    def section_level(time_sec: float) -> tuple[float, str]:
        fraction = time_sec / recipe.duration_sec
        if fraction < 0.24:
            return recipe.intro_level, "intro"
        if fraction >= 0.78:
            return recipe.outro_level, "outro"
        return 1.0, "middle"

    for beat_idx in range(beat_count):
        t0 = beat_idx * beat_sec
        if t0 >= recipe.duration_sec:
            break
        level, section = section_level(t0 + beat_sec * 0.5)
        bar = beat_idx // 4
        beat_in_bar = beat_idx % 4
        degree = progression[bar % len(progression)]
        chord_root = root_pc + scale[degree]

        def note_midi(scale_index: int, octave: int) -> float:
            return 12 * (octave + 1) + root_pc + scale[scale_index % 7] + 12 * (scale_index // 7)

        # Every beat has an audible pitched anchor so beat tracking is reliable.
        bass_midi = note_midi(degree, 2 if recipe.style != "jazz" else 2)
        bass_gain = (0.30 if cfg["kick"][beat_in_bar] else 0.24) * level
        _add(
            buffer,
            t0,
            _tone(_midi_to_hz(bass_midi), min(beat_sec * 0.9, 0.85), str(cfg["bass"]), sr, rng),
            bass_gain,
        )

        # Soft low pulse for drumless styles (ambient / classical).
        if recipe.style in ("ambient", "classical"):
            pulse_gain = (0.22 if beat_in_bar == 0 else 0.12) * level
            _add(buffer, t0, _tone(92.0, 0.12, "kick", sr, rng), pulse_gain)

        if cfg["kick"][beat_in_bar]:
            _add(buffer, t0, _tone(60.0, 0.22, "kick", sr, rng), 0.44 * level)
        if cfg["snare"][beat_in_bar]:
            _add(buffer, t0, _tone(180.0, 0.16, "snare", sr, rng), 0.22 * level)
        if cfg["hat"][beat_in_bar]:
            _add(buffer, t0, _tone(4000.0, 0.06, "hat", sr, rng), 0.18 * level)
            _add(
                buffer,
                t0 + beat_sec * 0.5,
                _tone(4800.0, 0.05, "hat", sr, rng),
                0.12 * level,
            )

        # Harmonic pad / chord bed at bar boundaries or offbeats.
        chord_notes = [
            note_midi(degree, 4),
            note_midi(degree + 2, 4),
            note_midi(degree + 4, 4),
        ]
        if cfg["chord_mode"] == "bar" and beat_in_bar == 0:
            for midi in chord_notes:
                _add(
                    buffer,
                    t0,
                    _tone(_midi_to_hz(midi), min(beat_sec * 3.8, 3.2), str(cfg["pad"]), sr, rng),
                    0.10 * level,
                )
        elif cfg["chord_mode"] == "offbeat" and beat_in_bar in (1, 3):
            for midi in chord_notes:
                _add(
                    buffer,
                    t0 + beat_sec * 0.5,
                    _tone(_midi_to_hz(midi), min(beat_sec * 0.8, 0.7), str(cfg["chord"]), sr, rng),
                    0.13 * level,
                )
        elif cfg["chord_mode"] == "arpeggio":
            arp_midi = chord_notes[beat_idx % len(chord_notes)]
            _add(
                buffer,
                t0 + beat_sec * 0.5,
                _tone(_midi_to_hz(arp_midi), min(beat_sec * 0.9, 0.8), str(cfg["chord"]), sr, rng),
                0.17 * level,
            )

        # Melodic line: fuller in the middle, sparse in intro/outro.
        div = int(cfg["melody_div"])
        for sub in range(div):
            step = (beat_idx * div + sub + motif_step) % len(melody_degrees)
            if section == "intro" and sub != 0:
                continue
            if section == "outro" and (beat_idx + sub) % 3 == 0:
                continue
            mel_degree = (degree + melody_degrees[step]) % 7
            mel_midi = note_midi(mel_degree, 5)
            note_gain = (0.20 if section == "middle" else 0.12) * level
            _add(
                buffer,
                t0 + beat_sec * (sub / div),
                _tone(_midi_to_hz(mel_midi), min(beat_sec / div * 1.35, 0.7), str(cfg["lead"]), sr, rng),
                note_gain,
            )

    # Gentle saturation and normalization to a consistent peak.
    peak = float(np.max(np.abs(buffer))) if buffer.size else 0.0
    if peak > 1e-9:
        buffer *= (0.90 * (0.75 + 0.25 * recipe.energy)) / peak
    buffer = np.tanh(buffer * 1.08) / math.tanh(1.08)
    return buffer


_AUDIO_LOCK = threading.RLock()


def ensure_catalog_audio(song_id: str, settings: Settings = SETTINGS) -> Path | None:
    """Return the cached WAV path for ``song_id``, synthesizing it if needed.

    Returns ``None`` when the song has no built-in recipe. Existing files are
    never overwritten (user uploads take precedence over generated audio).
    """

    recipe = load_recipes(settings).get(song_id)
    if recipe is None:
        return None
    directory = settings.audio_dir
    target = directory / f"{song_id}.wav"
    with _AUDIO_LOCK:
        if target.is_file() and target.stat().st_size > 0:
            return target
        directory.mkdir(parents=True, exist_ok=True)
        waveform = synthesize(recipe)
        temporary = target.with_suffix(".wav.part")
        sf.write(str(temporary), waveform.astype(np.float32), CATALOG_SAMPLE_RATE, subtype="PCM_16")
        temporary.replace(target)
        return target
