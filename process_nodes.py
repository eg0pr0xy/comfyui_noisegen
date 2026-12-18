"""
Process music for NoiseGen: phasing patterns and gradual change.

Two ideas this pack had no node for:

* PhasePattern   a short cell of sound is looped by several voices whose tempo differs by a
                 fraction of a percent. They start together, drift apart, pass through every
                 rhythmic relation and meet again (phasing, as in Steve Reich's tape and
                 piano pieces).
* ProcessMorph   one sound turns into another over the whole length, slowly and without a cut:
                 a clean pattern into its own destroyed version, and back again for a loop.
* MatchAudio     brings any audio to a sample rate, channel count and length, so layers from
                 different sources (a film's own sound, generated music, noise) can be mixed.

All three take and return ComfyUI audio: {"waveform": [batch, channels, samples], "sample_rate"}.
"""

import math

import numpy as np
import torch


def _to_numpy(audio):
    """ComfyUI audio (2D or 3D waveform) -> float32 array [channels, samples] and its rate."""
    wave = audio["waveform"]
    if torch.is_tensor(wave):
        wave = wave.detach().cpu().numpy()
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 3:
        wave = wave[0]
    if wave.ndim == 1:
        wave = wave[None, :]
    return wave, int(audio["sample_rate"])


def _to_audio(wave, rate):
    wave = np.nan_to_num(np.asarray(wave, dtype=np.float32))
    return {"waveform": torch.from_numpy(wave)[None], "sample_rate": int(rate)}


def _resample(wave, rate, new_rate):
    if rate == new_rate or wave.shape[-1] < 2:
        return wave
    n = max(2, int(round(wave.shape[-1] * new_rate / rate)))
    x = np.linspace(0.0, wave.shape[-1] - 1, n)
    base = np.arange(wave.shape[-1])
    return np.stack([np.interp(x, base, ch) for ch in wave]).astype(np.float32)


def _channels(wave, channels):
    if wave.shape[0] == channels:
        return wave
    if channels == 1:
        return wave.mean(axis=0, keepdims=True)
    return np.repeat(wave[:1], channels, axis=0)


def _fit(wave, samples, loop=True):
    """Cut or extend to an exact length. Extending repeats the sound with a short cross-fade."""
    n = wave.shape[-1]
    if n == samples:
        return wave
    if n > samples:
        return wave[:, :samples]
    if not loop or n < 64:
        return np.pad(wave, ((0, 0), (0, samples - n)))
    fade = min(n // 4, 2048)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out = np.zeros((wave.shape[0], samples + n), dtype=np.float32)
    pos = 0
    while pos < samples:
        piece = wave.copy()
        if pos:
            piece[:, :fade] *= ramp
        piece[:, -fade:] *= ramp[::-1]
        out[:, pos:pos + n] += piece
        pos += n - fade
    return out[:, :samples]


def _euclid(pulses, steps):
    """Spread `pulses` hits as evenly as possible over `steps` (Bjorklund's rhythm)."""
    pulses = max(1, min(pulses, steps))
    return [((i * pulses) % steps) < pulses for i in range(steps)]


class PhasePatternNode:
    """Several voices loop the same cell at slightly different speeds."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "Where the cell's notes are cut from. Any sound: music, a voice, noise, a film's own sound."}),
                "duration": ("FLOAT", {"default": 60.0, "min": 1.0, "max": 600.0, "step": 0.1, "tooltip": "Length of the piece in seconds."}),
                "voices": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "How many players loop the cell. Two is the classic phase piece."}),
                "steps": ("INT", {"default": 12, "min": 2, "max": 32, "tooltip": "Length of the cell in steps."}),
                "pulses": ("INT", {"default": 8, "min": 1, "max": 32, "tooltip": "How many of the steps sound. They are spread evenly over the cell."}),
                "step_duration": ("FLOAT", {"default": 0.125, "min": 0.02, "max": 2.0, "step": 0.005, "tooltip": "Seconds per step for the first voice (0.125 = sixteenth notes at 120 bpm)."}),
                "drift": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "Each further voice is this many percent slower than the one before. 0.5 lets two voices drift a full step apart in about 25 seconds; 0 keeps them together."}),
                "grain_ms": ("FLOAT", {"default": 90.0, "min": 5.0, "max": 1000.0, "step": 1.0, "tooltip": "Length of each note in milliseconds."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2147483647, "tooltip": "Chooses which places of the source become the notes of the cell."}),
            },
            "optional": {
                "pitches": ("STRING", {"default": "0", "tooltip": "Transposition of the voices in semitones, comma separated, e.g. '0, 0, 12, -12'. Voices beyond the list repeat it."}),
                "accent": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "How much louder the first step of the cell is than the rest."}),
                "stereo_spread": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "0 puts all voices in the middle, 1 spreads them from left to right."}),
                "amplitude": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "make"
    CATEGORY = "🎵 NoiseGen/Process"

    def make(self, audio, duration, voices, steps, pulses, step_duration, drift, grain_ms, seed,
             pitches="0", accent=0.3, stereo_spread=1.0, amplitude=0.8):
        source, rate = _to_numpy(audio)
        source = source.mean(axis=0)
        total = int(duration * rate)
        grain = max(32, min(int(grain_ms * rate / 1000.0), max(32, len(source) - 1)))
        rng = np.random.default_rng(seed)
        pattern = _euclid(pulses, steps)
        window = np.hanning(grain).astype(np.float32)

        # The cell: one fixed note per sounding step, cut from the loudest half of the candidates
        # so that silence in the source does not make holes in the pattern.
        span = max(1, len(source) - grain)
        notes = {}
        for step, hit in enumerate(pattern):
            if not hit:
                continue
            tries = rng.integers(0, span, size=8)
            loud = max(tries, key=lambda p: float(np.abs(source[p:p + grain]).mean()))
            piece = source[loud:loud + grain]
            piece = np.pad(piece, (0, grain - len(piece))) * window
            peak = float(np.abs(piece).max())
            notes[step] = piece / peak if peak > 1e-6 else piece

        try:
            semis = [float(p) for p in str(pitches).replace(";", ",").split(",") if p.strip()] or [0.0]
        except ValueError:
            semis = [0.0]

        out = np.zeros((2, total + grain * 4), dtype=np.float32)
        events = 0
        for voice in range(voices):
            step_len = step_duration * (1.0 + voice * drift / 100.0) * rate
            ratio = 2.0 ** (semis[voice % len(semis)] / 12.0)
            pan = 0.5 if voices == 1 else 0.5 + stereo_spread * (voice / (voices - 1) - 0.5)
            left, right = math.cos(pan * math.pi / 2), math.sin(pan * math.pi / 2)
            cell = {}
            for step, piece in notes.items():  # transposed once per voice
                n = max(16, int(round(len(piece) / ratio)))
                cell[step] = np.interp(np.linspace(0, len(piece) - 1, n), np.arange(len(piece)), piece).astype(np.float32)
            index = 0
            while True:
                start = int(index * step_len)
                if start >= total:
                    break
                step = index % steps
                if step in cell:
                    piece = cell[step] * (1.0 if step == 0 else 1.0 - accent)
                    out[0, start:start + len(piece)] += piece * left
                    out[1, start:start + len(piece)] += piece * right
                    events += 1
                index += 1
        out = out[:, :total]
        peak = float(np.abs(out).max())
        if peak > 1e-6:
            out *= amplitude / peak
        meet = step_duration * (1 + drift / 100) * steps * 100 / drift if drift > 0 and voices > 1 else 0
        report = ("%d voices, cell of %d steps with %d notes, %.3f s per step, %d notes played. "
                  "Neighbouring voices are one step apart after %.1f s%s."
                  % (voices, steps, len(notes), step_duration, events,
                     100.0 * step_duration / drift if drift > 0 and voices > 1 else 0,
                     " and together again after %.0f s" % meet if meet else ""))
        return (_to_audio(out, rate), report)


class ProcessMorphNode:
    """One sound gradually becomes another over the whole length."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio_a": ("AUDIO", {"tooltip": "What it starts as."}),
                "audio_b": ("AUDIO", {"tooltip": "What it turns into, e.g. the same sound sent through distortion and feedback."}),
                "shape": (["arch", "rise", "fall", "valley", "waves"], {"default": "arch", "tooltip": "rise: a to b. fall: b to a. arch: a to b and back (ends where it began, for loops). valley: b to a and back. waves: several arches."}),
                "curve": ("FLOAT", {"default": 1.5, "min": 0.2, "max": 6.0, "step": 0.1, "tooltip": "Above 1 stays with the first sound longer and turns late; below 1 turns early."}),
            },
            "optional": {
                "low": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Share of the second sound at the quietest point of the change."}),
                "high": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Share of the second sound at the peak of the change."}),
                "waves": ("INT", {"default": 3, "min": 1, "max": 32, "tooltip": "Number of arches for the shape 'waves'."}),
                "pulse": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Lets the second sound breathe with the loudness of the first, so a rhythm keeps beating inside a wall of noise. 0 leaves the second sound as it is."}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "morph"
    CATEGORY = "🎵 NoiseGen/Process"

    def morph(self, audio_a, audio_b, shape, curve, low=0.0, high=1.0, waves=3, pulse=0.0):
        a, rate = _to_numpy(audio_a)
        b, rate_b = _to_numpy(audio_b)
        b = _resample(b, rate_b, rate)
        channels = max(a.shape[0], b.shape[0])
        a, b = _channels(a, channels), _channels(b, channels)
        b = _fit(b, a.shape[-1])
        if pulse > 0:
            hop = max(1, int(0.008 * rate))  # loudness of the first sound in 8 ms steps
            mono = np.abs(a).mean(axis=0)
            env = np.sqrt(np.add.reduceat(mono ** 2, np.arange(0, len(mono), hop)) / hop)
            env = np.convolve(env, np.ones(3) / 3, mode="same")
            env = np.interp(np.arange(len(mono)), np.arange(len(env)) * hop + hop / 2, env)
            env = np.clip(env / (env.mean() + 1e-9), 0.0, 3.0).astype(np.float32)
            b = b * ((1.0 - pulse) + pulse * env)
        t = np.linspace(0.0, 1.0, a.shape[-1], dtype=np.float32)
        if shape == "rise":
            x = t
        elif shape == "fall":
            x = 1.0 - t
        elif shape == "arch":
            x = np.sin(np.pi * t)
        elif shape == "valley":
            x = 1.0 - np.sin(np.pi * t)
        else:
            x = 0.5 - 0.5 * np.cos(2 * np.pi * waves * t)
        x = low + (high - low) * np.clip(x, 0.0, 1.0) ** curve
        out = a * np.cos(x * np.pi / 2) + b * np.sin(x * np.pi / 2)  # equal power: no dip in the middle
        peak = float(np.abs(out).max())
        if peak > 0.98:  # never hand on a signal that would clip when saved
            out = out * (0.98 / peak)
        return (_to_audio(out, rate),)


class MatchAudioNode:
    """Sample rate, channels and length of one audio, set or copied from another."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "sample_rate": ([44100, 48000, 22050, 32000, 96000], {"default": 44100}),
                "channels": ([2, 1], {"default": 2}),
                "duration": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.01, "tooltip": "Seconds. 0 keeps the length (or takes it from 'like')."}),
                "when_shorter": (["loop", "silence"], {"default": "loop", "tooltip": "How a sound that is too short is brought to length."}),
            },
            "optional": {
                "like": ("AUDIO", {"tooltip": "Copy sample rate, channels and length from this audio instead of the settings above."}),
                "gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01}),
                "fade": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "Fade in and out, in seconds."}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "match"
    CATEGORY = "🎵 NoiseGen/Utility"

    def match(self, audio, sample_rate, channels, duration, when_shorter, like=None, gain=1.0, fade=0.0):
        wave, rate = _to_numpy(audio)
        samples = int(duration * int(sample_rate)) if duration > 0 else 0
        if like is not None:
            ref, sample_rate = _to_numpy(like)
            channels = ref.shape[0]
            samples = samples or ref.shape[-1]
        wave = _channels(_resample(wave, rate, int(sample_rate)), int(channels))
        if samples:
            wave = _fit(wave, samples, loop=when_shorter == "loop")
        wave = wave * gain
        n = min(int(fade * int(sample_rate)), wave.shape[-1] // 2)
        if n > 1:
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
            wave = wave.copy()
            wave[:, :n] *= ramp
            wave[:, -n:] *= ramp[::-1]
        return (_to_audio(wave, int(sample_rate)),)


PROCESS_NODE_CLASS_MAPPINGS = {
    "PhasePattern": PhasePatternNode,
    "ProcessMorph": ProcessMorphNode,
    "MatchAudio": MatchAudioNode,
}

PROCESS_NODE_DISPLAY_NAME_MAPPINGS = {
    "PhasePattern": "🥁 Phase Pattern",
    "ProcessMorph": "🌗 Process Morph",
    "MatchAudio": "📏 Match Audio",
}
