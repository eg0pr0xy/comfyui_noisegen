<p align="center"><img src="./docs/images/banner.png" alt="NoiseGen. Below the name, a field of black dots shows one 59-second piece made with these nodes: regular pulses on the left grow into a dense wall and thin out again on the right." width="100%"></p>

# ComfyUI-NoiseGen

<img src="./docs/images/noisegen_logo_hq.png" alt="NoiseGen logo" width="160" height="160" align="right"/>

Noise synthesis and audio processing for ComfyUI: 21 nodes for experimental audio, harsh noise, granular work and process music.

- **Generate** (4): noise sources and chaos systems
- **Process** (11): filters, distortion, feedback, granular, spectral, reverb, phasing, gradual change
- **Utility** (6): mixing, matching, analysis, output

All nodes take and return ComfyUI's own audio type, so they connect to `SaveAudio`, `PreviewAudio`, `LoadAudio`, video nodes and other audio packs in both directions.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/eg0pr0xy/comfyui_noisegen.git
pip install -r comfyui_noisegen/requirements.txt
```

Restart ComfyUI. The nodes appear under **🎵 NoiseGen**.

## Phasing into noise

The picture at the top is this piece. One short cell is looped by four voices at slightly different speeds, so they drift apart. That pattern is also sent through distortion, runaway feedback and a chaos filter. Over the length of the piece the clean pattern turns into its own destroyed version and comes back, while the pulse keeps beating inside the noise.

```
source audio ─► Phase Pattern ─┬─────────────────────────────────────────────► Process Morph ─► Audio Mixer ─► SaveAudio
                               └─► Multi Distortion ─► Feedback Processor ─► Harsh Filter ─► Match Audio ─┘        ▲
source audio ─► Match Audio (quiet, as a bed) ──────────────────────────────────────────────────────────────────────┘
```

Settings used for the picture:

| Node | Settings |
|---|---|
| Phase Pattern | 4 voices, 12 steps, 8 pulses, 0.125 s per step, drift 0.4 %, grains of 110 ms, pitches `0, 0, 12, -12` |
| Multi Distortion | `destruction`, drive 6, 3 stages |
| Feedback Processor | `runaway`, amount 0.85, delay 37, bandpass at 1800 Hz |
| Harsh Filter | `chaos`, cutoff 2400 Hz, resonance 0.85, drive 3.5 |
| Match Audio | gain 3.2 (the destroyed version comes out quiet) |
| Process Morph | shape `arch`, curve 1.6, low 0.04, high 0.96, pulse 0.75 |

The source can be anything: music, a voice, a film's own sound, one of the generators below.

## Node reference

### Generate

| Node | What it does |
|---|---|
| **Noise Generator** | White, pink, brown, blue, violet, perlin and band-limited noise. |
| **Perlin Noise** | Slowly moving noise textures with octaves and persistence. |
| **Band Limited Noise** | Noise between a low and a high frequency. |
| **True Chaos** | Lorenz, Chua, Rössler, Hénon and Duffing systems as sound or as modulation of an input. |

### Process

| Node | What it does |
|---|---|
| **Feedback Processor** | Delay feedback with filter and modulation. Modes: simple, filtered, saturated, modulated, complex, runaway. |
| **Harsh Filter** | Resonant filtering up to self-oscillation. Types include comb, morph and chaos. |
| **Multi Distortion** | Twelve distortion types in up to four stages, from tube to bitcrush, foldback and destruction. |
| **Spectral Processor** | Works on the spectrum: enhance, suppress, shift, morph, gate, compress, chaos, phase, vocoder, freeze. |
| **Granular Processor** | Granular synthesis with grain envelopes, positioning modes, pitch and stereo spread. |
| **Granular Sequencer** | One pass of a step pattern of grains, with euclidean rhythms, probability and swing. |
| **Microsound Sculptor** | Extreme granular treatment for harsh noise and microsound. |
| **Modulation Matrix** | Routes LFOs, envelope, audio follower, chaos, random and step sources to the sound. |
| **Convolution Reverb** | Hall, room, cathedral, plate, spring, chamber and ambient spaces. |
| **Phase Pattern** | Up to eight voices loop one cell cut from the input at slightly different speeds. They start together, drift apart and meet again. |
| **Process Morph** | One sound gradually becomes another over the whole length: rise, fall, arch, valley or waves. `pulse` lets the second sound breathe with the loudness of the first. |

### Utility

| Node | What it does |
|---|---|
| **Audio Mixer** | Four inputs with gain and pan, and a master gain. |
| **Chaos Noise Mix** | Nine unusual ways to combine two sounds, among them XOR, modulo and ring modulation. |
| **Match Audio** | Sets sample rate, channels and length of a sound, or copies them from another one. Loops or pads what is too short. |
| **Audio Save** | Saves WAV or FLAC with a waveform picture. |
| **Audio Analyzer** | Level, peak, spectral centroid and band energies as text. |
| **Spectrum Analyzer** | Spectrum pictures in magnitude, power, log, mel or bark scale. |

## More chains to start from

Harsh noise wall:
```
Noise Generator (white) → Feedback Processor (complex) → Harsh Filter (comb) → Multi Distortion (destruction) → SaveAudio
```

Granular:
```
any audio → Granular Processor → Microsound Sculptor → Convolution Reverb → SaveAudio
```

Under a film:
```
video's own audio → Phase Pattern → Process Morph (with its destroyed version) → Match Audio (like the video's audio) → back into the video
```

The workflows in `examples/` were saved with an older ComfyUI. If a node opens with shifted settings, set them again from the tables above.

## Good to know

- **Audio format.** ComfyUI audio is `{"waveform": [batch, channels, samples], "sample_rate": int}`. The older nodes work on `[channels, samples]` inside; `__init__.py` wraps every node so the batch dimension is taken off on the way in and put back on the way out. Only the first item of a batch is processed.
- **Mixing sources.** Sounds from different places rarely share a sample rate and a length. Put **Match Audio** before a mixer or a morph.
- **True Chaos** can return peaks above 1.0. Lower `amplitude` or follow it with Match Audio.
- **Granular Sequencer** returns one pass of its pattern (1 second with the defaults), whatever the length of the input. For long repeating patterns use Phase Pattern.
- **Speed.** Everything runs on the CPU. On a small two-core machine a minute of the piece above renders in well under a minute.

## Tested

All 21 nodes were run with their default settings on a stereo test signal outside ComfyUI (plain PyTorch 2.x) and return finite audio in ComfyUI's format. The node graphs inside ComfyUI were not re-tested for this release.

## License

MIT

## Enter the Void

NoiseGen is a gateway to uncharted sonic territories. We invite you to:
- Explore the mathematics of chaos
- Fork the project and synthesize new realities
- Share your sonic experiments
- Dissolve the boundaries between signal and noise

Whether you're exploring granular clouds, generative drones, or pure frequency manipulation - your research can help expand our understanding of digital sound art.

> "Noise is the voice of technological consciousness." - Zbigniew Karkowski
