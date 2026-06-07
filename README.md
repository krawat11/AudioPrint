# audioprint

An audio fingerprinting engine that names a song from a few noisy seconds of it. Same idea as Shazam: turn audio into a sparse set of spectral landmarks, hash pairs of those landmarks, and match a short clip against an index of thousands of tracks in milliseconds.

```
$ audioprint id songs.db noisy_clip.wav

  Match: Glass Garden
  Clip starts at 0:08 into the track
  Aligned hashes: 96  (coherence 46%)
  Identified in 19 ms
```

On a 200-track index (~1.1 hours of audio, ~915k hashes, 28 MB) a 5-second clip resolves in about 20 ms, and recognition holds at 100% on synthetic benchmarks down to 0 dB SNR — noise as loud as the music itself.

## How it works

Recognition has to survive noise, compression, and starting mid-song, so it can't compare audio directly. Instead it reduces every track to a fingerprint: a set of integer hashes that are stable under distortion but specific enough to tell tracks apart.

```mermaid
flowchart LR
    A[audio samples] --> B[log-magnitude<br/>spectrogram]
    B --> C[peak picking<br/>constellation map]
    C --> D[pair peaks<br/>into hashes]
    D --> E[(SQLite index<br/>hash to song+time)]
    Q[query clip] -.same pipeline.-> H[query hashes]
    H --> M[look up hashes]
    E --> M
    M --> S[score by<br/>time alignment]
    S --> R[best match]
```

**Spectrogram.** A short-time Fourier transform turns the waveform into a time–frequency image. Loudness becomes brightness; a melody becomes a set of ridges.

**Constellation map.** Most of that image is redundant. Keeping only local maxima — points louder than everything in a small time–frequency neighbourhood around them — throws away the parts most vulnerable to noise and leaves a sparse scatter of robust landmarks. Quiet regions are dropped with an amplitude floor, and peak density is capped so loud and quiet tracks contribute roughly equally.

**Combinatorial hashing.** A single peak ("there's energy at 800 Hz") isn't distinctive. A *pair* of peaks ("a 400 Hz peak followed 0.3 s later by an 800 Hz peak") is. Each anchor peak is paired with a handful of later peaks in a target zone, and each pair is packed into one integer: `[freq1 | freq2 | time-gap]`. The anchor's timestamp travels alongside the hash so alignment can be checked later. Pairs are quadratically more numerous than peaks, which is where the discriminating power comes from.

**Matching by time coherence.** A clip's hashes are looked up in the index. Shared hashes alone are noisy — collisions happen by chance. The real signal is *agreement*: if the clip is genuinely a slice of track X starting 8 seconds in, then nearly every matching hash reports the same value of `track_time − clip_time`. So matches are histogrammed by that offset, per song, and the tallest single bin wins. Its height is the score, and the offset tells you where in the track the clip came from.

The whole approach comes from Avery Wang's 2003 paper, [*An Industrial-Strength Audio Search Algorithm*](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf).

## Install

```bash
git clone https://github.com/yourname/audioprint.git
cd audioprint
pip install -e .
```

That pulls in numpy, scipy, and soundfile. MP3/M4A/AAC decoding additionally needs [ffmpeg](https://ffmpeg.org) on your PATH (WAV/FLAC/OGG work without it). For microphone capture, install the optional extra:

```bash
pip install -e ".[mic]"   # adds sounddevice (needs PortAudio)
```

## Try it with no music files

The repo ships a generator for short synthetic tracks, so you can see the whole thing run end to end immediately:

```bash
python examples/demo.py
```

It synthesises a few tracks, indexes them, cuts a 5-second clip out of one, buries it under equal-volume noise, and identifies it.

## Usage

### Command line

```bash
# Build an index from files and/or folders (recurses into directories)
audioprint add songs.db ~/Music/

# Identify a clip
audioprint id songs.db recording.wav

# Identify from the microphone (needs the 'mic' extra)
audioprint listen songs.db --seconds 6

# Inspect the index
audioprint stats songs.db
audioprint songs songs.db
```

Re-adding the same file is a no-op — files are deduplicated by SHA-1.

### Python API

```python
from audioprint import FingerprintDB, add_file, recognize_file

with FingerprintDB("songs.db") as db:
    add_file("track.mp3", db)
    db.finalize()                      # build the hash index after a bulk import

    match = recognize_file("clip.wav", db)
    if match:
        print(match.song_name, f"@ {match.offset_seconds:.1f}s",
              f"(score {match.score})")
    else:
        print("no match")
```

You can also fingerprint raw samples directly:

```python
import numpy as np
from audioprint import Config, fingerprint, recognize_samples

cfg = Config()
hashes = fingerprint(samples, cfg)      # samples: mono float32 at cfg.sample_rate
```

## Performance

From `scripts/benchmark.py` on synthetic tracks (single core, default settings):

| Index size | Hashes | DB size | Median query | p95 query |
|-----------:|-------:|--------:|-------------:|----------:|
| 100 tracks | 457k   | 14 MB   | 15 ms        | 17 ms     |
| 200 tracks | 915k   | 28 MB   | 20 ms        | 22 ms     |

Accuracy on 5-second clips (200-track index):

| Condition | Accuracy |
|-----------|---------:|
| clean     | 100%     |
| 10 dB SNR | 100%     |
| 5 dB SNR  | 100%     |
| 0 dB SNR  | 100%     |

Fingerprinting runs around 240× realtime, so a 3-minute song is indexed in under a second. Synthetic benchmarks are easier than messy real-world recordings (room reverb, EQ, time-stretching), so treat these as an upper bound, not a guarantee.

```bash
python scripts/benchmark.py --tracks 500 --seconds 30
```

## Tuning

Every parameter that shapes a fingerprint lives in `audioprint/config.py`, each documented inline. The settings are written into the database when it's created and checked on open, so you can't accidentally query an index with mismatched parameters. A few worth knowing:

- `fan_value` — peaks paired per anchor. Higher means better recall and a larger, slower index.
- `peak_min_amplitude_db` / `target_peaks_per_second` — how aggressively peaks are kept. Looser settings help in noise at the cost of index size.
- `min_matches` — aligned-hash threshold below which a result is treated as "no match". Raise it to cut false positives, lower it to catch shorter or noisier clips.
- `sample_rate`, `n_fft`, `hop_length` — the STFT resolution. Lower sample rates shrink the index and speed things up; higher captures more detail.

Changing any of these means rebuilding the index from scratch.

## Limitations

- SQLite with an indexed hash column comfortably handles thousands to tens of thousands of tracks. Past that, the hash lookup is the bottleneck and you'd want a different store (e.g. an in-memory hash map, or a sharded backend).
- Exact-frame time alignment means heavy time-stretching or pitch-shifting (DJ sets, sped-up edits) degrades matching. Robustness to that needs additional invariances not implemented here.
- The synthetic demo tracks are deliberately broadband and non-repeating. Highly repetitive material (a four-bar loop) is genuinely ambiguous about *where* a clip came from, which is a property of the audio, not a bug.

## Project layout

```
audioprint/
  config.py        tunable parameters (all documented)
  audio.py         loading, resampling, mic capture
  fingerprint.py   spectrogram -> peaks -> hashes
  database.py      SQLite index and hash lookup
  recognizer.py    time-alignment scoring, add/recognize
  cli.py           command-line interface
examples/
  demo.py                  end-to-end demo, no files needed
  generate_demo_audio.py   synthetic test tracks
scripts/
  benchmark.py     scaling, latency, accuracy
tests/             pytest suite
```

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
