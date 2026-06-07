"""Turning hash matches into an answer.

A shared hash between query and a stored song is weak on its own; random
collisions happen. The signal is whether many matches agree on a single time
offset. If the clip really is a slice of track X starting 47 seconds in, then
almost every matching hash shows the same ``db_offset - query_offset``. So we
histogram that difference per song and take the tallest bin. The height of that
bin is the score.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import audio
from .config import Config
from .database import FingerprintDB
from .fingerprint import fingerprint


@dataclass
class Match:
    song_id: int
    song_name: str
    score: int                # aligned hash matches in the winning offset bin
    offset_seconds: float     # where in the track the clip starts
    total_query_hashes: int
    confidence: float         # aligned matches / this song's matched hashes (0..1)


def _align_score(
    matches: list[tuple[int, int]], frame_seconds: float
) -> tuple[int, float]:
    """Best (count, offset_seconds) over the histogram of db_offset - query_offset."""
    deltas = Counter(db_off - q_off for db_off, q_off in matches)
    best_delta, best_count = deltas.most_common(1)[0]
    return best_count, best_delta * frame_seconds


def recognize_samples(
    samples, db: FingerprintDB, cfg: Config | None = None
) -> Match | None:
    cfg = cfg or db.cfg
    query = fingerprint(samples, cfg)
    if not query:
        return None

    per_song = db.match_hashes(query)
    if not per_song:
        return None

    best: Match | None = None
    frame_s = cfg.frame_seconds()
    for song_id, matches in per_song.items():
        count, offset_s = _align_score(matches, frame_s)
        if count < cfg.min_matches:
            continue
        if best is None or count > best.score:
            best = Match(
                song_id=song_id,
                song_name=db.song_name(song_id) or f"<song {song_id}>",
                score=count,
                offset_seconds=offset_s,
                total_query_hashes=len(query),
                confidence=count / len(matches),
            )
    return best


def recognize_file(
    path: str | Path, db: FingerprintDB, cfg: Config | None = None
) -> Match | None:
    cfg = cfg or db.cfg
    samples = audio.load_audio(path, cfg.sample_rate)
    return recognize_samples(samples, db, cfg)


def file_sha1(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class AddResult:
    song_id: int
    name: str
    hash_count: int
    skipped: bool = False  # already in the index


def add_file(
    path: str | Path,
    db: FingerprintDB,
    cfg: Config | None = None,
    name: str | None = None,
) -> AddResult:
    cfg = cfg or db.cfg
    path = Path(path)
    sha1 = file_sha1(path)

    existing = db.song_id_for_sha1(sha1)
    if existing is not None:
        return AddResult(existing, db.song_name(existing) or path.stem, 0, skipped=True)

    samples = audio.load_audio(path, cfg.sample_rate)
    hashes = fingerprint(samples, cfg)
    song_name = name or path.stem
    song_id, count = db.add_song(song_name, hashes, sha1=sha1)
    return AddResult(song_id, song_name, count)
