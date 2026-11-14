"""On-screen text in a video.

``ffmpeg`` takes a frame at every scene change and at least every
``every`` seconds; each frame is read with OCR; consecutive frames showing
nearly the same text are merged into one caption with a start and end time,
keeping the best-read version. Spoken words are not read.
"""

from __future__ import annotations

import difflib
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .ocr import OcrEngine, OcrResult

SAME_TEXT = 0.85  # similarity above which two frames show the same caption


@dataclass
class Caption:
    start: float
    end: float
    text: str
    confidence: Optional[float] = None
    uncertain: list[str] = field(default_factory=list)


def extract_frames(video: Path, out_dir: Path, every: float = 2.0, scene: float = 0.3) -> list[tuple[float, Path]]:
    """Frames at scene changes and at least every ``every`` seconds, with their times."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("reading video needs ffmpeg (macOS: brew install ffmpeg)")
    out_dir.mkdir(parents=True, exist_ok=True)
    select = f"isnan(prev_selected_t)+gte(t-prev_selected_t\\,{every})+gt(scene\\,{scene})"
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(video), "-vf", f"select='{select}',showinfo",
           "-fps_mode", "vfr", "-q:v", "2", str(out_dir / "f%05d.png")]
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read {video.name}: {run.stderr.strip().splitlines()[-1:]}")
    times = [float(t) for t in re.findall(r"pts_time:\s*([\d.]+)", run.stderr)]
    frames = sorted(out_dir.glob("f*.png"))
    return list(zip(times + [times[-1] if times else 0.0] * (len(frames) - len(times)), frames))


def _same(a: str, b: str) -> bool:
    return bool(a) and bool(b) and difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= SAME_TEXT


def merge_captions(readings: list[tuple[float, OcrResult]]) -> list[Caption]:
    """Merge consecutive frames that show the same text; drop frames with no text."""
    caps: list[Caption] = []
    best: list[float] = []
    for t, r in readings:
        text = r.text.strip()
        if not text:
            continue
        if caps and _same(caps[-1].text, text):
            caps[-1].end = t
            score = r.mean_confidence if r.mean_confidence is not None else len(text) / 1000
            if score > best[-1]:  # keep the best-read version of this caption
                caps[-1].text, caps[-1].confidence, caps[-1].uncertain = text, r.mean_confidence, r.uncertain
                best[-1] = score
            continue
        caps.append(Caption(t, t, text, r.mean_confidence, list(r.uncertain)))
        best.append(r.mean_confidence if r.mean_confidence is not None else len(text) / 1000)
    return caps


def read_video(video: Path, engine: OcrEngine, every: float = 2.0) -> list[Caption]:
    with tempfile.TemporaryDirectory(prefix="lineage-frames-") as tmp:
        frames = extract_frames(Path(video), Path(tmp), every=every)
        return merge_captions([(t, engine.read(p)) for t, p in frames])


def fmt_time(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"
