"""Reading text from an image.

Engines return text in reading order, one paragraph per text block, with a
confidence for each word when the engine gives one. Words containing digits
that were read with low confidence are listed in ``uncertain``: a misread
"30%" must not be reported as drift without a warning.

Results are cached on disk by image content and engine, so an image is read
once.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Protocol

from .. import calllog

LOW_CONFIDENCE = 80.0  # Tesseract word confidence, 0-100
DEFAULT_CACHE = Path(os.environ.get("LINEAGE_CACHE_DIR", Path.home() / ".cache" / "lineage")) / "ocr"


@dataclass
class OcrResult:
    text: str  # paragraphs separated by blank lines
    engine: str
    mean_confidence: Optional[float] = None
    uncertain: list[str] = field(default_factory=list)  # words with digits read with low confidence


class OcrEngine(Protocol):
    name: str

    def read(self, image: Path) -> OcrResult: ...


def _need_pillow():
    try:
        from PIL import Image  # noqa: F401
    except ImportError as e:
        raise RuntimeError("reading images needs Pillow: pip install -e '.[ocr]'") from e


class TesseractEngine:
    """Local OCR with Tesseract (free, offline, per-word confidence)."""

    name = "tesseract"

    def __init__(self, lang: str = "eng"):
        self.lang = lang

    @staticmethod
    def available() -> bool:
        try:
            import pytesseract  # noqa: F401
        except ImportError:
            return False
        return shutil.which("tesseract") is not None

    def read(self, image: Path) -> OcrResult:
        _need_pillow()
        try:
            import pytesseract
        except ImportError as e:
            raise RuntimeError("Tesseract OCR needs pytesseract: pip install -e '.[ocr]'") from e
        if shutil.which("tesseract") is None:
            raise RuntimeError("the tesseract program is not installed (macOS: brew install tesseract)")
        from PIL import Image, ImageOps

        img = ImageOps.exif_transpose(Image.open(image)).convert("L")
        if max(img.size) < 1200:  # small text reads better enlarged
            scale = 1200 / max(img.size)
            img = img.resize((int(img.width * scale), int(img.height * scale)))
        data = pytesseract.image_to_data(img, lang=self.lang, output_type=pytesseract.Output.DICT)
        return _from_tesseract(data, self.name)


def _from_tesseract(data: dict, engine: str) -> OcrResult:
    """Group Tesseract's word table into lines and paragraphs."""
    paras: dict[tuple, dict[int, list[str]]] = {}
    confs, uncertain = [], []
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        conf = float(data["conf"][i])
        if not word or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i])
        paras.setdefault(key, {}).setdefault(data["line_num"][i], []).append(word)
        confs.append(conf)
        if re.search(r"\d", word) and conf < LOW_CONFIDENCE:
            uncertain.append(word)
    blocks = [" ".join(" ".join(ws) for _, ws in sorted(lines.items())) for _, lines in sorted(paras.items())]
    return OcrResult("\n\n".join(b for b in blocks if b), engine,
                     round(sum(confs) / len(confs), 1) if confs else None, uncertain)


VISION_PROMPT = """Transcribe all text in this image exactly as written, in reading order.
Put each separate block of text (heading, paragraph, caption, chart label, source line) on its own line, with a blank line between blocks.
Do not correct, summarise, translate or add anything. If a word or number is unclear, write it as you read it followed by [?].
If there is no text, reply with nothing."""


class ClaudeVisionEngine:
    """OCR with Claude's vision, for stylised text Tesseract misreads. Costs money; logged and capped."""

    name = "claude"

    def __init__(self, model: Optional[str] = None, client=None, max_tokens: int = 4000):
        self.model = model or os.environ.get("LINEAGE_OCR_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily so the package works offline
            self._client = anthropic.Anthropic()
        return self._client

    def read(self, image: Path) -> OcrResult:
        _need_pillow()
        from PIL import Image, ImageOps

        img = ImageOps.exif_transpose(Image.open(image)).convert("RGB")
        img.thumbnail((1568, 1568))  # larger images are downscaled by the API anyway
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data = base64.b64encode(buf.getvalue()).decode()
        log = calllog.current()
        log.check(self.model, len(VISION_PROMPT) + 1600 * 3, self.max_tokens)  # ~1600 tokens per image
        with log.timed() as t:
            try:
                msg = self.client.messages.create(
                    model=self.model, max_tokens=self.max_tokens,
                    output_config={"effort": "low"},
                    messages=[{"role": "user", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                        {"type": "text", "text": VISION_PROMPT},
                    ]}],
                )
            except Exception as e:
                log.record("ocr:claude", self.model, status="error", seconds=t[0], note=str(e)[:200])
                raise
        u = msg.usage
        status = {"refusal": "refusal", "max_tokens": "truncated"}.get(msg.stop_reason, "ok")
        log.record("ocr:claude", self.model, status=status, seconds=t[0], input_tokens=u.input_tokens,
                   output_tokens=u.output_tokens, note=Path(image).name)
        if status != "ok":
            raise RuntimeError(f"{self.model} stopped with {msg.stop_reason} while reading {Path(image).name}")
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        uncertain = [w.removesuffix("[?]") for w in text.split() if w.endswith("[?]") and re.search(r"\d", w)]
        return OcrResult(text.replace("[?]", ""), self.name, None, uncertain)


class CachedEngine:
    """Wraps an engine so each image (by content) is read once."""

    def __init__(self, engine: OcrEngine, cache_dir: Optional[Path | str] = DEFAULT_CACHE):
        self.engine = engine
        self.name = engine.name
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def read(self, image: Path) -> OcrResult:
        path = None
        if self.cache_dir:
            digest = hashlib.sha256(Path(image).read_bytes() + self.engine.name.encode()).hexdigest()
            path = self.cache_dir / digest[:2] / f"{digest[:24]}.json"
            if path.exists():
                try:
                    return OcrResult(**json.loads(path.read_text()))
                except (json.JSONDecodeError, TypeError):
                    pass
        result = self.engine.read(Path(image))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(asdict(result), ensure_ascii=False))
        return result


def make_engine(name: str, cache: bool = True) -> OcrEngine:
    engines = {"tesseract": TesseractEngine, "claude": ClaudeVisionEngine}
    if name not in engines:
        raise SystemExit(f"unknown OCR engine: {name} (choose tesseract or claude)")
    engine = engines[name]()
    return CachedEngine(engine) if cache else engine
