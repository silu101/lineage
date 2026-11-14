"""Claims in pictures and videos: OCR for images, carousels and on-screen video text.

Nothing in the offline core imports this package. It needs the ``ocr`` extra
(Pillow, pytesseract) plus the Tesseract program for local OCR, and
``ffmpeg`` for video. ``--ocr claude`` reads images with Claude's vision
instead (logged and capped like every model call).

Only text shown on screen is read. Spoken words in a video need speech
transcription, which is not part of this package.
"""

from .ocr import ClaudeVisionEngine, OcrEngine, OcrResult, TesseractEngine, make_engine
from .post import MEDIA_EXTENSIONS, is_media_path, load_post

__all__ = ["ClaudeVisionEngine", "OcrEngine", "OcrResult", "TesseractEngine", "make_engine",
           "MEDIA_EXTENSIONS", "is_media_path", "load_post"]
