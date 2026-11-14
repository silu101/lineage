"""Build the demo post: a 3-slide carousel and the same slides as a short video.

The post is fictional (written for testing Lineage); the source it cites is a
real paper: Tomlinson et al. (2024), "The carbon emissions of writing and
illustrating are lower for AI than for humans", Scientific Reports,
doi:10.1038/s41598-024-54271-x. The paper reports ranges (130-1500x for text,
310-2900x for images); the post quotes only the top of each range, a planted
number drift for Lineage to find.

Run:  python examples/media/make_demo.py      (needs Pillow; the video needs ffmpeg)
"""

from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

SLIDES = [
    ("AI is the greener writer", "AI systems emit 1500 times less CO2e per page of text than human writers."),
    ("Pictures too", "AI illustration systems emit 2900 times less CO2e per image than human illustrators."),
    ("", "Source: Tomlinson et al., Scientific Reports 2024, doi:10.1038/s41598-024-54271-x"),
]


def font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size=size)


def slide(title: str, body: str, out: Path) -> Path:
    img = Image.new("RGB", (1080, 1350), (18, 52, 59))
    d = ImageDraw.Draw(img)
    y = 260
    if title:
        d.text((90, y), title, font=font(BOLD, 76), fill=(250, 214, 120))
        y += 200
    size = 64 if title else 44
    for line in textwrap.wrap(body, 26 if title else 40):
        d.text((90, y), line, font=font(FONT, size), fill=(245, 245, 240))
        y += int(size * 1.35)
    d.text((90, 1230), "@example_creator", font=font(FONT, 34), fill=(160, 190, 190))
    img.save(out)
    return out


def main() -> None:
    carousel = HERE / "carousel"
    carousel.mkdir(exist_ok=True)
    paths = [slide(t, b, carousel / f"slide{n}.png") for n, (t, b) in enumerate(SLIDES, 1)]
    print(f"wrote {len(paths)} slides to {carousel}")
    if shutil.which("ffmpeg"):
        video = HERE / "post.mp4"
        args = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        for p in paths:
            args += ["-loop", "1", "-t", "3", "-i", str(p)]
        chain = "".join(f"[{i}:v]" for i in range(len(paths))) + f"concat=n={len(paths)}:v=1[v]"
        args += ["-filter_complex", chain, "-map", "[v]", "-r", "10", "-pix_fmt", "yuv420p", str(video)]
        subprocess.run(args, check=True)
        print(f"wrote {video}")


if __name__ == "__main__":
    main()
