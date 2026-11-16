"""Render content-only previews without changing recorded model inputs."""

import json
import math
from pathlib import Path

from PIL import Image


def content_box(original_size, canvas_size=(336, 336)):
    """Interior of the original image after LLaVA square padding/resizing.

    Round inward to exclude pixels blended with padding during resizing.
    LLaVA places an odd extra padding pixel on the right/bottom.
    """
    width, height = original_size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    sx, sy = canvas_size[0] / side, canvas_size[1] / side
    return (math.ceil(left * sx), math.ceil(top * sy),
            math.floor((left + width) * sx), math.floor((top + height) * sy))


def main():
    root = Path(__file__).resolve().parent
    samples = json.loads((root / "data/samples.json").read_text())
    for sample in samples:
        name = f"{sample['image_id']:012d}"
        original = Image.open(root / "data/images" / sample["file_name"])
        output = root / "examples/previews" / name
        output.mkdir(parents=True, exist_ok=True)
        for variant in ("clean", "adv"):
            image = Image.open(root / "examples/outputs" / name / f"{variant}.png")
            box = content_box(original.size, image.size)
            image.crop(box).save(output / f"{variant}.png")
        print(name, box)


if __name__ == "__main__":
    main()
