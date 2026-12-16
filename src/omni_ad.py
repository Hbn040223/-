"""Read the released Omni-AD-30 layout without mixing training and evaluation."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class EvaluationSample:
    """Evaluation metadata. Pass only the decoded RGB image to the model."""

    category: str
    defect: str
    image_path: Path
    mask_path: Path | None

    @property
    def label(self) -> int:
        return int(self.defect != "good")


def category_dir(root: Path, category: str) -> Path:
    if not category or category in {".", ".."} or Path(category).name != category:
        raise ValueError(f"Expected one category directory name: {category!r}")
    path = root / category
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def training_images(root: Path, category: str) -> list[Path]:
    """List only normal PNG images from the training directory."""
    folder = category_dir(root, category) / "train" / "good"
    paths = sorted(path for path in folder.glob("*.png") if path.is_file())
    if not paths:
        raise ValueError(f"No normal training images in {folder}")
    return paths


def evaluation_samples(root: Path, category: str) -> list[EvaluationSample]:
    """Pair test images and masks by product, defect directory and filename."""
    folder = category_dir(root, category)
    result = []
    for image_path in sorted((folder / "test").glob("*/*.png")):
        defect = image_path.parent.name
        mask_path = None
        if defect != "good":
            mask_path = folder / "ground_truth" / defect / image_path.name
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing mask for {image_path}: {mask_path}")
        result.append(EvaluationSample(category, defect, image_path, mask_path))
    if not result:
        raise ValueError(f"No test images in {folder / 'test'}")
    return result


def load_rgb(image_path: Path) -> Image.Image:
    """Decode one input image at its original resolution."""
    with Image.open(image_path) as image:
        return image.convert("RGB")


def load_evaluation_mask(sample: EvaluationSample, image_size: tuple[int, int]) -> Image.Image:
    """Read a binary 0/255 mask only for offline scoring or visualization."""
    if not sample.label:
        return Image.new("L", image_size, 0)
    if sample.mask_path is None:
        raise ValueError(f"Missing mask path for {sample.image_path}")
    with Image.open(sample.mask_path) as mask:
        if mask.size != image_size:
            raise ValueError(f"Size mismatch for {sample.image_path}: {image_size} != {mask.size}")
        return mask.convert("L").point([0] + [255] * 255)


def decode_team_png(data):
    """Fast path for verified 8-bit grayscale/RGB PNGs. Preserve Pillow semantics otherwise."""
    from io import BytesIO
    import cv2
    import numpy as np

    if (len(data) >= 29 and data.startswith(bytes.fromhex('89504e470d0a1a0a'))
            and data[12:16] == b'IHDR' and data[24] == 8 and data[25] in (0, 2)):
        flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        raw = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
        if raw is None:
            raise ValueError('Cannot decode PNG')
        return Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    with Image.open(BytesIO(data)) as image:
        return image.convert('RGB')
