"""Dataset acquisition for PlantVillage.

The Kaggle dataset requires an account, so this module never pretends a
download succeeded. It can fetch the data with ``kagglehub`` when that package
and Kaggle credentials exist, and otherwise raises a clear error with
instructions.
"""

from __future__ import annotations

import logging
import shutil
import zipfile
from pathlib import Path

from src.utils.config import resolve_path

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "emmarex/plantdisease"
DATASET_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
SETUP_INSTRUCTIONS = f"""\
PlantVillage is not automatically downloadable without Kaggle credentials.

Option A - browser:
  1. Open {DATASET_URL}
  2. Download and extract the archive.
  3. Put the class folders under data/raw/PlantVillage/
     (each class folder such as 'Tomato___Late_blight' contains *.JPG files).

Option B - Kaggle CLI:
  pip install kaggle
  # put kaggle.json in %USERPROFILE%\\.kaggle\\ (Windows) or ~/.kaggle/
  kaggle datasets download -d {KAGGLE_DATASET} -p data/raw --unzip

Option C - kagglehub (used by this script when installed):
  pip install kagglehub
  python -m src.data.download
"""


class DownloadError(RuntimeError):
    """Raised when the dataset cannot be obtained automatically."""


def dataset_present(raw_dir: str | Path = "data/raw/PlantVillage") -> bool:
    """Return True when at least one class folder with images exists."""
    base = resolve_path(raw_dir)
    if not base.is_dir():
        return False
    for child in base.iterdir():
        if child.is_dir() and any(
            p.suffix.lower() in {".jpg", ".jpeg", ".png"} for p in child.iterdir()
        ):
            return True
    return False


def download_with_kagglehub(raw_dir: str | Path = "data/raw/PlantVillage") -> Path:
    """Download PlantVillage with ``kagglehub`` and copy it to ``raw_dir``.

    Raises:
        DownloadError: If ``kagglehub`` is missing, credentials are absent, or
            the download produced no usable folder.
    """
    target = resolve_path(raw_dir)
    try:
        import kagglehub  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DownloadError("kagglehub is not installed.\n\n" + SETUP_INSTRUCTIONS) from exc

    try:
        downloaded = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except Exception as exc:  # kagglehub raises its own error types
        raise DownloadError(f"kagglehub download failed: {exc}\n\n{SETUP_INSTRUCTIONS}") from exc

    source = _find_class_root(downloaded)
    if source is None:
        raise DownloadError(f"No class folders found in {downloaded}.\n\n{SETUP_INSTRUCTIONS}")

    target.mkdir(parents=True, exist_ok=True)
    for class_dir in source.iterdir():
        if class_dir.is_dir():
            destination = target / class_dir.name
            if destination.exists():
                continue
            shutil.copytree(class_dir, destination)
    return target


def extract_archive(archive: str | Path, destination: str | Path = "data/raw") -> Path:
    """Extract a local Kaggle zip archive into ``destination``.

    Raises:
        DownloadError: If the archive is missing.
    """
    source = resolve_path(archive)
    if not source.is_file():
        raise DownloadError(f"Archive not found: {source}\n\n{SETUP_INSTRUCTIONS}")
    dest = resolve_path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as handle:
        handle.extractall(dest)
    logger.info("Extracted %s to %s", source, dest)
    return dest


def _find_class_root(base: Path, depth: int = 0) -> Path | None:
    """Find the shallowest folder that directly contains class folders."""
    if depth > 3 or not base.is_dir():
        return None
    children = [child for child in base.iterdir() if child.is_dir()]
    if any(
        any(
            sub.suffix.lower() in {".jpg", ".jpeg", ".png"}
            for sub in child.iterdir()
            if sub.is_file()
        )
        for child in children
    ):
        return base
    for child in children:
        found = _find_class_root(child, depth + 1)
        if found is not None:
            return found
    return None


def main() -> int:
    """CLI: report dataset presence, or download it when ``--download`` is given."""
    import argparse

    parser = argparse.ArgumentParser(description="PlantVillage dataset acquisition")
    parser.add_argument("--raw-dir", default="data/raw/PlantVillage")
    parser.add_argument("--download", action="store_true", help="Try kagglehub download")
    parser.add_argument("--archive", default=None, help="Extract a local Kaggle .zip")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.archive:
        extract_archive(args.archive)
    if args.download:
        print(f"Downloaded into {download_with_kagglehub(args.raw_dir)}")
        return 0
    if dataset_present(args.raw_dir):
        print(f"Dataset already present in {resolve_path(args.raw_dir)}")
        return 0
    print(SETUP_INSTRUCTIONS)
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
