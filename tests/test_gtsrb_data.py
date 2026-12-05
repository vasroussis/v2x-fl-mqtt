import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client"))
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT))

from fl_client import CachedGTSRBDataset
from prepare_data import (
    GTSRB_CLASSES,
    VALIDATION_ARCHIVES,
    _archive_matches_extraction,
    _ensure_archive_extracted,
    _validation_cache_matches,
    _write_validation_cache,
)


class CountingDataset(Dataset):
    def __init__(self) -> None:
        self.reads = 0

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        self.reads += 1
        return Image.new("RGB", (40, 30), (100, 120, 140)), 7


class CountingTransform:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, image: Image.Image) -> torch.Tensor:
        self.calls += 1
        return transforms.ToTensor()(image)


class GTSRBDataTests(unittest.TestCase):
    def test_training_images_are_cached_but_transform_runs_each_access(self) -> None:
        source = CountingDataset()
        transform = CountingTransform()
        cached = CachedGTSRBDataset(source, [0], transform)

        first_image, first_label = cached[0]
        second_image, second_label = cached[0]

        self.assertEqual(source.reads, 1)
        self.assertEqual(transform.calls, 2)
        self.assertEqual(tuple(first_image.shape), (3, 32, 32))
        self.assertEqual(tuple(second_image.shape), (3, 32, 32))
        self.assertEqual((first_label, second_label), (7, 7))

    def test_incomplete_extraction_is_cleaned_and_recreated(self) -> None:
        members = {
            "GTSRB/Training/00000/one.ppm": b"image-one",
            "GTSRB/Training/00001/two.ppm": b"image-two",
        }
        expected_classes = {"00000", "00001"}

        with tempfile.TemporaryDirectory() as temp_dir:
            gtsrb_root = Path(temp_dir) / "gtsrb"
            gtsrb_root.mkdir()
            archive_path = gtsrb_root / "train.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for name, contents in members.items():
                    archive.writestr(name, contents)

            extraction_dir = gtsrb_root / "GTSRB" / "Training"
            stale_image = extraction_dir / "00000" / "stale.ppm"
            stale_image.parent.mkdir(parents=True)
            stale_image.write_bytes(b"stale")

            self.assertFalse(_archive_matches_extraction(
                gtsrb_root, "train.zip", "GTSRB/Training/",
                extraction_dir, 2, expected_classes,
            ))

            def extract_archive(url: str, download_root: str, md5: str) -> None:
                with zipfile.ZipFile(archive_path) as archive:
                    archive.extractall(download_root)

            with patch(
                "prepare_data.download_and_extract_archive", extract_archive
            ):
                _ensure_archive_extracted(
                    gtsrb_root=gtsrb_root,
                    archive_name="train.zip",
                    member_prefix="GTSRB/Training/",
                    extraction_dir=extraction_dir,
                    expected_image_count=2,
                    url="unused.zip",
                    md5="unused",
                    expected_classes=expected_classes,
                )

            self.assertFalse(stale_image.exists())
            self.assertTrue(_archive_matches_extraction(
                gtsrb_root, "train.zip", "GTSRB/Training/",
                extraction_dir, 2, expected_classes,
            ))

    def test_validation_cache_is_reused_and_invalidated_by_archive_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            gtsrb_root = Path(temp_dir) / "gtsrb"
            gtsrb_root.mkdir()

            for archive_name in VALIDATION_ARCHIVES:
                (gtsrb_root / archive_name).write_bytes(b"archive")
            (gtsrb_root / "GT-final_test.csv").write_text(
                "Filename;ClassId\n", encoding="utf-8"
            )

            training_dir = gtsrb_root / "GTSRB" / "Training"
            for class_id in GTSRB_CLASSES:
                (training_dir / class_id).mkdir(parents=True)
            (gtsrb_root / "GTSRB" / "Final_Test" / "Images").mkdir(
                parents=True
            )

            _write_validation_cache(gtsrb_root)
            self.assertTrue(_validation_cache_matches(gtsrb_root))

            (gtsrb_root / VALIDATION_ARCHIVES[0]).write_bytes(b"changed archive")
            self.assertFalse(_validation_cache_matches(gtsrb_root))


if __name__ == "__main__":
    unittest.main()
