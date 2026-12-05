import csv
import shutil
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from torchvision.datasets import GTSRB
from torchvision.datasets.utils import download_and_extract_archive


TRAINING_IMAGE_COUNT = 26_640
TEST_IMAGE_COUNT = 12_630
GTSRB_CLASSES = {f"{class_id:05d}" for class_id in range(43)}
GTSRB_BASE_URL = (
    "https://sid.erda.dk/public/archives/"
    "daaeac0d7ce1152aea9b61d9f1e19370/"
)


def _archive_matches_extraction(
    gtsrb_root: Path,
    archive_name: str,
    member_prefix: str,
    extraction_dir: Path,
    expected_image_count: int,
    expected_classes: set[str] | None = None,
) -> bool:
    archive_path = gtsrb_root / archive_name
    if not archive_path.is_file():
        return False

    try:
        with ZipFile(archive_path) as archive:
            image_files = [
                member
                for member in archive.infolist()
                if member.filename.startswith(member_prefix)
                and member.filename.lower().endswith(".ppm")
            ]
            archive_classes = {
                member.filename.split("/")[2]
                for member in image_files
                if len(member.filename.split("/")) > 3
            }
    except (BadZipFile, OSError):
        return False

    if len(image_files) != expected_image_count:
        return False
    if expected_classes is not None and archive_classes != expected_classes:
        return False

    extracted_images = list(extraction_dir.rglob("*.ppm"))
    if len(extracted_images) != expected_image_count:
        return False
    if expected_classes is not None:
        extracted_classes = {image.parent.name for image in extracted_images}
        if extracted_classes != expected_classes:
            return False

    for member in image_files:
        image_path = gtsrb_root.joinpath(*member.filename.split("/"))
        if (
            not image_path.is_file()
            or image_path.stat().st_size != member.file_size
        ):
            return False

    return True


def _ensure_archive_extracted(
    gtsrb_root: Path,
    archive_name: str,
    member_prefix: str,
    extraction_dir: Path,
    expected_image_count: int,
    url: str,
    md5: str,
    expected_classes: set[str] | None = None,
) -> None:
    if _archive_matches_extraction(
        gtsrb_root,
        archive_name,
        member_prefix,
        extraction_dir,
        expected_image_count,
        expected_classes,
    ):
        return

    if extraction_dir.exists():
        shutil.rmtree(extraction_dir)

    download_and_extract_archive(
        url=f"{GTSRB_BASE_URL}{url}",
        download_root=str(gtsrb_root),
        md5=md5,
    )

    if not _archive_matches_extraction(
        gtsrb_root,
        archive_name,
        member_prefix,
        extraction_dir,
        expected_image_count,
        expected_classes,
    ):
        raise RuntimeError(
            f"GTSRB extraction is incomplete after re-extracting {archive_name}"
        )


def _test_labels_are_complete(path: Path) -> bool:
    if not path.is_file():
        return False

    try:
        with path.open(newline="", encoding="utf-8-sig") as labels_file:
            rows = list(csv.DictReader(
                labels_file, delimiter=";", skipinitialspace=True
            ))
    except (OSError, csv.Error):
        return False

    return (
        len(rows) == TEST_IMAGE_COUNT
        and {row.get("ClassId") for row in rows} == {str(i) for i in range(43)}
    )


if __name__ == "__main__":
    root = Path("/data")
    gtsrb_root = root / "gtsrb"
    test_labels = gtsrb_root / "GT-final_test.csv"

    if not _test_labels_are_complete(test_labels):
        download_and_extract_archive(
            url=f"{GTSRB_BASE_URL}GTSRB_Final_Test_GT.zip",
            download_root=str(gtsrb_root),
            md5="fe31e9c9270bbcd7b84b7f21a9d9d9e5",
        )
        if not _test_labels_are_complete(test_labels):
            raise RuntimeError("GTSRB test labels are incomplete after download")

    _ensure_archive_extracted(
        gtsrb_root=gtsrb_root,
        archive_name="GTSRB-Training_fixed.zip",
        member_prefix="GTSRB/Training/",
        extraction_dir=gtsrb_root / "GTSRB" / "Training",
        expected_image_count=TRAINING_IMAGE_COUNT,
        url="GTSRB-Training_fixed.zip",
        md5="513f3c79a4c5141765e10e952eaa2478",
        expected_classes=GTSRB_CLASSES,
    )
    _ensure_archive_extracted(
        gtsrb_root=gtsrb_root,
        archive_name="GTSRB_Final_Test_Images.zip",
        member_prefix="GTSRB/Final_Test/Images/",
        extraction_dir=gtsrb_root / "GTSRB" / "Final_Test" / "Images",
        expected_image_count=TEST_IMAGE_COUNT,
        url="GTSRB_Final_Test_Images.zip",
        md5="c7e4e6327067d32654124b0fe9e82185",
    )

    train_dataset = GTSRB(root=str(root), split="train", download=False)
    test_dataset = GTSRB(root=str(root), split="test", download=False)
    print(
        "GTSRB initialized: "
        f"train={len(train_dataset)} images, "
        f"classes={len(GTSRB_CLASSES)}, test={len(test_dataset)} images"
    )
