import argparse
import csv
import json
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
VALIDATION_CACHE_NAME = ".gtsrb-validation.json"
VALIDATION_CACHE_VERSION = 1
VALIDATION_ARCHIVES = (
    "GTSRB_Final_Test_GT.zip",
    "GTSRB-Training_fixed.zip",
    "GTSRB_Final_Test_Images.zip",
)


def _dataset_signature(gtsrb_root: Path) -> dict | None:
    files = (
        *(gtsrb_root / name for name in VALIDATION_ARCHIVES),
        gtsrb_root / "GT-final_test.csv",
    )
    directories = (
        gtsrb_root / "GTSRB" / "Training",
        *(
            gtsrb_root / "GTSRB" / "Training" / class_id
            for class_id in sorted(GTSRB_CLASSES)
        ),
        gtsrb_root / "GTSRB" / "Final_Test" / "Images",
    )

    try:
        file_signatures = {}
        for path in files:
            if not path.is_file():
                return None
            stat = path.stat()
            file_signatures[str(path.relative_to(gtsrb_root))] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }

        directory_signatures = {}
        for path in directories:
            if not path.is_dir():
                return None
            stat = path.stat()
            directory_signatures[str(path.relative_to(gtsrb_root))] = {
                "mtime_ns": stat.st_mtime_ns,
            }
    except OSError:
        return None

    return {"files": file_signatures, "directories": directory_signatures}


def _validation_cache_matches(gtsrb_root: Path) -> bool:
    signature = _dataset_signature(gtsrb_root)
    if signature is None:
        return False

    cache_path = gtsrb_root / VALIDATION_CACHE_NAME
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False

    return cache == {
        "version": VALIDATION_CACHE_VERSION,
        "signature": signature,
    }


def _write_validation_cache(gtsrb_root: Path) -> None:
    signature = _dataset_signature(gtsrb_root)
    if signature is None:
        raise RuntimeError("Cannot cache validation for an incomplete GTSRB dataset")

    cache_path = gtsrb_root / VALIDATION_CACHE_NAME
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps({
            "version": VALIDATION_CACHE_VERSION,
            "signature": signature,
        }),
        encoding="utf-8",
    )
    temporary_path.replace(cache_path)


def _archive_matches_extraction(
    gtsrb_root: Path,
    archive_name: str,
    member_prefix: str,
    extraction_dir: Path,
    expected_image_count: int,
    expected_classes: set[str] | None = None,
    description: str | None = None,
) -> bool:
    description = description or archive_name
    archive_path = gtsrb_root / archive_name
    if not archive_path.is_file():
        print(f"[GTSRB] Missing archive: {archive_path}", flush=True)
        return False

    print(
        f"[GTSRB] Checking {description}: reading archive entries...",
        flush=True,
    )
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
        print(f"[GTSRB] Unable to read archive: {archive_path}", flush=True)
        return False

    if len(image_files) != expected_image_count:
        print(
            f"[GTSRB] {archive_name}: expected {expected_image_count} archive "
            f"images, found {len(image_files)}",
            flush=True,
        )
        return False
    if expected_classes is not None and archive_classes != expected_classes:
        print(f"[GTSRB] Class list mismatch in {archive_name}", flush=True)
        return False

    print(
        f"[GTSRB] Checking {description}: counting extracted images...",
        flush=True,
    )
    extracted_images = []
    for image in extraction_dir.rglob("*.ppm"):
        extracted_images.append(image)
        if len(extracted_images) % 5000 == 0:
            print(
                f"[GTSRB] {description}: found {len(extracted_images)} "
                "extracted images",
                flush=True,
            )
    if len(extracted_images) != expected_image_count:
        print(
            f"[GTSRB] {description}: expected {expected_image_count} images, "
            f"found {len(extracted_images)}",
            flush=True,
        )
        return False
    if expected_classes is not None:
        extracted_classes = {image.parent.name for image in extracted_images}
        if extracted_classes != expected_classes:
            print(f"[GTSRB] Class list mismatch in extracted {description}", flush=True)
            return False

    print(
        f"[GTSRB] Checking {description}: comparing extracted file sizes...",
        flush=True,
    )
    for index, member in enumerate(image_files, start=1):
        image_path = gtsrb_root.joinpath(*member.filename.split("/"))
        if (
            not image_path.is_file()
            or image_path.stat().st_size != member.file_size
        ):
            print(
                f"[GTSRB] Missing or incomplete extracted image: {image_path}",
                flush=True,
            )
            return False
        if index % 5000 == 0:
            print(
                f"[GTSRB] {description}: checked {index}/{len(image_files)} "
                "file sizes",
                flush=True,
            )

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
        print(f"[GTSRB] {archive_name} extraction is complete.", flush=True)
        return

    if extraction_dir.exists():
        print(
            f"[GTSRB] Re-extracting incomplete dataset split: {archive_name}",
            flush=True,
        )
        shutil.rmtree(extraction_dir)

    print(f"[GTSRB] Downloading/extracting {archive_name}...", flush=True)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify GTSRB data.")
    parser.add_argument(
        "--force-verify",
        action="store_true",
        help="ignore the validation cache and fully check every extracted image",
    )
    args = parser.parse_args()

    root = Path("/data")
    gtsrb_root = root / "gtsrb"
    test_labels = gtsrb_root / "GT-final_test.csv"

    if not args.force_verify and _validation_cache_matches(gtsrb_root):
        print(
            "[GTSRB] Cached validation matches the current archives, labels, "
            "and extraction directories; skipping the full image scan.",
            flush=True,
        )
        return

    print(
        "[GTSRB] Starting full dataset validation. This can take several "
        "minutes on a Windows bind mount.",
        flush=True,
    )
    print("[GTSRB] Checking test-label CSV...", flush=True)
    if not _test_labels_are_complete(test_labels):
        print("[GTSRB] Test labels are missing or incomplete; downloading them.", flush=True)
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
    _write_validation_cache(gtsrb_root)
    print(
        "GTSRB initialized: "
        f"train={len(train_dataset)} images, "
        f"classes={len(GTSRB_CLASSES)}, test={len(test_dataset)} images",
        flush=True,
    )
    print("[GTSRB] Validation cache saved.", flush=True)


if __name__ == "__main__":
    main()
