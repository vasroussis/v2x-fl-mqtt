from pathlib import Path
from zipfile import ZipFile

from torchvision.datasets import GTSRB
from torchvision.datasets.utils import download_and_extract_archive


GTSRB_BASE_URL = (
    "https://sid.erda.dk/public/archives/"
    "daaeac0d7ce1152aea9b61d9f1e19370/"
)


def _test_images_match_archive(gtsrb_root: Path) -> bool:
    archive_path = gtsrb_root / "GTSRB_Final_Test_Images.zip"
    if not archive_path.is_file():
        return False

    image_prefix = "GTSRB/Final_Test/Images/"
    with ZipFile(archive_path) as archive:
        image_files = [
            member
            for member in archive.infolist()
            if member.filename.startswith(image_prefix) and not member.is_dir()
        ]
        if not image_files:
            return False

        for member in image_files:
            image_path = gtsrb_root.joinpath(*member.filename.split("/"))
            if (
                not image_path.is_file()
                or image_path.stat().st_size != member.file_size
            ):
                return False

    return True


if __name__ == "__main__":
    root = Path("/data")
    gtsrb_root = root / "gtsrb"
    test_labels = gtsrb_root / "GT-final_test.csv"

    if not test_labels.exists():
        download_and_extract_archive(
            url=f"{GTSRB_BASE_URL}GTSRB_Final_Test_GT.zip",
            download_root=str(gtsrb_root),
            md5="fe31e9c9270bbcd7b84b7f21a9d9d9e5",
        )

    if not _test_images_match_archive(gtsrb_root):
        download_and_extract_archive(
            url=f"{GTSRB_BASE_URL}GTSRB_Final_Test_Images.zip",
            download_root=str(gtsrb_root),
            md5="c7e4e6327067d32654124b0fe9e82185",
        )

    GTSRB(root=str(root), split="train", download=True)
    GTSRB(root=str(root), split="test", download=True)
