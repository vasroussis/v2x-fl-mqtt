from pathlib import Path

from torchvision.datasets import GTSRB
from torchvision.datasets.utils import download_and_extract_archive


if __name__ == "__main__":
    root = Path("/data")
    gtsrb_root = root / "gtsrb"
    test_labels = gtsrb_root / "GT-final_test.csv"

    # torchvision skips test downloads when the image directory already exists.
    if not test_labels.exists():
        download_and_extract_archive(
            url=(
                "https://sid.erda.dk/public/archives/"
                "daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip"
            ),
            download_root=str(gtsrb_root),
            md5="fe31e9c9270bbcd7b84b7f21a9d9d9e5",
        )

    GTSRB(root=str(root), split="train", download=True)
    GTSRB(root=str(root), split="test", download=True)
