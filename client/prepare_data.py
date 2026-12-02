from torchvision.datasets import GTSRB


if __name__ == "__main__":
    GTSRB(root="/data", split="train", download=True)
    GTSRB(root="/data", split="test", download=True)
