"""Retrieve only the labeled transaction file, with a pinned digest."""

import hashlib
import subprocess

from .features import DATA

SHA256 = "3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642"
URL = (
    "https://huggingface.co/datasets/aliceczr/ieee-fraud-detection/resolve/"
    "c908df307713c748cc348e3049369f16333e2b5c/train_transaction.csv"
)


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected IEEE-CIS file digest: {path}")


if __name__ == "__main__":
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        tmp = DATA.with_suffix(".part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", URL, "-o", str(tmp)], check=True)
        verify(tmp)
        tmp.replace(DATA)
    else:
        verify(DATA)
