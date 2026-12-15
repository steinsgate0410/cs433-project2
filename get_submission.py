"""Fetch or open the model archive associated with this checkout. No training or inference."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


REPOSITORY = "steinsgate0410/cs433-project2"
TAG = "v1.0.0-rc.1"
FILENAME = "CS433_Focus_RL200_candidate.zip"
SHA256 = "a4ec9661760141dc46eec98fa68397980653597c25027a320090e1d2e7bc2ca2"
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="Local ZIP. Omit to use gh release download.")
    source = parser.parse_args().archive
    target = ROOT / "submission"
    if target.exists() or target.is_symlink():
        raise SystemExit(f"Destination already exists. Leaving it untouched: {target}")
    with tempfile.TemporaryDirectory(prefix=".cs433-unpack-", dir=ROOT) as folder:
        scratch = Path(folder)
        if source is None:
            if not shutil.which("gh"):
                raise SystemExit("Install GitHub CLI or pass the downloaded ZIP as the first argument.")
            source = scratch / FILENAME
            subprocess.run(["gh", "release", "download", TAG, "--repo", REPOSITORY,
                            "--pattern", FILENAME, "--dir", str(scratch)], check=True)
        h = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
            if h.hexdigest() != SHA256:
                raise SystemExit("Unexpected archive SHA-256. Check the release tag and download again.")
            stream.seek(0)
            with zipfile.ZipFile(stream) as package:
                package.extractall(scratch)
        model = scratch / "submission"
        for name in ("experiment.sh", "training_recipe.json", "fill_data_card.py"):
            if (model / name).read_bytes() != (ROOT / "runs" / name).read_bytes():
                raise SystemExit(f"The packaged {name} differs from this checkout.")
        model.rename(target)
    print(f"Verified and extracted {target}")


if __name__ == "__main__":
    main()
