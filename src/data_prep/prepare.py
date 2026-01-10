"""
Extract raw data archives.

Usage:
    python src/data_prep/prepare.py --root /path/to/project
"""

import argparse
import subprocess
from pathlib import Path


def extract_archives(root: Path):
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    archive_7z = root / "Кодексы и инструкции.7z"
    archive_rar = root / "Примеры постановлений.rar"

    if archive_7z.exists() and not (raw_dir / "Кодексы и инструкции").exists():
        print("Extracting Кодексы и инструкции.7z ...")
        subprocess.run(["7z", "x", str(archive_7z), f"-o{raw_dir}", "-y"], check=True)
    else:
        print("Кодексы и инструкции — already extracted or archive missing")

    if archive_rar.exists() and not (raw_dir / "Примеры постановлений").exists():
        print("Extracting Примеры постановлений.rar ...")
        result = subprocess.run(
            ["7z", "x", str(archive_rar), f"-o{raw_dir}", "-y"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print("  7z failed on RAR5, trying unar (ignoring partial failures)...")
            r = subprocess.run(["unar", "-o", str(raw_dir), str(archive_rar)])
            if r.returncode != 0:
                print(f"  Warning: unar exited with code {r.returncode}, some files may be missing")
    else:
        print("Примеры постановлений — already extracted or archive missing")

    print("\nExtracted contents:")
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file() and not p.name.startswith("~$"):
            print(f"  {p.relative_to(raw_dir)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".", help="Project root directory")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    print(f"Project root: {root}\n")
    extract_archives(root)
    print("\nDone!")


if __name__ == "__main__":
    main()
