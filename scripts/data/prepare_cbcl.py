"""将 CBCL 的训练和测试归档转换为分目录保存的灰度 PNG。"""

import argparse
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from PIL import Image


def prepare_split(archive_path, output_dir, split, size):
    counts = {"face": 0, "non-face": 0}
    seen = {label: set() for label in counts}
    for label in counts:
        (output_dir / split / label).mkdir(parents=True)

    duplicates = 0
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.lower().endswith(".pgm"):
                continue
            path = PurePosixPath(member.name)
            label = path.parent.name
            if len(path.parts) != 3 or path.parts[0] != split or label not in counts:
                raise ValueError(f"CBCL 样本不在预期的 {split} 目录下：{member.name}")

            with archive.extractfile(member) as source, Image.open(source) as image:
                if image.size != (19, 19) or image.mode != "L":
                    raise ValueError(f"CBCL 样本需要为 19×19 灰度图：{member.name}")
                if split == "train":
                    pixels = image.tobytes()
                    if pixels in seen[label]:
                        duplicates += 1
                        continue
                    seen[label].add(pixels)

                destination = output_dir / split / label / path.with_suffix(".png").name
                with destination.open("xb") as png:
                    image.resize((size, size), Image.Resampling.BILINEAR).save(png, format="PNG")
                counts[label] += 1

    if not all(counts.values()):
        raise ValueError(f"{archive_path} 需要同时包含人脸和非人脸样本")
    return counts, duplicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/cbcl"))
    parser.add_argument("--size", type=int, default=24)
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size 必须大于零")
    if args.output_dir.exists():
        parser.error("输出目录已存在，请用 --output-dir 指定新的目录")

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as workspace:
        staging = Path(workspace) / "prepared"
        for split in ("train", "test"):
            archive_path = args.raw_dir / f"face.{split}.tar.gz"
            counts, duplicates = prepare_split(archive_path, staging, split, args.size)
            print(f"{split}: {counts['face']} 张人脸，{counts['non-face']} 张非人脸，去重 {duplicates} 张")
        staging.rename(args.output_dir)


if __name__ == "__main__":
    main()
