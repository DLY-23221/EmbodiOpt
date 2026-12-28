"""Download resumable Qwen3.5-4B model files or verify the installed snapshot."""
import argparse
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/Qwen3.5-4B"
SNAPSHOT = "f09dfc75214c5f2f4940ae6a26c126ce93828a9b"
MANIFEST = Path(__file__).with_suffix(".sha256")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not args.check_only:
        WEIGHTS.mkdir(parents=True, exist_ok=True)
    for line in MANIFEST.read_text().splitlines():
        checksum, name = line.split()
        if Path(name).name != name:
            raise ValueError(name)
        path = WEIGHTS / name
        if not path.exists() and not args.check_only:
            partial = path.with_suffix(path.suffix + ".part")
            if not partial.exists() or digest(partial) != checksum:
                subprocess.run(["curl","--proto","=https","--proto-redir","=https","-fL",
                                "--retry","3","--connect-timeout","20","-C","-","-o",str(partial),
                                f"https://modelscope.cn/models/Qwen/Qwen3.5-4B/resolve/{SNAPSHOT}/{name}"],
                               check=True)
            if digest(partial) != checksum:
                raise SystemExit(f"校验失败，已保留下载片段，请检查 {partial}")
            partial.rename(path)
        elif not path.is_file() or digest(path) != checksum:
            raise SystemExit(f"缺少文件或校验失败，请检查 {path}")
        print("OK", name, flush=True)


if __name__ == "__main__":
    main()
