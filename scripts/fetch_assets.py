"""Install the pinned transport and numeric reference files without importing or extracting them."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "312a634da393eb4aaadcec222da5f6b13ecd645e"
BASE = f"https://raw.githubusercontent.com/DLY-23221/as2-person-follow/{REVISION}"
ASSETS = {
    "core/density65.json": "af80f206f232b882deebd20a9cee895c2d9e06d556ca7907c82b4d44e5dffe5b",
    "core/echo_reference.json": "9f46bbcd656abf5cb89c4370104e1eca531b463621320e1a6c384c302725ea4c",
    "core/echo_reference_b.json": "c1523d3377b461ba648f3eedf2058852a87c75e6c0c50bf0548008f2b7b0d23c",
    "core/empty68.json": "456eb439b5a7b414fb343ac9d9940fb9df7ad8fa45bc90daab89fa285e1d66d1",
    "core/fixed15.npz": "9e995f177fd90a4fe5cb9665a8e9a075e713d3d17d37fb64e2b0ac74c0cfb6b8",
    "core/pattern22.npz": "a291a377e21a9a792e2b0c32cf47850f002528d3631c45b02e51c4af390c8599",
    "core/ref65.json": "91ee5f620987e17f2d5d5066d55544ed3613231eb1b18756681ef9cd49510637",
    "core/reference17.npz": "d479b4fa8ef12f143a1ba22c1972d299abf48dae2f7dd878553dd01492bf084e",
    "core/self610.json": "c49279efbef5f5a308ac443c221e79898d6a33af11897e82101d873d83892a34",
    "sdk/vendor/cyclonedds-0.10.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "1194b03377e7644c7fb7230dd19b85eb363699d179459bdc5486974ec8d0fc0e",
    "sdk/vendor/unitree_sdk2py.zip": "8c167af3c745ed9c345d38b5b57515ab6a78b4b80aaaa93d5d6b3a5679288de6",
    "tests/fixtures/case348.json": "f694d25f43b5b0992317bb50482589d9def9504e9e1cf1c1f383f8f24bb2bcfe",
    "tests/fixtures/passage_1270.json": "791913631da7acac2809d520de11a7882a714648ada370da7f4c7ee5a71050d7",
    "tests/fixtures/sdk.jpg": "2988b343790d0d1ae1099a0d7ee9c18f95f34a712afb0646b16abb62a37ca6b2",
    "tests/fixtures/wall_r662.json": "d242c2d58f916277b586c1efffea6c48bb6e3dc8de14a4dc687f4d7a2d573fad",
}


def download(url):
    with urlopen(url, timeout=60) as response:
        return response.read(8 * 1024 * 1024)


def ensure(target, expected, fetch=download, *, source=None):
    data = target.read_bytes() if target.exists() else fetch(f"{BASE}/{source or target.name}")
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"{target.name} 校验失败，未覆盖已有文件")
    if not target.exists():
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            staged.write_bytes(data)
            target.hardlink_to(staged)


if __name__ == "__main__":
    for name, digest in ASSETS.items():
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        source = "app/case348.json" if name == "tests/fixtures/case348.json" else name
        ensure(target, digest, source=source)
        print(name, "SHA-256 OK")
