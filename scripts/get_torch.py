"""Download and install PyTorch reliably, even on a connection that keeps dropping.

pip restarts the ~2.6 GB torch download from zero whenever the connection drops. This script:
  1. reads the PyTorch index for your CUDA version (or CPU),
  2. picks the newest torch that has a torchaudio of the SAME version for your Python/OS,
  3. downloads both with resume support (curl -C -, retried until complete),
  4. checks the SHA256 from the index, then pip-installs the files.

    python scripts/get_torch.py                 # CUDA 12.6 (GTX 10xx and newer)
    python scripts/get_torch.py --cuda cu128    # newer CUDA (RTX 50xx)
    python scripts/get_torch.py --cuda cpu      # no NVIDIA GPU
    python scripts/get_torch.py --dry-run       # only show what would be downloaded
"""
import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

INDEX = "https://download.pytorch.org/whl/{cuda}/{pkg}/"


def supported_tags():
    try:
        from packaging import tags
    except ImportError:
        from pip._vendor.packaging import tags
    return [str(t) for t in tags.sys_tags()]


def wheels(cuda, pkg):
    """{version: (url, sha256, filename)} for wheels that install on this Python/OS."""
    html = urllib.request.urlopen(INDEX.format(cuda=cuda, pkg=pkg), timeout=60).read().decode()
    ok = supported_tags()
    rank = {t: i for i, t in enumerate(ok)}
    found = {}
    for href in re.findall(r'href="([^"]+\.whl#sha256=[0-9a-f]+)"', html):
        url, sha = href.split("#sha256=")
        if url.startswith("/"):
            url = "https://download.pytorch.org" + url
        fname = urllib.parse.unquote(url.rsplit("/", 1)[1])
        m = re.match(rf"{pkg}-([0-9.]+)(\+[a-z0-9]+)?-(.+)\.whl$", fname)
        if not m:
            continue
        ver, tag = m.group(1), m.group(3)
        parts = tag.rsplit("-", 2)
        if len(parts) != 3:
            continue
        py, abi, plats = parts
        best = min((rank.get(f"{py}-{abi}-{p}", 10**9) for p in plats.split(".")), default=10**9)
        if best < 10**9 and (ver not in found or best < found[ver][3]):
            found[ver] = (url, sha, fname, best)
    return {v: x[:3] for v, x in found.items()}


def vkey(v):
    return tuple(int(x) for x in v.split("."))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest: Path, expected, tries=200):
    if dest.exists() and sha256(dest) == expected:
        print(f"  already downloaded: {dest.name}")
        return
    curl = shutil.which("curl")
    for i in range(tries):
        if curl:
            r = subprocess.run([curl, "-L", "-C", "-", "--retry", "5", "--retry-delay", "3",
                                "--connect-timeout", "30", "-#", "-o", str(dest), url])
            done = r.returncode == 0
        else:  # resume with urllib
            have = dest.stat().st_size if dest.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "ab") as f:
                    shutil.copyfileobj(resp, f, 1 << 20)
                done = True
            except OSError as e:
                print(f"  connection dropped ({e}); resuming...")
                done = False
        if done:
            if sha256(dest) == expected:
                print(f"  OK {dest.name}")
                return
            print("  checksum mismatch: starting this file again")
            dest.unlink()
        time.sleep(3)
    sys.exit(f"could not download {url}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuda", default="cu126", help="cu126 (default), cu128, cu118 or cpu")
    ap.add_argument("--version", help="force a torch version, e.g. 2.11.0")
    ap.add_argument("--dir", default="wheels", help="where to keep the downloaded files")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    print(f"Python {sys.version.split()[0]} | looking up PyTorch wheels for {a.cuda} ...")
    t, ta = wheels(a.cuda, "torch"), wheels(a.cuda, "torchaudio")
    both = sorted(set(t) & set(ta), key=vkey)
    if a.version:
        both = [v for v in both if v == a.version]
    if not both:
        sys.exit("no matching torch + torchaudio for this Python/OS; try Python 3.10-3.12 or another --cuda")
    ver = both[-1]
    print(f"torch {ver} + torchaudio {ver} ({a.cuda})")
    files = []
    for name, url, sha in ((t[ver][2], t[ver][0], t[ver][1]), (ta[ver][2], ta[ver][0], ta[ver][1])):
        print(f"  {name}\n    {url}")
        files.append((name, url, sha))
    if a.dry_run:
        return
    d = Path(a.dir)
    d.mkdir(exist_ok=True)
    for name, url, sha in files:
        download(url, d / name, sha)
    subprocess.check_call([sys.executable, "-m", "pip", "install"] + [str(d / n) for n, _, _ in files])
    # keep this exact build: later installs must not swap it for a CPU-only torch
    (d / "constraints.txt").write_text(f"torch=={ver}\ntorchaudio=={ver}\n")
    subprocess.call([sys.executable, "-c",
                     "import torch;print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"])
    print(f"\nNext:  pip install -c {d / 'constraints.txt'} -r requirements.txt")


if __name__ == "__main__":
    main()
