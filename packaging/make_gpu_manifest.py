"""Resolve official wheels at build time; no pip or resolver is needed by users."""

import io
import json
from pathlib import Path
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent


class _RemoteWheel(io.RawIOBase):
    """Seekable view of an HTTPS wheel; fetch only ZIP directory ranges."""

    def __init__(self, url, size, opener):
        self.url = url
        self.size = size
        self.offset = 0
        self.opener = opener

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        if whence == 1:
            offset += self.offset
        elif whence == 2:
            offset += self.size
        elif whence != 0:
            raise ValueError("Invalid seek")
        if offset < 0:
            raise OSError("Negative seek")
        self.offset = offset
        return offset

    def read(self, size=-1):
        size = min(self.size - self.offset, size if size >= 0 else self.size)
        if size <= 0:
            return b""
        end = self.offset + size - 1
        request = urllib.request.Request(self.url, headers={
            "Range": f"bytes={self.offset}-{end}",
            "Accept-Encoding": "identity",
        })
        with self.opener(request) as response:
            if response.status != 206 or response.headers.get("Content-Range", "") != f"bytes {self.offset}-{end}/{self.size}":
                raise OSError("Wheel server did not honor ZIP range request")
            data = response.read(size + 1)
        if len(data) != size:
            raise OSError("Truncated ZIP directory response")
        self.offset += size
        return data


def unpacked_size(url, compressed_size, opener):
    with _RemoteWheel(url, compressed_size, opener) as source, zipfile.ZipFile(source) as archive:
        return sum((item.file_size + 4095) // 4096 * 4096 for item in archive.infolist() if not item.is_dir())


def main():
    if sys.platform not in ("win32", "linux"):
        return
    from paranam.gpu_runtime import platform_key, validate_url, manifest_id, _open

    reports = {}
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    for flavor in ("cpu", "cu128"):
        output = build / f"torch-{flavor}-report.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--dry-run",
                "--ignore-installed",
                "--only-binary=:all:",
                "--report",
                str(output),
                "torch==2.10.0",
                "--index-url",
                f"https://download.pytorch.org/whl/{flavor}",
            ],
            check=True,
        )
        reports[flavor] = json.loads(output.read_text(encoding="utf-8"))
    base = {
        item["metadata"]["name"].lower(): item["metadata"]["version"]
        for item in reports["cpu"]["install"]
    }
    wheels = []
    for item in reports["cu128"]["install"]:
        name = item["metadata"]["name"].lower()
        info = item["download_info"]
        if name != "torch" and base.get(name) == item["metadata"]["version"]:
            continue  # Identical dependencies already shipped in the CPU application.
        digest = info["archive_info"]["hashes"]["sha256"]
        url = info["url"]
        validate_url(url)
        filename = urllib.parse.unquote(Path(urllib.parse.urlparse(url).path).name)
        if not filename.endswith(".whl"):
            raise RuntimeError("GPU components must be prebuilt wheels")
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD"), timeout=60
        ) as response:
            size = int(response.headers.get("Content-Length", "0"))
        wheel = dict(
            name=name,
            version=item["metadata"]["version"],
            url=url,
            filename=filename,
            sha256=digest,
            size=size,
        )
        if size:
            try:
                wheel["unpacked_size"] = unpacked_size(url, size, _open)
                print(f"{name}: {size:,} compressed bytes; {wheel['unpacked_size']:,} allocated bytes (ZIP directory)")
            except (OSError, ValueError, zipfile.BadZipFile) as error:
                # Some CDN edges reject Range. The local installer will read
                # the exact directory after downloading the verified wheel.
                print(f"{name}: ZIP directory range unavailable ({type(error).__name__}); check at install time")
        wheels.append(wheel)
    manifest = dict(
        schema=1,
        platform=platform_key(),
        python=f"{sys.version_info.major}.{sys.version_info.minor}",
        torch="2.10.0+cu128",
        cuda="12.8",
        wheels=sorted(wheels, key=lambda x: x["name"]),
    )
    manifest["id"] = manifest_id(manifest)
    target = ROOT / "paranam" / "assets" / f"gpu-{platform_key()}.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"GPU manifest: {len(wheels)} official wheels, {sum(w['size'] for w in wheels):,} bytes"
    )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
