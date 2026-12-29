"""Fetch the OpenALPR US end-to-end benchmark for evaluation only."""

from pathlib import Path
import json
import hashlib
import urllib.request
import concurrent.futures
import time


def main():
    root = Path("data/staged/v5/us")
    root.mkdir(exist_ok=True, parents=True)
    index = root / "files.json"
    if not index.exists():
        index.write_bytes(
            urllib.request.urlopen(
                "https://api.github.com/repos/openalpr/benchmarks/contents/endtoend/us",
                timeout=30,
            ).read()
        )

    def fetch(item):
        path = root / item["name"]
        assert path.parent == root
        if path.suffix not in (".jpg", ".txt", ".png"):
            return False
        url = item["download_url"]
        assert url.startswith("https://raw.githubusercontent.com/openalpr/benchmarks/")
        for retry in range(3):
            try:
                raw = (
                    path.read_bytes()
                    if path.exists()
                    else urllib.request.urlopen(url, timeout=20).read()
                )
                if (
                    hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                    != item["sha"]
                ):
                    return False
                if not path.exists():
                    path.write_bytes(raw)
                return True
            except OSError:
                time.sleep(1)
        return False

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        rows = json.loads(index.read_text())
        print(sum(pool.map(fetch, rows)), len(rows))


if __name__ == "__main__":
    main()
