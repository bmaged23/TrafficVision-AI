from pathlib import Path
import urllib.request as u
import urllib.parse as url
import json
import concurrent.futures


def main():
    d = Path("data/staged/v5/vertical")
    d.mkdir(exist_ok=True, parents=True)

    def get(start):
        path = d / f"index{start}.json"
        q = url.urlencode(
            dict(
                dataset="tanganke/stanford_cars",
                config="default",
                split="train",
                offset=start,
                length=100,
            )
        )
        path.write_bytes(
            u.urlopen(
                "https://datasets-server.huggingface.co/rows?" + q, timeout=100
            ).read()
        )
        rows = json.loads(path.read_text())["rows"]
        print(start, len(rows), flush=True)
        return [r for r in rows if 144 <= r["row"]["label"] <= 148]

    def download(row):
        assert 144 <= row["row"]["label"] <= 148
        path = d / str(row["row_idx"])
        try:
            if not path.exists():
                path.write_bytes(
                    u.urlopen(row["row"]["image"]["src"], timeout=20).read()
                )
            return 1
        except OSError:
            return 0

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        rows = sum(pool.map(get, [2100, 2200, 2300]), [])
        print(sum(pool.map(download, rows)))


if __name__ == "__main__":
    main()
