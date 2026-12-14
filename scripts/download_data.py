"""Restore only the two required original files from the official UCI archive."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DESTINATION = Path(__file__).resolve().parents[1] / "data"


def main():
    with urlopen(URL, timeout=60) as response:
        payload = response.read()
    with ZipFile(BytesIO(payload)) as outer:
        with ZipFile(BytesIO(outer.read("bank-additional.zip"))) as inner:
            files = {
                name: inner.read(f"bank-additional/{name}")
                for name in ["bank-additional-full.csv", "bank-additional-names.txt"]
            }
    # Read expected members explicitly rather than extracting arbitrary paths.
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (DESTINATION / name).write_bytes(content)
        print(f"Restored {name}: {len(content):,} bytes")


if __name__ == "__main__":
    main()
