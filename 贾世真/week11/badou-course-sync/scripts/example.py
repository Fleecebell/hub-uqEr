#!/usr/bin/env python3
"""Read-only preflight for one week of the local Badou chart gallery."""

import argparse
import re
import struct
import sys
from html.parser import HTMLParser
from pathlib import Path


class GalleryPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.weeks = []
        self.styles = []
        self.in_style = False

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "button" and "data-week" in values:
            self.weeks.append(values["data-week"])
        if tag == "style":
            self.in_style = True

    def handle_endtag(self, tag):
        if tag == "style":
            self.in_style = False

    def handle_data(self, data):
        if self.in_style:
            self.styles.append(data)


def check(root, week, keys):
    root = root.resolve(strict=True)
    page = GalleryPage()
    page.feed((root / "index.html").read_text(encoding="utf-8"))
    errors = []
    if page.weeks.count(str(week)) != 1:
        errors.append(f"Expected exactly one Week{week} filter button.")
    if not re.search(rf"\.w{week}(?![\w-])", "\n".join(page.styles)):
        errors.append(f"Missing inline .w{week} style.")
    if len(keys) != len(set(keys)):
        errors.append("Duplicate file keys supplied.")
    images = []
    for key in dict.fromkeys(keys):
        if not re.fullmatch(rf"w{week}_[a-z0-9_]+\.png", key):
            errors.append(f"Unexpected filename for Week{week}: {key}")
            continue
        path = root / key
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("must be a regular PNG in the gallery directory")
            with path.open("rb") as fp:
                header = fp.read(24)
            if len(header) != 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR":
                raise ValueError("missing valid PNG header")
            width, height = struct.unpack(">II", header[16:])
            if not width or not height:
                raise ValueError("invalid PNG dimensions")
            images.append(f"{key}: {width}x{height}")
        except (OSError, ValueError) as exc:
            errors.append(f"{key}: {exc}")
    return images, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("file_keys", nargs="+")
    args = parser.parse_args()
    if args.week < 1:
        parser.error("--week must be positive")
    try:
        images, errors = check(args.gallery, args.week, args.file_keys)
    except (OSError, UnicodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for image in images:
        print(image)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        return 1
    print(f"Week{args.week}: {len(images)} PNG header(s), filter and style checked locally.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
