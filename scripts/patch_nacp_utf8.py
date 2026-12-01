# -*- coding: utf-8 -*-
"""Patch Switch control.nacp language entries with exact UTF-8 metadata.

devkitPro's Windows nacptool.exe encodes CLI arguments using the active ANSI
code page (e.g. CP936 on Chinese Windows), whereas Horizon OS requires UTF-8
for NacpLanguageEntry::name[0x200] and NacpLanguageEntry::author[0x100].
"""

import argparse
import sys
from pathlib import Path

NACP_SIZE = 0x4000
LANG_COUNT = 16
LANG_STRIDE = 0x300
NAME_SIZE = 0x200
AUTHOR_SIZE = 0x100

DEFAULT_TITLE = "Boku no Natsuyasumi 3"
DEFAULT_AUTHOR = "B站_不能说的秘密_"


def patch_nacp(nacp_path: Path, title: str, author: str) -> None:
    """Write UTF-8 title and author strings into all 16 NACP language slots."""
    raw = bytearray(nacp_path.read_bytes())
    if len(raw) != NACP_SIZE:
        raise ValueError(f"Expected {NACP_SIZE}-byte NACP, got {len(raw)} bytes: {nacp_path}")

    title_bytes = title.encode("utf-8")
    author_bytes = author.encode("utf-8")
    if len(title_bytes) >= NAME_SIZE:
        raise ValueError(f"UTF-8 title exceeds {NAME_SIZE - 1} bytes: {len(title_bytes)}")
    if len(author_bytes) >= AUTHOR_SIZE:
        raise ValueError(f"UTF-8 author exceeds {AUTHOR_SIZE - 1} bytes: {len(author_bytes)}")

    padded_title = title_bytes.ljust(NAME_SIZE, b"\x00")
    padded_author = author_bytes.ljust(AUTHOR_SIZE, b"\x00")

    for i in range(LANG_COUNT):
        base = i * LANG_STRIDE
        raw[base : base + NAME_SIZE] = padded_title
        raw[base + NAME_SIZE : base + LANG_STRIDE] = padded_author

    nacp_path.write_bytes(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch NACP language entries with UTF-8 strings.")
    parser.add_argument("nacp", type=Path, help="Path to control.nacp")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="UTF-8 application title")
    parser.add_argument("--author", default=DEFAULT_AUTHOR, help="UTF-8 publisher/author string")
    args = parser.parse_args()
    patch_nacp(args.nacp, args.title, args.author)
    return 0


if __name__ == "__main__":
    sys.exit(main())
