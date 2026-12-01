import argparse
import os
import shutil
import struct
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ISO = os.path.join(PROJ, "我的暑假3-汉化正式版v1.4.iso")
DEFAULT_OUT = os.path.join(PROJ, "deploy", "switch", "boku3-nx")
DEFAULT_ELF = os.path.join(PROJ, "work", "EBOOT.ELF")
DEFAULT_NRO = os.path.join(PROJ, "build_nx", "boku3_nx.nro")


def iter_iso_ps3_game(f):
    """Yield (rel_path_under_ps3_game, lba, size) for all files under PS3_GAME."""
    f.seek(0x8000)
    pvd = f.read(2048)
    if len(pvd) < 190 or pvd[1:6] != b"CD001":
        raise RuntimeError("Invalid ISO9660 Primary Volume Descriptor")
    root = pvd[156:190]
    root_lba = struct.unpack("<I", root[2:6])[0]
    root_len = struct.unpack("<I", root[10:14])[0]

    def walk(lba, length, prefix=""):
        f.seek(lba * 2048)
        data = f.read(length)
        pos = 0
        while pos < len(data):
            rec_len = data[pos]
            if rec_len == 0:
                next_sec = ((pos // 2048) + 1) * 2048
                if next_sec >= len(data):
                    break
                pos = next_sec
                continue
            ext_lba = struct.unpack("<I", data[pos + 2 : pos + 6])[0]
            ext_len = struct.unpack("<I", data[pos + 10 : pos + 14])[0]
            flags = data[pos + 25]
            name_len = data[pos + 32]
            name = data[pos + 33 : pos + 33 + name_len].decode("ascii", "ignore")
            pos += rec_len
            if name in ("\x00", "\x01"):
                continue
            if ";" in name:
                name = name.split(";", 1)[0]
            full = (prefix + "/" + name) if prefix else name
            if flags & 2:
                yield from walk(ext_lba, ext_len, full)
            else:
                if full.startswith("PS3_GAME/"):
                    yield full[len("PS3_GAME/") :], ext_lba, ext_len

    yield from walk(root_lba, root_len)


def main():
    parser = argparse.ArgumentParser(
        description="Stage BCJS30010 data from ISO + boku3_nx.nro + EBOOT.ELF for Switch SD card."
    )
    parser.add_argument("--iso", default=DEFAULT_ISO, help="Path to PS3 ISO")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output directory (sdmc:/switch/boku3-nx)")
    parser.add_argument("--elf", default=DEFAULT_ELF, help="Decrypted EBOOT.ELF")
    parser.add_argument("--nro", default=DEFAULT_NRO, help="Built boku3_nx.nro")
    parser.add_argument("--check-only", action="store_true", help="List ISO PS3_GAME entries without extracting")
    args = parser.parse_args()

    if not os.path.isfile(args.iso):
        print(f"ERROR: ISO not found: {args.iso}", file=sys.stderr)
        return 1

    with open(args.iso, "rb") as f:
        entries = list(iter_iso_ps3_game(f))

        total_bytes = sum(sz for rel, _, sz in entries if rel.upper() != "USRDIR/EBOOT.BIN")
        print(f"Found {len(entries)} files under PS3_GAME/ ({total_bytes / (1024*1024):.2f} MiB excluding EBOOT.BIN)")

        if args.check_only:
            for rel, lba, sz in entries[:25]:
                print(f"  {rel:48s}  LBA={lba:8d}  {sz:12d} bytes")
            if len(entries) > 25:
                print(f"  ... ({len(entries) - 25} more files)")
            return 0

        os.makedirs(args.out, exist_ok=True)
        for rel, lba, sz in entries:
            if rel.upper() == "USRDIR/EBOOT.BIN":
                continue
            dst = os.path.join(args.out, rel.replace("/", os.sep))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isfile(dst) and os.path.getsize(dst) == sz:
                continue
            f.seek(lba * 2048)
            remaining = sz
            with open(dst, "wb") as out_f:
                while remaining > 0:
                    chunk = f.read(min(remaining, 4 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {rel}")
                    out_f.write(chunk)
                    remaining -= len(chunk)
            print(f"Extracted {rel} ({sz} bytes)")

    if os.path.isfile(args.elf):
        dst_elf = os.path.join(args.out, "EBOOT.ELF")
        shutil.copy2(args.elf, dst_elf)
        print(f"Copied EBOOT.ELF -> {dst_elf}")
    else:
        print(f"WARNING: EBOOT.ELF missing at {args.elf}")

    if os.path.isfile(args.nro):
        dst_nro = os.path.join(args.out, "boku3_nx.nro")
        shutil.copy2(args.nro, dst_nro)
        print(f"Copied boku3_nx.nro -> {dst_nro}")
    else:
        print(f"WARNING: boku3_nx.nro missing at {args.nro}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
