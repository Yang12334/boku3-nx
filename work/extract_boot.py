import os
import struct

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISO_PATH = os.path.join(PROJ, "我的暑假3-汉化正式版v1.4.iso")
WORK_DIR = os.path.join(PROJ, "work")

TARGETS = {
    "PS3_GAME/USRDIR/EBOOT.BIN;1": "EBOOT.BIN",
    "PS3_GAME/PARAM.SFO;1": "PARAM.SFO",
    "PS3_GAME/ICON0.PNG;1": "ICON0.PNG",
}

def find_iso_entries(f):
    f.seek(0x8000)
    pvd = f.read(2048)
    root = pvd[156:190]
    root_lba = struct.unpack("<I", root[2:6])[0]
    root_len = struct.unpack("<I", root[10:14])[0]
    found = {}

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
            full = prefix + name
            if flags & 2:
                walk(ext_lba, ext_len, full + "/")
            elif full in TARGETS:
                found[full] = (ext_lba, ext_len)

    walk(root_lba, root_len)
    return found

def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    with open(ISO_PATH, "rb") as f:
        entries = find_iso_entries(f)
        for iso_name, out_name in TARGETS.items():
            if iso_name not in entries:
                raise RuntimeError(f"Missing in ISO: {iso_name}")
            lba, length = entries[iso_name]
            out_path = os.path.join(WORK_DIR, out_name)
            f.seek(lba * 2048)
            remaining = length
            with open(out_path, "wb") as out_f:
                while remaining > 0:
                    chunk = f.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {iso_name}")
                    out_f.write(chunk)
                    remaining -= len(chunk)
            actual = os.path.getsize(out_path)
            print(f"Extracted {iso_name} -> {out_name}: {actual} bytes (expected {length})")
            assert actual == length

if __name__ == "__main__":
    main()
