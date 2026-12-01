import json
import os
import re
import struct

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(PROJ, "work")

with open(os.path.join(WORK, "loader_out", "EBOOT.loader.json")) as f:
    ldr = json.load(f)
with open(os.path.join(WORK, "imports_named.json")) as f:
    imps = json.load(f)
with open(os.path.join(WORK, "EBOOT.ELF"), "rb") as f:
    elf = f.read()

e_shoff = struct.unpack(">Q", elf[40:48])[0]
e_shentsize, e_shnum, e_shstrndx = struct.unpack(">HHH", elf[58:64])
shstr_off = 0
if e_shstrndx < e_shnum:
    sh_off_entry = e_shoff + e_shstrndx * e_shentsize
    shstr_off = struct.unpack(">Q", elf[sh_off_entry + 24 : sh_off_entry + 32])[0]

sections = []
for i in range(e_shnum):
    off = e_shoff + i * e_shentsize
    sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack(">IIQQQQ", elf[off : off + 40])
    name = ""
    if shstr_off and shstr_off + sh_name < len(elf):
        end = elf.find(b"\x00", shstr_off + sh_name)
        if end != -1:
            name = elf[shstr_off + sh_name : end].decode("ascii", "ignore")
    sections.append((i, name, sh_type, sh_flags, sh_addr, sh_offset, sh_size))

by_lib = {}
unnamed = []
for imp in imps:
    lib = imp.get("library", "?")
    by_lib.setdefault(lib, []).append(imp)
    if not imp.get("name"):
        unnamed.append(imp)

strs = re.findall(rb"[ -~]{4,120}", elf)
interesting = []
for s in strs:
    sl = s.lower()
    if any(k in sl for k in [b".sprx", b".spu", b".self", b".pam", b"shader", b"spurs", b"boku", b"bcjs", b"/dev_bdvd", b"/app_home", b"/dev_hdd"]):
        interesting.append(s.decode("ascii", "ignore"))

lines = []
lines.append("=== BCJS30010 EBOOT.ELF ANALYSIS ===")
lines.append(json.dumps(ldr, indent=2))
lines.append("--- ELF Sections ---")
for i, name, st, sf, sa, so, ss in sections:
    if ss > 0 or st != 0:
        lines.append(f"  [{i:2d}] {name:20s} type={st:#x} flags={sf:#x} addr={sa:#010x} off={so:#08x} size={ss:#x}")

lines.append(f"Total imports: {len(imps)}, unnamed: {len(unnamed)}")
lines.append("--- Unnamed NIDs ---")
for u in unnamed:
    lines.append(f"  {u['library']}: {u['nid']} (stub {u['stub']})")
lines.append("--- Imports by Library ---")
for lib, items in sorted(by_lib.items(), key=lambda kv: -len(kv[1])):
    names = [x.get("name") or x.get("nid") for x in items]
    lines.append(f"[{lib}] ({len(items)}): " + ", ".join(names))
lines.append("--- Interesting ELF Strings (first 60) ---")
for s in interesting[:60]:
    lines.append("  " + s)

report = "\n".join(lines)
with open(os.path.join(WORK, "eboot_analysis.txt"), "w", encoding="utf-8") as f:
    f.write(report)
print(report)
