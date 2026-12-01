#!/usr/bin/env python3
"""
Extract and statically lift all 27 Boku3 SPU job binaries from EBOOT.ELF
(PT_LOAD[2] @ 0x10000000, file offset 0x006B0000) to native C sources.
"""
import os
import re
import shutil
import struct
import subprocess
import sys

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOLS_DIR = os.path.join(PROJ, "third_party", "ps3recomp", "tools")
sys.path.insert(0, TOOLS_DIR)
from wrap_spu_elf import wrap  # noqa: E402

EBOOT = os.path.join(PROJ, "deploy", "switch", "boku3-nx", "EBOOT.ELF")
LIFTER = os.path.join(TOOLS_DIR, "spu_lifter.py")
OUT_ROOT = os.path.join(PROJ, "work", "spu_lifted")

PT2_VADDR = 0x10000000
PT2_FOFF = 0x006B0000

JOBS = [
    # 9 Sony SGX audio jobs
    ("sgx_socisynth", 0x10056300, 0x0D190),
    ("sgx_dmix",      0x10063500, 0x08E60),
    ("sgx_eq",        0x1006C380, 0x04FF0),
    ("sgx_mix",       0x10071380, 0x03630),
    ("sgx_elverb",    0x10074A00, 0x06130),
    ("sgx_filter",    0x1007AB80, 0x04B10),
    ("sgx_ethru",     0x1007F700, 0x024F0),
    ("sgx_comp",      0x10081C00, 0x04350),
    ("sgx_delay",     0x10085F80, 0x100B0),
    # 18 game SPURS jobs
    ("game_job_00",   0x1004BA80, 0x0660),
    ("game_job_01",   0x1004C100, 0x0AB0),
    ("game_job_02",   0x1004CC00, 0x0170),
    ("game_job_03",   0x1004CD80, 0x0030),
    ("game_job_04",   0x1004CE00, 0x0310),
    ("game_job_05",   0x1004D180, 0x0400),
    ("game_job_06",   0x1004D600, 0x11D0),
    ("game_job_07",   0x1004E800, 0x0480),
    ("game_job_08",   0x1004ED00, 0x0A60),
    ("game_job_09",   0x1004F780, 0x0B60),
    ("game_job_10",   0x10050300, 0x0840),
    ("game_job_11",   0x10050B80, 0x09E0),
    ("game_job_12",   0x10051580, 0x0460),
    ("game_job_13",   0x10051A00, 0x0770),
    ("game_job_14",   0x10052180, 0x21A0),
    ("game_job_15",   0x10054380, 0x0EF0),
    ("game_job_16",   0x10055280, 0x0490),
    ("game_job_17",   0x10055780, 0x0B00),
]

_INC_RE = re.compile(r'#include\s+"(?:\.\./)+runtime/spu/([A-Za-z0-9_]+\.h)"')

# Jump-table targets missed by --auto-functions that would otherwise fall back
# to the SPU interpreter at runtime (causing heavy audio CPU stalls).
EXTRA_FUNCS = {
    "sgx_socisynth": ["0x2454", "0x24A4", "0x25AC"],
}

_RELATIVE_JUMP = {0x064}
_RELATIVE_CONT = {0x066, 0x040, 0x042, 0x044, 0x046}
_ABSOLUTE_JUMP = {0x060}
_ABSOLUTE_CONT = {0x062}
_INDIRECT_END  = {0x1A8, 0x1AA}


def compute_code_end(raw: bytes) -> int:
    """Walk direct branches from entry 0 (stopping before trailing ASCII/const
    rodata tables) so --auto-functions never disassembles rodata as code."""
    seen, work = set(), [0]
    hi = len(raw)
    while work:
        pc = work.pop()
        while 0 <= pc < hi and pc not in seen and not (pc & 3):
            seen.add(pc)
            w = struct.unpack_from(">I", raw, pc)[0]
            op9, op11 = w >> 23, w >> 21
            i16 = (w >> 7) & 0xFFFF
            if op9 in _RELATIVE_JUMP or op9 in _RELATIVE_CONT:
                rel = i16 - 0x10000 if i16 & 0x8000 else i16
                work.append((pc + (rel << 2)) & 0x3FFFF)
            elif op9 in _ABSOLUTE_JUMP or op9 in _ABSOLUTE_CONT:
                work.append((i16 << 2) & 0x3FFFF)
            if op9 in _RELATIVE_JUMP or op9 in _ABSOLUTE_JUMP or op11 in _INDIRECT_END:
                break
            pc += 4
    if not seen:
        return len(raw)
    return min(len(raw), ((max(seen) + 4) + 15) & ~15)


def fnv1a64(b: bytes) -> int:
    h = 1469598103934665603
    for x in b:
        h = ((h ^ x) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def debase_includes(path: str) -> None:
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    new = _INC_RE.sub(r'#include "\1"', txt)
    if new != txt:
        open(path, "w", encoding="utf-8", newline="\n").write(new)


def main() -> int:
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(EBOOT, "rb") as f:
        elf_data = f.read()

    registered = []
    skipped = []

    for idx, (name, va, sz) in enumerate(JOBS):
        image_id = 100 + idx
        off = PT2_FOFF + (va - PT2_VADDR)
        raw = elf_data[off : off + sz]
        if len(raw) != sz:
            print(f"[ERROR] {name}: short read ({len(raw)} vs {sz})")
            return 1

        fp = fnv1a64(raw)
        job_dir = os.path.join(OUT_ROOT, name)
        os.makedirs(job_dir, exist_ok=True)

        elf_out = os.path.join(job_dir, f"{name}.elf")
        with open(elf_out, "wb") as f:
            f.write(wrap(raw, base=0, entry=0))

        prefix = f"{name}_"
        code_end = compute_code_end(raw) if name.startswith("sgx_") else len(raw)
        cmd = [
            sys.executable,
            LIFTER,
            elf_out,
            "--auto-functions",
            elf_out,
            "--code-end",
            hex(code_end),
            "--merge-chunks",
            "--no-chunk-poll",
            "--symbol-prefix",
            prefix,
            "-o",
            job_dir,
        ]
        extras = EXTRA_FUNCS.get(name)
        if extras:
            cmd.extend(["--extra-funcs", ",".join(extras)])
        res = subprocess.run(cmd, capture_output=True, text=True)
        srcc = os.path.join(job_dir, "spu_recomp.c")
        srch = os.path.join(job_dir, "spu_recomp.h")

        if res.returncode != 0 or not os.path.exists(srcc) or not os.path.exists(srch):
            print(f"[SKIP] {name}: lifter rc={res.returncode}\n{res.stdout}\n{res.stderr}")
            shutil.rmtree(job_dir, ignore_errors=True)
            skipped.append((name, "lifter failed"))
            continue

        debase_includes(srch)
        debase_includes(srcc)

        h_txt = open(srch, "r", encoding="utf-8", errors="ignore").read()
        c_txt = open(srcc, "r", encoding="utf-8", errors="ignore").read()

        entry_sym = f"{prefix}spu_func_00000000"
        reg_sym = f"{prefix}spu_recomp_register"
        todo_count = c_txt.count("/* TODO spu:")

        if entry_sym not in h_txt or reg_sym not in h_txt:
            print(f"[SKIP] {name}: missing {entry_sym} or {reg_sym}")
            shutil.rmtree(job_dir, ignore_errors=True)
            skipped.append((name, "missing entry/register symbol"))
            continue

        if todo_count > 0:
            print(f"[SKIP] {name}: has {todo_count} unsupported insn(s) -> interpreter fallback")
            shutil.rmtree(job_dir, ignore_errors=True)
            skipped.append((name, f"{todo_count} TODO insns"))
            continue

        print(f"[OK] {name:14s} id={image_id} va=0x{va:08X} size=0x{sz:05X} fp=0x{fp:016X} todos=0")
        registered.append((name, prefix, image_id, va, sz, fp, entry_sym, reg_sym))

    reg_path = os.path.join(OUT_ROOT, "boku3_spu_jobs.c")
    lines = [
        "/* Auto-generated by scripts/lift_boku3_spu_jobs.py -- do not edit by hand. */",
        '#include "spu_workload.h"',
        "",
        "extern void spu_begin_image(int image_id);",
        "",
    ]
    for name, prefix, image_id, va, sz, fp, entry_sym, reg_sym in registered:
        lines.append(f"extern void {entry_sym}(spu_context*);")
        lines.append(f"extern void {reg_sym}(void);")
    lines.append("")
    lines.append("void boku3_spu_register_all(void)")
    lines.append("{")
    for name, prefix, image_id, va, sz, fp, entry_sym, reg_sym in registered:
        lines.append(f"    spu_begin_image({image_id});")
        lines.append(f"    {reg_sym}();")
        lines.append(
            f'    spu_workload_register_img(0x{fp:016X}ULL, {entry_sym}, {image_id}, "{name}");'
        )
        lines.append("    spu_begin_image(0);")
    lines.append("}")
    lines.append("")
    with open(reg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

    print(f"\nSummary: {len(registered)} lifted cleanly, {len(skipped)} fallback-to-interpreter: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
