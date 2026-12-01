import os
import struct
import sys
import zlib
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EBOOT_BIN = os.path.join(PROJ, "work", "EBOOT.BIN")
EBOOT_ELF = os.path.join(PROJ, "work", "EBOOT.ELF")

# Public PS3 appldr keyset for APP key_rev=0x001C
KEYS_APP = {
    0x001C: (
        bytes.fromhex("CFF025375BA0079226BE01F4A31F346D79F62CFB643CA910E16CF60BD9092752"),
        bytes.fromhex("FD40664E2EBBA01BF359B0DCDF543DA4"),
    ),
}

def aes256_cbc_decrypt(key, iv, data):
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    dec = cipher.decryptor()
    return dec.update(data) + dec.finalize()

def aes128_ctr_decrypt(key, iv, data):
    cipher = Cipher(algorithms.AES(key), modes.CTR(iv))
    dec = cipher.decryptor()
    return dec.update(data) + dec.finalize()

def decrypt_self(src_path, dst_path):
    with open(src_path, "rb") as f:
        data = f.read()

    magic, ver, key_rev, hdr_type, meta_off_rel, hdr_len, data_len = struct.unpack(">IIHHIQQ", data[:32])
    assert magic == 0x53434500, f"Bad SCE magic: {magic:#x}"
    assert hdr_type == 1, f"Not SELF: {hdr_type}"

    ext_ver, app_info_off, elf_off, phdr_off, shdr_off, sec_info_off, sce_ver_off, ctrl_info_off, ctrl_info_size = struct.unpack(
        ">QQQQQQQQQ", data[0x20:0x68]
    )
    auth_id, vendor_id, app_type, app_ver = struct.unpack(">QIIQ", data[app_info_off : app_info_off + 24])
    print(f"SELF: key_rev={key_rev:#x}, app_type={app_type}, hdr_len={hdr_len:#x}, meta_off_rel={meta_off_rel:#x}")

    if key_rev not in KEYS_APP:
        raise RuntimeError(f"Unsupported key_rev {key_rev:#x}")
    erk, riv = KEYS_APP[key_rev]

    meta_abs = 0x20 + meta_off_rel
    meta_enc_hdr = aes256_cbc_decrypt(erk, riv, data[meta_abs : meta_abs + 0x40])
    meta_key = meta_enc_hdr[0x00:0x10]
    meta_key_pad = meta_enc_hdr[0x10:0x20]
    meta_iv = meta_enc_hdr[0x20:0x30]
    meta_iv_pad = meta_enc_hdr[0x30:0x40]
    print("meta_key_pad:", meta_key_pad.hex())
    print("meta_iv_pad :", meta_iv_pad.hex())
    if meta_key_pad != b"\x00" * 16 or meta_iv_pad != b"\x00" * 16:
        raise RuntimeError("Metadata key decryption failed (non-zero padding)! Wrong ERK/RIV?")

    meta_body_len = hdr_len - (meta_abs + 0x40)
    meta_body = aes128_ctr_decrypt(meta_key, meta_iv, data[meta_abs + 0x40 : hdr_len])

    sig_input_len, unk1, sec_count, key_count, opt_hdr_size, unk2 = struct.unpack(">QIIIIQ", meta_body[:0x20])
    print(f"Metadata: sec_count={sec_count}, key_count={key_count}, opt_hdr_size={opt_hdr_size}")

    sec_hdrs = []
    pos = 0x20
    for i in range(sec_count):
        s_off, s_sz, s_type, prog_idx, hashed, sha1_idx, enc, key_idx, iv_idx, comp = struct.unpack(
            ">QQIIIIIIII", meta_body[pos : pos + 0x30]
        )
        sec_hdrs.append((s_off, s_sz, s_type, prog_idx, hashed, sha1_idx, enc, key_idx, iv_idx, comp))
        print(f"  MetaSec {i}: off={s_off:#x} sz={s_sz:#x} type={s_type} prog={prog_idx} enc={enc} key={key_idx} iv={iv_idx} comp={comp}")
        pos += 0x30

    keys_table = []
    for i in range(key_count):
        keys_table.append(meta_body[pos : pos + 16])
        pos += 16

    # Parse ELF header + program headers
    ehdr = bytearray(data[elf_off : elf_off + 64])
    assert ehdr[:4] == b"\x7fELF", "Invalid inner ELF magic"
    e_phoff = struct.unpack(">Q", ehdr[32:40])[0]
    e_shoff = struct.unpack(">Q", ehdr[40:48])[0]
    e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack(">HHHHH", ehdr[54:64])
    print(f"Inner ELF: e_phoff={e_phoff:#x}, e_phnum={e_phnum}, e_shoff={e_shoff:#x}, e_shnum={e_shnum}")

    phdrs_bytes = data[phdr_off : phdr_off + e_phnum * e_phentsize]
    phdrs = []
    max_end = max(64, e_phoff + e_phnum * e_phentsize)
    for i in range(e_phnum):
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack(
            ">IIQQQQQQ", phdrs_bytes[i * 56 : (i + 1) * 56]
        )
        phdrs.append((p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align))
        if p_filesz > 0:
            max_end = max(max_end, p_offset + p_filesz)

    has_shdrs = (e_shnum > 0 and shdr_off > 0 and shdr_off + e_shnum * e_shentsize <= len(data))
    if has_shdrs:
        shdrs_bytes = data[shdr_off : shdr_off + e_shnum * e_shentsize]
        max_end = max(max_end, e_shoff + e_shnum * e_shentsize)
        # Also make sure section file ranges fit if any
        for i in range(e_shnum):
            sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack(">IQ Q Q Q".replace(" ", ""), shdrs_bytes[i * 64 + 4 : i * 64 + 40])
            if sh_type != 8 and sh_size > 0:
                max_end = max(max_end, sh_offset + sh_size)
    else:
        shdrs_bytes = b""

    out = bytearray(max_end)
    out[:64] = ehdr
    out[e_phoff : e_phoff + len(phdrs_bytes)] = phdrs_bytes
    if has_shdrs:
        out[e_shoff : e_shoff + len(shdrs_bytes)] = shdrs_bytes

    for s_off, s_sz, s_type, prog_idx, hashed, sha1_idx, enc, key_idx, iv_idx, comp in sec_hdrs:
        if s_type != 2 or prog_idx >= e_phnum:
            continue
        blob = data[s_off : s_off + s_sz]
        if enc == 3:
            blob = aes128_ctr_decrypt(keys_table[key_idx], keys_table[iv_idx], blob)
        if comp == 2:
            blob = zlib.decompress(blob)
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = phdrs[prog_idx]
        print(f"  Restoring prog[{prog_idx}] -> file offset {p_offset:#x}, len={len(blob):#x} (p_filesz={p_filesz:#x})")
        out[p_offset : p_offset + len(blob)] = blob

    with open(dst_path, "wb") as f:
        f.write(out)
    print(f"Wrote {dst_path} ({len(out)} bytes)")

if __name__ == "__main__":
    decrypt_self(EBOOT_BIN, EBOOT_ELF)
