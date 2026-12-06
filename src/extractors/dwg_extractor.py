from __future__ import annotations

import io
import re
import shutil
import struct
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from ..config import hidden_subprocess_kwargs
from ..models.evidencia import EvidenciaResult, Punto3D, ResumenCuantitativo, TextoEvidencia
from .dxf_extractor import DXFExtractor


class _BitReader:
    def __init__(self, buf: bytes):
        self.buf = buf
        self.bit_pos = 0
        self.max_bits = len(buf) * 8

    def read_bit(self) -> int:
        if self.bit_pos >= self.max_bits:
            return 0
        b = self.buf[self.bit_pos >> 3]
        v = (b >> (7 - (self.bit_pos & 7))) & 1
        self.bit_pos += 1
        return v

    def read_bits(self, n: int) -> int:
        v = 0
        for _ in range(n):
            v = (v << 1) | self.read_bit()
        return v

    def read_bb(self) -> int:
        return self.read_bits(2)

    def read_rc(self) -> int:
        return self.read_bits(8)

    def read_rs(self) -> int:
        b1 = self.read_rc()
        b2 = self.read_rc()
        return b1 | (b2 << 8)

    def read_ot_r2010(self) -> int:
        bb = self.read_bb()
        if bb == 0:
            return self.read_rc()
        elif bb == 1:
            return 0x1F0 + self.read_rc()
        return self.read_rs()


_OBJ_NAMES: Dict[int, str] = {
    1: "TEXT",
    2: "ATTRIB",
    3: "ATTDEF",
    4: "BLOCK",
    7: "INSERT",
    17: "ARC",
    18: "CIRCLE",
    19: "LINE",
    20: "DIM_ORDINATE",
    21: "DIM_LINEAR",
    22: "DIM_ALIGNED",
    23: "DIM_ANG3PT",
    24: "DIM_ANG2LN",
    25: "DIM_RADIUS",
    26: "DIM_DIAMETER",
    27: "POINT",
    31: "SOLID",
    44: "MTEXT",
    45: "LEADER",
    49: "BLOCK_HEADER",
    51: "LAYER",
    77: "LWPOLYLINE",
    78: "HATCH",
}


class DWGExtractor:
    """
    Extractor nativo general para archivos binarios AutoCAD DWG (AC1018 / AC1024 / AC1027 / AC1032).
    1) Si existe conversor externo (dwg2dxf), convierte a DXF y delega en DXFExtractor.
    2) Si no, desencripta la cabecera DWG, descomprime todas las secciones LZ77 (AcDb:Handles y AcDb:AcDbObjects),
       recorre la tabla de objetos por handle en orden de creación, clasifica cada entidad (LINE, ARC, CIRCLE,
       LWPOLYLINE, TEXT, MTEXT, DIM_LINEAR, LAYER, BLOCK_HEADER) y extrae sus textos y cotas preservando la
       localidad por handle para permitir la descomposición automática de planos multi-pieza.
    """

    def __init__(self, file_path: Path, job_id: str = "job"):
        self.file_path = Path(file_path)
        self.job_id = job_id

    @staticmethod
    def _decompress_r2004(src: bytes, max_out: int) -> bytes:
        out = bytearray()
        pos = 0
        n = len(src)

        def read_literal_len(opc: int) -> int:
            nonlocal pos
            l = opc & 0x0F
            if l == 0:
                l = 0x0F
                while pos < n and src[pos] == 0:
                    l += 0xFF
                    pos += 1
                if pos < n:
                    l += src[pos]
                    pos += 1
            return l + 3

        def read_compressed_bytes(comp_bytes: int, comp_offset: int) -> None:
            for _ in range(comp_bytes):
                if len(out) - comp_offset >= 0 and comp_offset > 0:
                    out.append(out[len(out) - comp_offset])
                else:
                    out.append(0)

        def read_two_byte_offset() -> Tuple[int, int]:
            nonlocal pos
            if pos + 1 >= n:
                pos = n
                return 0, 0
            b1 = src[pos]
            b2 = src[pos + 1]
            pos += 2
            offset = (b1 >> 2) | (b2 << 6)
            lit = b1 & 0x03
            return offset, lit

        if pos >= n:
            return bytes(out)

        opcode1 = src[pos]
        pos += 1
        if (opcode1 & 0xF0) == 0:
            lit_len = read_literal_len(opcode1)
            out.extend(src[pos : pos + lit_len])
            pos += lit_len

        while pos < n and len(out) < max_out:
            opcode1 = src[pos]
            pos += 1
            if opcode1 == 0x11:
                break
            if 0x10 <= opcode1 < 0x20:
                if opcode1 == 0x10:
                    cb = 0x0F
                    while pos < n and src[pos] == 0:
                        cb += 0xFF
                        pos += 1
                    if pos < n:
                        cb += src[pos]
                        pos += 1
                    comp_bytes = cb + 9
                else:
                    comp_bytes = (opcode1 & 0x0F) + 2
                comp_offset = (opcode1 & 0x08) << 11
                off, lit_len = read_two_byte_offset()
                comp_offset += off + 0x3FFF + 1
                read_compressed_bytes(comp_bytes, comp_offset)
            elif 0x20 <= opcode1 < 0x40:
                comp_bytes = opcode1 - 0x1E
                if comp_bytes == 2:
                    cb = 0x1F
                    while pos < n and src[pos] == 0:
                        cb += 0xFF
                        pos += 1
                    if pos < n:
                        cb += src[pos]
                        pos += 1
                    comp_bytes = cb + 2
                off, lit_len = read_two_byte_offset()
                comp_offset = off + 1
                read_compressed_bytes(comp_bytes, comp_offset)
            elif opcode1 >= 0x40:
                if pos >= n:
                    break
                comp_bytes = ((opcode1 & 0xF0) >> 4) - 1
                opcode2 = src[pos]
                pos += 1
                comp_offset = (opcode2 << 2) | ((opcode1 & 0x0C) >> 2)
                comp_offset += 1
                lit_len = opcode1 & 0x03
                read_compressed_bytes(comp_bytes, comp_offset)
            else:
                lit_len = 0

            if lit_len == 0 and pos < n and (src[pos] & 0xF0) == 0:
                opcode1 = src[pos]
                pos += 1
                lit_len = read_literal_len(opcode1)
            if lit_len > 0:
                out.extend(src[pos : pos + lit_len])
                pos += lit_len

        return bytes(out)

    def _extract_preview_png(self, data: bytes, output_dir: Optional[Path]) -> Optional[Path]:
        if not output_dir:
            return None
        output_dir.mkdir(parents=True, exist_ok=True)
        sentinel = bytes.fromhex("1F256D07D43628289D57CA3F9D44102B")
        idx = data.find(sentinel)
        if idx == -1 or idx + 21 >= len(data):
            return None
        try:
            pos = idx + 16
            count = data[pos + 4]
            cur = pos + 5
            for _ in range(count):
                if cur + 9 > len(data):
                    break
                code = data[cur]
                start = struct.unpack_from("<I", data, cur + 1)[0]
                length = struct.unpack_from("<I", data, cur + 5)[0]
                cur += 9
                if code == 2 and length > 40 and start + length <= len(data):
                    dib = data[start : start + length]
                    bi_size, bi_w, bi_h, _, bi_bpp = struct.unpack_from("<IIIHH", dib, 0)
                    palette_bytes = (1 << bi_bpp) * 4 if bi_bpp <= 8 else 0
                    bmp_bytes = b"BM" + struct.pack("<IHHI", 14 + len(dib), 0, 0, 14 + bi_size + palette_bytes) + dib
                    im = Image.open(io.BytesIO(bmp_bytes))
                    scale = max(1, min(6, 900 // max(1, bi_w)))
                    out_png = output_dir / "dwg_preview.png"
                    im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(out_png)
                    return out_png
                elif code == 6 and length > 8 and start + length <= len(data):
                    out_png = output_dir / "dwg_preview.png"
                    out_png.write_bytes(data[start : start + length])
                    return out_png
        except Exception:
            return None
        return None

    @staticmethod
    def _extract_object_strings(body: bytes) -> List[str]:
        n = len(body)
        found: List[Tuple[int, str]] = []
        for shift in range(8):
            if shift == 0:
                shifted = body
            else:
                b_arr = bytearray(max(0, n - 1))
                for i in range(n - 1):
                    b_arr[i] = ((body[i] << shift) | (body[i + 1] >> (8 - shift))) & 0xFF
                shifted = bytes(b_arr)
            for pos in range(len(shifted) - 4):
                L = shifted[pos]
                if 1 <= L <= 120 and pos + 1 + L * 2 <= len(shifted):
                    raw_u16 = shifted[pos + 1 : pos + 1 + L * 2]
                    if all(
                        raw_u16[2 * k + 1] == 0 and (32 <= raw_u16[2 * k] <= 126 or 160 <= raw_u16[2 * k] <= 255)
                        for k in range(L)
                    ):
                        s = raw_u16.decode("utf-16le", errors="ignore").strip()
                        if len(s) == L and any(c.isalnum() for c in s):
                            found.append((L, s))
        if not found:
            return []
        found.sort(key=lambda x: x[0], reverse=True)
        res: List[str] = []
        for _, s in found:
            if not any(s in existing for existing in res):
                res.append(s)
        return res

    def _parse_sections_and_objects(
        self, data: bytes
    ) -> Tuple[List[str], List[str], List[TextoEvidencia], Counter]:
        capas: List[str] = ["0"]
        bloques: List[str] = []
        textos: List[TextoEvidencia] = []
        type_counts: Counter = Counter()

        if len(data) < 0x100:
            return capas, bloques, textos, type_counts

        hdr = bytearray(0x6C)
        seed = 1
        for i in range(0x6C):
            seed = (seed * 0x343FD + 0x269EC3) & 0xFFFFFFFF
            hdr[i] = data[0x80 + i] ^ ((seed >> 16) & 0xFF)

        if hdr[:11] != b"AcFssFcAJMB":
            return capas, bloques, textos, type_counts

        sec_page_map_addr = struct.unpack_from("<I", hdr, 0x54)[0] + 0x100
        if sec_page_map_addr + 20 > len(data):
            return capas, bloques, textos, type_counts

        _, decomp_size, comp_size, _, _ = struct.unpack_from("<5I", data, sec_page_map_addr)
        raw_map = self._decompress_r2004(data[sec_page_map_addr + 20 : sec_page_map_addr + 20 + comp_size], decomp_size)
        page_map: Dict[int, Tuple[int, int]] = {}
        cur = 0
        addr = 0x100
        while cur + 8 <= len(raw_map):
            pnum, psize = struct.unpack_from("<iI", raw_map, cur)
            cur += 8
            if pnum > 0:
                page_map[pnum] = (addr, psize)
            addr += psize

        smap_addr = None
        for _, (cand_addr, _) in page_map.items():
            if cand_addr + 20 <= len(data) and struct.unpack_from("<I", data, cand_addr)[0] == 0x4163003B:
                smap_addr = cand_addr
                break
        if smap_addr is None:
            return capas, bloques, textos, type_counts
        _, dsize_sm, csize_sm, _, _ = struct.unpack_from("<5I", data, smap_addr)
        sec_map_raw = self._decompress_r2004(data[smap_addr + 20 : smap_addr + 20 + csize_sm], dsize_sm)
        num_descs = struct.unpack_from("<I", sec_map_raw, 0)[0]

        sections: Dict[str, bytes] = {}
        pos = 20
        for _ in range(num_descs):
            if pos + 96 > len(sec_map_raw):
                break
            size_sec, num_pages, max_decomp, _, compressed, _, _ = struct.unpack_from("<QIIIIII", sec_map_raw, pos)
            name = sec_map_raw[pos + 32 : pos + 96].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
            pos += 96
            if name in ("AcDb:AcDbObjects", "AcDb:Handles"):
                buf = bytearray(size_sec)
                for _p in range(num_pages):
                    pnum, csize_p, start_off = struct.unpack_from("<IIQ", sec_map_raw, pos)
                    pos += 16
                    if pnum in page_map:
                        p_addr, _ = page_map[pnum]
                        rem = min(max_decomp, size_sec - start_off)
                        if compressed == 2:
                            dec = self._decompress_r2004(data[p_addr + 32 : p_addr + 32 + csize_p], max_decomp)
                        else:
                            dec = data[p_addr + 32 : p_addr + 32 + csize_p]
                        buf[start_off : start_off + rem] = dec[:rem]
                sections[name] = bytes(buf)
            else:
                pos += num_pages * 16

        if "AcDb:Handles" not in sections or "AcDb:AcDbObjects" not in sections:
            return capas, bloques, textos, type_counts

        handles_raw = sections["AcDb:Handles"]
        obj_raw = sections["AcDb:AcDbObjects"]

        h_pos = 0
        obj_offsets: List[Tuple[int, int]] = []
        while h_pos + 2 < len(handles_raw):
            sec_size = struct.unpack_from(">H", handles_raw, h_pos)[0]
            if sec_size <= 2:
                break
            chunk = handles_raw[h_pos + 2 : h_pos + sec_size]
            h_pos += sec_size + 2
            c_pos = 0
            last_h = 0
            last_off = 0
            while c_pos < len(chunk):
                hd = 0
                shift = 0
                while c_pos < len(chunk):
                    b = chunk[c_pos]
                    c_pos += 1
                    hd |= (b & 0x7F) << shift
                    if not (b & 0x80):
                        break
                    shift += 7
                od = 0
                shift = 0
                neg = False
                while c_pos < len(chunk):
                    b = chunk[c_pos]
                    c_pos += 1
                    if not (b & 0x80):
                        neg = bool(b & 0x40)
                        od |= (b & 0x3F) << shift
                        break
                    od |= (b & 0x7F) << shift
                    shift += 7
                if neg:
                    od = -od
                last_h += hd
                last_off += od
                obj_offsets.append((last_h, last_off))

        for h, off in sorted(obj_offsets, key=lambda x: x[0]):
            if off < 0 or off + 4 >= len(obj_raw):
                continue
            p = off
            w1 = struct.unpack_from("<H", obj_raw, p)[0]
            p += 2
            size = w1 & 0x7FFF
            if w1 & 0x8000:
                w2 = struct.unpack_from("<H", obj_raw, p)[0]
                p += 2
                size |= (w2 & 0x7FFF) << 15
            if size <= 0 or p + size > len(obj_raw):
                continue
            rec = obj_raw[p : p + size]
            c_pos = 0
            while c_pos < len(rec):
                b = rec[c_pos]
                c_pos += 1
                if not (b & 0x80):
                    break
            body = rec[c_pos:]
            if not body:
                continue
            br = _BitReader(body)
            ot = br.read_ot_r2010()
            type_counts[ot] += 1

            if ot == 51:  # LAYER
                strs = self._extract_object_strings(body)
                if strs:
                    lname = strs[0].strip()
                    if len(lname) >= 1 and lname not in capas and sum(ord(c) > 127 for c in lname) <= 1:
                        capas.append(lname)
            elif ot == 49:  # BLOCK_HEADER
                strs = self._extract_object_strings(body)
                if strs:
                    bname = strs[0].strip()
                    if not bname.startswith("*") and not bname.startswith("_") and len(bname) >= 2:
                        if bname not in bloques:
                            bloques.append(bname)
            elif ot in (1, 44, 21, 22):  # TEXT, MTEXT, DIM_LINEAR, DIM_ALIGNED
                strs = self._extract_object_strings(body)
                if not strs:
                    continue
                s0 = (
                    strs[0]
                    .replace("\\A1;", "")
                    .replace("%%c", "Ø")
                    .replace("%%C", "Ø")
                    .replace("%%d", "°")
                    .replace("%%U", "")
                    .strip()
                )
                if not s0 or s0 in ("T", "D", "H", "i", "À", "*Model_Space", "*Paper_Space"):
                    continue
                if sum(ord(c) > 127 and c not in "Øø°ÑñÁÉÍÓÚáéíóú" for c in s0) > 0:
                    continue
                t_label = _OBJ_NAMES.get(ot, "TEXT")
                textos.append(
                    TextoEvidencia(
                        texto=s0,
                        posicion=Punto3D(x=float(h), y=0.0, z=0.0),
                        capa=f"DWG_{t_label}",
                        origen_extraccion="dwg_entidad",
                    )
                )

        return capas, bloques, textos, type_counts

    @staticmethod
    def find_cadcraft_cli() -> Optional[Path]:
        """Localiza cadcraft-cli.exe (suite ArtCraft / CADCraft) para conversión DWG→DXF/PNG sin pérdida."""
        found = shutil.which("cadcraft-cli")
        if found:
            return Path(found)
        candidates = [
            Path(r"C:\Program Files\ArtCraft\CADCraft\cadcraft-cli.exe"),
            Path(r"C:\Program Files (x86)\ArtCraft\CADCraft\cadcraft-cli.exe"),
            Path.home() / "AppData" / "Local" / "ArtCraft" / "CADCraft" / "cadcraft-cli.exe",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    @staticmethod
    def find_oda_converter() -> Optional[Path]:
        """Localiza ODAFileConverter si está instalado en el equipo."""
        found = shutil.which("ODAFileConverter")
        if found:
            return Path(found)
        for base in (Path(r"C:\Program Files\ODA"), Path(r"C:\Program Files (x86)\ODA")):
            if base.exists():
                for exe in base.rglob("ODAFileConverter.exe"):
                    return exe
        return None

    def extract(self, output_dir: Optional[Path] = None) -> Tuple[EvidenciaResult, Optional[Path]]:
        # 1) Prioridad 1: CADCraft CLI (conversión sin pérdida DWG→DXF + render PNG de alta resolución)
        cadcraft_cli = self.find_cadcraft_cli()
        if cadcraft_cli and output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            conv_dxf = output_dir / f"{self.file_path.stem}_cadcraft.dxf"
            conv_png = output_dir / f"{self.file_path.stem}_cadcraft_render.png"
            try:
                subprocess.run(
                    [str(cadcraft_cli), "convert", str(self.file_path), str(conv_dxf)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                    **hidden_subprocess_kwargs(),
                )
                if conv_dxf.exists() and conv_dxf.stat().st_size > 0:
                    try:
                        subprocess.run(
                            [str(cadcraft_cli), "convert", str(self.file_path), str(conv_png)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                            **hidden_subprocess_kwargs(),
                        )
                    except Exception:
                        pass
                    dxf_ext = DXFExtractor(conv_dxf, job_id=self.job_id)
                    ev = dxf_ext.extract()
                    ev.archivo_origen = self.file_path.name
                    ev.ruta_dxf_convertido = str(conv_dxf.resolve())
                    ev.advertencias_extraccion.append(
                        f"DWG convertido sin pérdida mediante CADCraft CLI ({cadcraft_cli.name}) a DXF completo "
                        f"({ev.resumen.total_lineas} líneas, {ev.resumen.total_polilineas} polilíneas, "
                        f"{ev.resumen.total_textos} textos, {len(ev.bloques_insertados)} bloques)."
                    )
                    png_out = conv_png if (conv_png.exists() and conv_png.stat().st_size > 0) else dxf_ext.render_to_png(output_dir, evidencia=ev)
                    return ev, png_out
            except Exception:
                pass

        # 2) Prioridad 2: ODA File Converter (gratuito)
        oda_bin = self.find_oda_converter()
        if oda_bin and output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            tmp_in = output_dir / "_oda_in"
            tmp_out = output_dir / "_oda_out"
            tmp_in.mkdir(parents=True, exist_ok=True)
            tmp_out.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(self.file_path, tmp_in / self.file_path.name)
                subprocess.run(
                    [str(oda_bin), str(tmp_in), str(tmp_out), "ACAD2018", "DXF", "0", "1", self.file_path.name],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                    **hidden_subprocess_kwargs(),
                )
                conv_dxf = tmp_out / f"{self.file_path.stem}.dxf"
                if conv_dxf.exists() and conv_dxf.stat().st_size > 0:
                    dest_dxf = output_dir / f"{self.file_path.stem}_oda.dxf"
                    shutil.copy2(conv_dxf, dest_dxf)
                    dxf_ext = DXFExtractor(dest_dxf, job_id=self.job_id)
                    ev = dxf_ext.extract()
                    ev.archivo_origen = self.file_path.name
                    ev.ruta_dxf_convertido = str(dest_dxf.resolve())
                    ev.advertencias_extraccion.append("DWG convertido mediante ODAFileConverter a DXF completo.")
                    png = dxf_ext.render_to_png(output_dir, evidencia=ev)
                    return ev, png
            except Exception:
                pass

        # 3) Prioridad 3: dwg2dxf (LibreDWG)
        dwg2dxf_bin = shutil.which("dwg2dxf")
        if dwg2dxf_bin and output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            conv_dxf = output_dir / f"{self.file_path.stem}.dxf"
            try:
                subprocess.run(
                    [dwg2dxf_bin, "-o", str(conv_dxf), str(self.file_path)],
                    timeout=30,
                    check=True,
                    **hidden_subprocess_kwargs(),
                )
                if conv_dxf.exists() and conv_dxf.stat().st_size > 0:
                    dxf_ext = DXFExtractor(conv_dxf, job_id=self.job_id)
                    ev = dxf_ext.extract()
                    ev.archivo_origen = self.file_path.name
                    ev.ruta_dxf_convertido = str(conv_dxf.resolve())
                    png = dxf_ext.render_to_png(output_dir, evidencia=ev)
                    return ev, png
            except Exception:
                pass

        # 4) Fallback nativo Python: Decodificación directa por tabla de handles AcDb:Handles y AcDb:AcDbObjects
        data = self.file_path.read_bytes()
        version_tag = data[:6].decode("ascii", errors="ignore")
        preview_png = self._extract_preview_png(data, output_dir)
        capas, bloques, textos, type_counts = self._parse_sections_and_objects(data)

        resumen = ResumenCuantitativo(
            total_lineas=int(type_counts.get(19, 0)),
            total_arcos=int(type_counts.get(17, 0)),
            total_circulos=int(type_counts.get(18, 0)),
            total_polilineas=int(type_counts.get(77, 0)),
            total_textos=len(textos),
        )
        evidencia = EvidenciaResult(
            job_id=self.job_id,
            archivo_origen=self.file_path.name,
            tipo_archivo="dxf",
            unidades="mm",
            capas_encontradas=capas,
            textos=textos,
            resumen=resumen,
            advertencias_extraccion=[
                f"Archivo binario DWG ({version_tag}) decodificado por tabla de objetos ({sum(type_counts.values())} entidades, bloques={bloques})."
            ],
        )
        return evidencia, preview_png
