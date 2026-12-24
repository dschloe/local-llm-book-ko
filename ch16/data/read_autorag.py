"""AutoRAGRetrieval parquet를 pyarrow 없이 읽음. 이 장 파일 형식만 다룸."""

from __future__ import annotations

import struct
from pathlib import Path


def snappy_decompress(data: bytes) -> bytes:
    # 리터럴과 복사만 풂
    pos = 0
    length = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        length |= (b & 0x7F) << shift
        if b < 0x80:
            break
        shift += 7
    out = bytearray()
    while pos < len(data):
        tag = data[pos]
        pos += 1
        kind = tag & 0x03
        if kind == 0:
            lit_len = tag >> 2
            if lit_len >= 60:
                n = lit_len - 59
                lit_len = int.from_bytes(data[pos : pos + n], "little")
                pos += n
            lit_len += 1
            out.extend(data[pos : pos + lit_len])
            pos += lit_len
            continue
        if kind == 1:
            copy_len = ((tag >> 2) & 0x07) + 4
            offset = ((tag >> 5) << 8) | data[pos]
            pos += 1
        elif kind == 2:
            copy_len = (tag >> 2) + 1
            offset = int.from_bytes(data[pos : pos + 2], "little")
            pos += 2
        else:
            copy_len = (tag >> 2) + 1
            offset = int.from_bytes(data[pos : pos + 4], "little")
            pos += 4
        start = len(out) - offset
        for i in range(copy_len):
            out.append(out[start + i])
    if len(out) != length:
        raise ValueError("snappy 길이가 다름")
    return bytes(out)


class CompactReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.last_fid = 0

    def read_byte(self):
        b = self.data[self.pos]
        self.pos += 1
        return b

    def read_varint(self):
        shift = 0
        n = 0
        while True:
            b = self.read_byte()
            n |= (b & 0x7F) << shift
            if b < 0x80:
                return n
            shift += 7

    def read_zigzag(self):
        n = self.read_varint()
        return (n >> 1) ^ -(n & 1)

    def read_binary(self):
        n = self.read_varint()
        raw = self.data[self.pos : self.pos + n]
        self.pos += n
        return raw


STOP, BOOL_TRUE, BOOL_FALSE, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = range(13)


def read_field_header(reader: CompactReader):
    b = reader.read_byte()
    t = b & 0x0F
    if t == STOP:
        return None, None
    delta = b >> 4
    fid = reader.read_zigzag() if delta == 0 else reader.last_fid + delta
    reader.last_fid = fid
    return fid, t


def skip_value(reader: CompactReader, t: int):
    if t in (BOOL_TRUE, BOOL_FALSE):
        return
    if t == BYTE:
        reader.read_byte()
        return
    if t in (I16, I32, I64):
        reader.read_zigzag()
        return
    if t == DOUBLE:
        reader.pos += 8
        return
    if t == BINARY:
        reader.read_binary()
        return
    if t in (LIST, SET):
        header = reader.read_byte()
        size = header >> 4
        et = header & 0x0F
        if size == 15:
            size = reader.read_varint()
        for _ in range(size):
            skip_value(reader, et)
        return
    if t == MAP:
        size = reader.read_varint()
        if size == 0:
            return
        kv = reader.read_byte()
        kt, vt = kv >> 4, kv & 0x0F
        for _ in range(size):
            skip_value(reader, kt)
            skip_value(reader, vt)
        return
    if t == STRUCT:
        read_struct_raw(reader)
        return
    raise ValueError("parquet 형식을 읽지 못함")


def read_struct_raw(reader: CompactReader):
    saved = reader.last_fid
    reader.last_fid = 0
    while True:
        fid, t = read_field_header(reader)
        if fid is None:
            break
        skip_value(reader, t)
    reader.last_fid = saved


def parse_file_metadata(path: Path):
    data = path.read_bytes()
    if data[:4] != b"PAR1" or data[-4:] != b"PAR1":
        raise ValueError("parquet 파일이 아님")
    flen = struct.unpack("<I", data[-8:-4])[0]
    footer = data[-8 - flen : -8]
    reader = CompactReader(footer)
    meta = {"row_groups": []}
    reader.last_fid = 0
    while True:
        fid, t = read_field_header(reader)
        if fid is None:
            break
        if fid == 4 and t == LIST:
            header = reader.read_byte()
            size = header >> 4
            et = header & 0x0F
            if size == 15:
                size = reader.read_varint()
            for _ in range(size):
                meta["row_groups"].append(parse_row_group(reader))
        else:
            skip_value(reader, t)
    return data, meta


def parse_row_group(reader: CompactReader):
    rg = {"columns": []}
    saved = reader.last_fid
    reader.last_fid = 0
    while True:
        fid, t = read_field_header(reader)
        if fid is None:
            break
        if fid == 1 and t == LIST:
            header = reader.read_byte()
            size = header >> 4
            et = header & 0x0F
            if size == 15:
                size = reader.read_varint()
            for _ in range(size):
                rg["columns"].append(parse_column_chunk(reader))
        else:
            skip_value(reader, t)
    reader.last_fid = saved
    return rg


def parse_column_chunk(reader: CompactReader):
    col = {}
    saved = reader.last_fid
    reader.last_fid = 0
    while True:
        fid, t = read_field_header(reader)
        if fid is None:
            break
        if fid == 3 and t == STRUCT:
            col["meta"] = parse_column_meta(reader)
        else:
            skip_value(reader, t)
    reader.last_fid = saved
    return col


def parse_column_meta(reader: CompactReader):
    meta = {}
    saved = reader.last_fid
    reader.last_fid = 0
    while True:
        fid, t = read_field_header(reader)
        if fid is None:
            break
        if fid == 1:
            meta["type"] = reader.read_zigzag()
        elif fid == 3 and t == LIST:
            header = reader.read_byte()
            size = header >> 4
            et = header & 0x0F
            if size == 15:
                size = reader.read_varint()
            path = []
            for _ in range(size):
                path.append(reader.read_binary().decode("utf-8"))
            meta["path"] = path
        elif fid == 4:
            meta["codec"] = reader.read_zigzag()
        elif fid == 5:
            meta["num_values"] = reader.read_zigzag()
        elif fid == 9:
            meta["data_page_offset"] = reader.read_zigzag()
        elif fid == 11:
            meta["dictionary_page_offset"] = reader.read_zigzag()
        else:
            skip_value(reader, t)
    reader.last_fid = saved
    return meta


def parse_page_header(reader: CompactReader):
    header = {}
    reader.last_fid = 0
    while True:
        fid, t = read_field_header(reader)
        if fid is None:
            break
        if fid == 1:
            header["type"] = reader.read_zigzag()
        elif fid == 2:
            header["uncompressed"] = reader.read_zigzag()
        elif fid == 3:
            header["compressed"] = reader.read_zigzag()
        elif fid == 5 and t == STRUCT:
            header["data"] = parse_data_page_header(reader)
        elif fid == 7 and t == STRUCT:
            header["dict"] = parse_dict_page_header(reader)
        else:
            skip_value(reader, t)
    return header, reader.pos


def parse_data_page_header(reader: CompactReader):
    h = {}
    saved = reader.last_fid
    reader.last_fid = 0
    while True:
        fid, t = read_field_header(reader)
        if fid is None:
            break
        if fid == 1:
            h["num_values"] = reader.read_zigzag()
        elif fid == 2:
            h["encoding"] = reader.read_zigzag()
        else:
            skip_value(reader, t)
    reader.last_fid = saved
    return h


def parse_dict_page_header(reader: CompactReader):
    h = {}
    saved = reader.last_fid
    reader.last_fid = 0
    while True:
        fid, t = read_field_header(reader)
        if fid is None:
            break
        if fid == 1:
            h["num_values"] = reader.read_zigzag()
        elif fid == 2:
            h["encoding"] = reader.read_zigzag()
        else:
            skip_value(reader, t)
    reader.last_fid = saved
    return h


def read_uvarint(buf, pos):
    shift = 0
    n = 0
    while True:
        b = buf[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        if b < 0x80:
            return n, pos
        shift += 7


def decode_rle_bitpacked(buf, bit_width, count):
    values = []
    pos = 0
    if bit_width == 0:
        return [0] * count
    byte_width = (bit_width + 7) // 8
    while len(values) < count and pos < len(buf):
        header, pos = read_uvarint(buf, pos)
        if header & 1:
            groups = header >> 1
            n = groups * 8
            nbytes = groups * bit_width
            block = buf[pos : pos + nbytes]
            pos += nbytes
            bitpos = 0
            for _ in range(n):
                v = 0
                for b in range(bit_width):
                    byte_i = bitpos // 8
                    bit_i = bitpos % 8
                    if byte_i < len(block) and (block[byte_i] >> bit_i) & 1:
                        v |= 1 << b
                    bitpos += 1
                values.append(v)
        else:
            run = header >> 1
            raw = buf[pos : pos + byte_width]
            pos += byte_width
            v = int.from_bytes(raw, "little")
            values.extend([v] * run)
    return values[:count]


def decode_plain_byte_array(buf, n):
    pos = 0
    out = []
    for _ in range(n):
        ln = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        out.append(buf[pos : pos + ln])
        pos += ln
    return out


def decode_plain_int64(buf, n):
    return [struct.unpack_from("<q", buf, i * 8)[0] for i in range(n)]


def read_column(data, meta):
    dict_off = meta.get("dictionary_page_offset")
    data_off = meta["data_page_offset"]
    pos = dict_off if dict_off is not None else data_off
    dictionary = None
    values = []
    remaining = meta["num_values"]
    while remaining > 0 or dictionary is None:
        reader = CompactReader(data[pos:])
        header, hlen = parse_page_header(reader)
        payload = data[pos + hlen : pos + hlen + header["compressed"]]
        raw = snappy_decompress(payload) if meta.get("codec") == 1 else payload
        ptype = header["type"]
        if ptype == 2:
            n = header["dict"]["num_values"]
            if meta["type"] == 6:
                dictionary = decode_plain_byte_array(raw, n)
            elif meta["type"] == 2:
                dictionary = decode_plain_int64(raw, n)
            else:
                raise ValueError("지원하지 않는 열 형식임")
        elif ptype == 0:
            n = header["data"]["num_values"]
            enc = header["data"]["encoding"]
            def_len = struct.unpack_from("<I", raw, 0)[0]
            def_vals = decode_rle_bitpacked(raw[4 : 4 + def_len], 1, n)
            body = raw[4 + def_len :]
            if enc == 8:
                bit_width = body[0]
                idx = decode_rle_bitpacked(body[1:], bit_width, sum(def_vals))
                it = iter(idx)
                for d in def_vals:
                    values.append(dictionary[next(it)] if d else None)
            elif enc == 0:
                if meta["type"] == 6:
                    plain = decode_plain_byte_array(body, sum(def_vals))
                else:
                    plain = decode_plain_int64(body, sum(def_vals))
                it = iter(plain)
                for d in def_vals:
                    values.append(next(it) if d else None)
            else:
                raise ValueError("지원하지 않는 인코딩임")
            remaining -= n
        else:
            raise ValueError("지원하지 않는 페이지임")
        pos += hlen + header["compressed"]
        if dictionary is not None and remaining <= 0:
            break
    return values


def read_parquet_columns(path: Path) -> dict[str, list]:
    data, meta = parse_file_metadata(path)
    cols = {}
    for col in meta["row_groups"][0]["columns"]:
        m = col["meta"]
        name = m["path"][0]
        vals = read_column(data, m)
        if m["type"] == 6:
            cols[name] = [None if v is None else v.decode("utf-8") for v in vals]
        else:
            cols[name] = vals
    return cols


def _find_parquet(root: Path, folder: str) -> Path:
    direct = root / folder / "test-00000-of-00001.parquet"
    if direct.is_file():
        return direct
    nested = root / "mteb__AutoRAGRetrieval" / folder / "test-00000-of-00001.parquet"
    if nested.is_file():
        return nested
    raise FileNotFoundError("AutoRAGRetrieval parquet가 없음")


def load_autorag(root: str | Path):
    # 질문, 문서, 정답 연결을 읽음. 원문은 호출한 쪽에서만 씀
    root = Path(root)
    queries = read_parquet_columns(_find_parquet(root, "queries"))
    corpus = read_parquet_columns(_find_parquet(root, "corpus"))
    qrels = read_parquet_columns(_find_parquet(root, "qrels"))
    return queries, corpus, qrels
