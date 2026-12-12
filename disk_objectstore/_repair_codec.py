"""Low-level codecs used by :mod:`disk_objectstore.repair`.

This module is self-contained (standard library only) and provides:

* :func:`deflate_block_starts` - locate the restart points of a raw DEFLATE
  stream (the body of a zlib stream, without the 2-byte header and the 4-byte
  Adler-32 trailer).  A restart point is ``(bit_offset, out_offset)``: the
  absolute bit position of a DEFLATE block header inside the body, and the
  number of decompressed bytes preceding it.
* :func:`shift_bits` - drop the first bits of a byte string so that a block
  header ends up at bit zero.
* :func:`inflate_span` / :func:`inflate_prefix` - inflate from an arbitrary
  bit position with a preset window (``inflatePrefix``), either over an exact
  byte range or incrementally.
* :func:`segment_digest` - digest used to recognise an intact stored segment.
* GF(2^8) arithmetic and a systematic ``[10, 8]`` Cauchy Reed-Solomon code over
  64 KiB chunks (8 data chunks and 2 parity chunks): any two missing chunks can
  be rebuilt from the eight remaining ones.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib

#: Size of the unit protected by the erasure code: one segment of every pack.
SEGMENT_SIZE = 65536

#: Number of packs in a repair set.
PACK_COUNT = 8

#: Number of parity chunks stored per segment number.
PARITY_COUNT = 2

#: DEFLATE back-reference window (also the dictionary size needed for restarts).
DEFLATE_WINDOW = 32768

Z_OK = 0
Z_STREAM_END = 1
Z_BUF_ERROR = -5
Z_BLOCK = 5
_Z_DATA_TYPE_BLOCK_BOUNDARY = 128
_Z_DATA_TYPE_LAST_BLOCK = 64


class DeflateParseError(ValueError):
    """Raised when a DEFLATE stream cannot be walked safely."""


def segment_digest(data: bytes) -> bytes:
    """Return the 32-byte digest used to verify one stored pack segment."""
    return hashlib.sha256(data).digest()


def shift_bits(data: bytes, bit_offset: int) -> bytes:
    """Return ``data`` with the first ``bit_offset`` bits removed.

    The first bit of the result is bit ``bit_offset`` of ``data``.
    """
    if bit_offset < 0:
        raise ValueError('bit_offset must be non-negative')
    if bit_offset == 0:
        return bytes(data)
    start, remainder = divmod(bit_offset, 8)
    if start >= len(data):
        if bit_offset == len(data) * 8:
            return b''
        raise ValueError('bit_offset is past the end of the data')
    tail = data[start:]
    value = int.from_bytes(tail, 'little') >> remainder
    n_bytes = (len(tail) * 8 - remainder + 7) // 8
    return value.to_bytes(n_bytes, 'little')


# ---------------------------------------------------------------------------
# DEFLATE block walking
# ---------------------------------------------------------------------------

class _ZStream(ctypes.Structure):
    _fields_ = [
        ('next_in', ctypes.c_void_p),
        ('avail_in', ctypes.c_uint),
        ('total_in', ctypes.c_ulong),
        ('next_out', ctypes.c_void_p),
        ('avail_out', ctypes.c_uint),
        ('total_out', ctypes.c_ulong),
        ('msg', ctypes.c_char_p),
        ('state', ctypes.c_void_p),
        ('zalloc', ctypes.c_void_p),
        ('zfree', ctypes.c_void_p),
        ('opaque', ctypes.c_void_p),
        ('data_type', ctypes.c_int),
        ('adler', ctypes.c_ulong),
        ('reserved', ctypes.c_ulong),
    ]


def _load_libz():
    """Try to load libz through ctypes; return ``None`` if not possible."""
    candidates = []
    found = ctypes.util.find_library('z')
    if found:
        candidates.append(found)
    candidates += ['libz.so.1', 'libz.so', 'libz.dylib']
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            lib.zlibVersion.restype = ctypes.c_char_p
            lib.inflateInit2_.argtypes = [
                ctypes.POINTER(_ZStream), ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
            ]
            lib.inflate.argtypes = [ctypes.POINTER(_ZStream), ctypes.c_int]
            lib.inflateEnd.argtypes = [ctypes.POINTER(_ZStream)]
            if lib.inflateInit2_ is None:  # pragma: no cover
                continue
            return lib
        except (OSError, AttributeError):  # pragma: no cover - platform dependent
            continue
    return None  # pragma: no cover - platform dependent


_LIBZ = _load_libz()


def _block_starts_ctypes(body: bytes) -> list[tuple[int, int]]:
    """Return ``(bit_offset, out_offset)`` for all block starts, using libz."""
    if _LIBZ is None:  # pragma: no cover - platform dependent
        raise DeflateParseError('libz is not available')

    stream = _ZStream()
    init = _LIBZ.inflateInit2_(
        ctypes.byref(stream), -15, _LIBZ.zlibVersion(), ctypes.sizeof(_ZStream)
    )
    if init != Z_OK:  # pragma: no cover - should not happen
        raise DeflateParseError(f'zlib inflateInit2 failed with code {init}')

    out_size = 1 << 20
    in_buffer = ctypes.create_string_buffer(body)
    out_buffer = ctypes.create_string_buffer(out_size)
    in_address = ctypes.addressof(in_buffer)
    out_address = ctypes.addressof(out_buffer)
    results: list[tuple[int, int]] = []
    try:
        stream.next_in = in_address
        stream.avail_in = len(body)
        while True:
            previous_out = stream.total_out
            stream.next_in = in_address + int(stream.total_in)
            stream.avail_in = len(body) - int(stream.total_in)
            stream.next_out = out_address
            stream.avail_out = out_size
            code = _LIBZ.inflate(ctypes.byref(stream), Z_BLOCK)
            boundary = stream.data_type & _Z_DATA_TYPE_BLOCK_BOUNDARY
            last_block = stream.data_type & _Z_DATA_TYPE_LAST_BLOCK
            if boundary and not last_block and code == Z_OK:
                # A block boundary that is not the end of the last block marks
                # the start of the next block.
                bit_offset = int(stream.total_in) * 8 - (stream.data_type & 7)
                results.append((bit_offset, int(stream.total_out)))
            if code == Z_STREAM_END:
                break
            if code not in (Z_OK, Z_BUF_ERROR):
                raise DeflateParseError(
                    f'zlib inflate failed with code {code}: {stream.msg!r}'
                )
            if code == Z_BUF_ERROR and stream.avail_in == 0:
                break
    finally:
        _LIBZ.inflateEnd(ctypes.byref(stream))
    if not results or results[0] != (0, 0):
        # libz reports the boundary of single-block streams only as part of
        # the final Z_STREAM_END, which is filtered out above; the first block
        # of every DEFLATE stream always starts at bit 0.
        results.insert(0, (0, 0))
    return results


_LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43,
             51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
_LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
              4, 4, 4, 4, 5, 5, 5, 5, 0]
_DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
               9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
_CODE_LENGTH_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
_FIXED_LIT_LENGTHS = [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8
_FIXED_DIST_LENGTHS = [5] * 30


class _BitReader:
    """Read DEFLATE bits, keeping track of the absolute bit position."""

    __slots__ = ('data', 'byte_pos', 'bit_buffer', 'bit_count')

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.byte_pos = 0
        self.bit_buffer = 0
        self.bit_count = 0

    def _fill(self, count: int) -> None:
        while self.bit_count < count and self.byte_pos < len(self.data):
            self.bit_buffer |= self.data[self.byte_pos] << self.bit_count
            self.byte_pos += 1
            self.bit_count += 8

    def bit(self) -> int:
        if self.bit_count == 0:
            if self.byte_pos >= len(self.data):
                raise DeflateParseError('unexpected end of DEFLATE stream')
            self.bit_buffer = self.data[self.byte_pos]
            self.byte_pos += 1
            self.bit_count = 8
        value = self.bit_buffer & 1
        self.bit_buffer >>= 1
        self.bit_count -= 1
        return value

    def bits(self, count: int) -> int:
        self._fill(count)
        if self.bit_count < count:
            raise DeflateParseError('unexpected end of DEFLATE stream')
        value = self.bit_buffer & ((1 << count) - 1)
        self.bit_buffer >>= count
        self.bit_count -= count
        return value

    def align(self) -> None:
        drop = self.bit_count % 8
        self.bit_buffer >>= drop
        self.bit_count -= drop

    def bit_position(self) -> int:
        return self.byte_pos * 8 - self.bit_count

    def read_bytes(self, count: int) -> None:
        """Skip ``count`` whole bytes (the caller must have aligned first)."""
        self.align()
        while count and self.bit_count >= 8:
            self.bit_buffer >>= 8
            self.bit_count -= 8
            count -= 1
        if count:
            self.byte_pos += count
            if self.byte_pos > len(self.data):
                raise DeflateParseError('unexpected end of DEFLATE stream')


def _canonical_table(lengths):
    max_len = max(lengths) if lengths else 0
    counts = [0] * (max_len + 1)
    for length in lengths:
        if length:
            counts[length] += 1
    code = 0
    next_code = [0] * (max_len + 2)
    for length in range(1, max_len + 1):
        code = (code + counts[length - 1]) << 1
        next_code[length] = code
    table = {}
    for symbol, length in enumerate(lengths):
        if length:
            table[(length, next_code[length])] = symbol
            next_code[length] += 1
    return max_len, table


def _decode_symbol(reader: _BitReader, max_len: int, table) -> int:
    code = 0
    for length in range(1, max_len + 1):
        code = (code << 1) | reader.bit()
        if (length, code) in table:
            return table[(length, code)]
    raise DeflateParseError('invalid Huffman code in DEFLATE stream')


def _dynamic_lengths(reader: _BitReader):
    n_literal = reader.bits(5) + 257
    n_distance = reader.bits(5) + 1
    n_code_length = reader.bits(4) + 4
    code_lengths = [0] * 19
    for index in range(n_code_length):
        code_lengths[_CODE_LENGTH_ORDER[index]] = reader.bits(3)
    max_len, table = _canonical_table(code_lengths)
    lengths: list[int] = []
    while len(lengths) < n_literal + n_distance:
        symbol = _decode_symbol(reader, max_len, table)
        if symbol < 16:
            lengths.append(symbol)
        elif symbol == 16:
            if not lengths:
                raise DeflateParseError('repeat code with no previous length')
            lengths.extend([lengths[-1]] * (reader.bits(2) + 3))
        elif symbol == 17:
            lengths.extend([0] * (reader.bits(3) + 3))
        else:
            lengths.extend([0] * (reader.bits(7) + 11))
    if len(lengths) != n_literal + n_distance:
        raise DeflateParseError('invalid code lengths in DEFLATE stream')
    return lengths[:n_literal], lengths[n_literal:]


def _block_starts_python(body: bytes) -> list[tuple[int, int]]:
    """Pure-Python DEFLATE walker (fallback when libz is unavailable)."""
    reader = _BitReader(body)
    out_offset = 0
    results: list[tuple[int, int]] = []
    while True:
        start = reader.bit_position()
        final = reader.bit()
        btype = reader.bits(2)
        results.append((start, out_offset))
        if btype == 0:
            reader.align()
            length = reader.bits(16)
            nlength = reader.bits(16)
            if length ^ nlength != 0xFFFF:
                raise DeflateParseError('invalid stored block length')
            reader.read_bytes(length)
            out_offset += length
        elif btype == 3:
            raise DeflateParseError('invalid DEFLATE block type 3')
        else:
            if btype == 1:
                lit_lengths, dist_lengths = _FIXED_LIT_LENGTHS, _FIXED_DIST_LENGTHS
            else:
                lit_lengths, dist_lengths = _dynamic_lengths(reader)
            max_lit, lit_table = _canonical_table(lit_lengths)
            max_dist, dist_table = _canonical_table(dist_lengths)
            while True:
                symbol = _decode_symbol(reader, max_lit, lit_table)
                if symbol < 256:
                    out_offset += 1
                elif symbol == 256:
                    break
                else:
                    index = symbol - 257
                    if index >= 29:
                        raise DeflateParseError('invalid length symbol')
                    out_offset += _LEN_BASE[index] + reader.bits(_LEN_EXTRA[index])
                    dist_symbol = _decode_symbol(reader, max_dist, dist_table)
                    if dist_symbol >= 30:
                        raise DeflateParseError('invalid distance symbol')
                    reader.bits(_DIST_EXTRA[dist_symbol])
        if final:
            break
    return results


def deflate_block_starts(body: bytes) -> list[tuple[int, int]]:
    """Return ``(bit_offset, out_offset)`` for every DEFLATE block start.

    The fast implementation uses libz through :mod:`ctypes`; when libz cannot be
    loaded (or fails unexpectedly) the pure-Python parser is used instead.  Both
    return identical results, which the test-suite checks.
    """
    if _LIBZ is None:  # pragma: no cover - platform dependent
        return _block_starts_python(body)
    try:
        return _block_starts_ctypes(body)
    except DeflateParseError as exc:
        if 'libz is not available' in str(exc):  # pragma: no cover - defensive
            return _block_starts_python(body)
        raise
    except Exception:  # pragma: no cover - platform dependent fallback
        return _block_starts_python(body)


# ---------------------------------------------------------------------------
# GF(2^8) and Cauchy Reed-Solomon [10, 8]
# ---------------------------------------------------------------------------

_EXP = [0] * 512
_LOG = [0] * 256
_value = 1
for _index in range(255):
    _EXP[_index] = _value
    _LOG[_value] = _index
    _value <<= 1
    if _value & 0x100:
        _value ^= 0x11D
for _index in range(255, 512):
    _EXP[_index] = _EXP[_index - 255]


def gf_mul(left: int, right: int) -> int:
    """Multiply two GF(2^8) elements (primitive polynomial ``0x11d``)."""
    if left == 0 or right == 0:
        return 0
    return _EXP[_LOG[left] + _LOG[right]]


def gf_inv(value: int) -> int:
    """Return the multiplicative inverse of ``value`` in GF(2^8)."""
    if value == 0:
        raise ZeroDivisionError('0 has no inverse in GF(2^8)')
    return _EXP[255 - _LOG[value]]


# Cauchy matrix with evaluation points x_j (parity) and y_i (data): 1/(x_j + y_i).
# Any square submatrix of a Cauchy matrix is invertible, so the systematic
# [10, 8] matrix formed by the identity and this matrix is MDS.
_PARITY_POINTS = [0x00, 0x01]
_DATA_POINTS = [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09]

CAUCHY = [[gf_inv(x ^ y) for y in _DATA_POINTS] for x in _PARITY_POINTS]

#: Full 10x8 systematic generator matrix.
GENERATOR = [[1 if row == column else 0 for column in range(PACK_COUNT)] for row in range(PACK_COUNT)]
GENERATOR += [row[:] for row in CAUCHY]

_MULTIPLICATION_TABLES = {
    scalar: bytes(gf_mul(scalar, value) for value in range(256))
    for scalar in range(1, 256)
}


def gf_scale(chunk: bytes, scalar: int) -> bytes:
    """Multiply every byte of ``chunk`` by ``scalar`` in GF(2^8)."""
    if scalar == 0:
        return bytes(len(chunk))
    if scalar == 1:
        return bytes(chunk)
    return chunk.translate(_MULTIPLICATION_TABLES[scalar])


def _xor(left: bytes, right: bytes) -> bytes:
    return (int.from_bytes(left, 'little') ^ int.from_bytes(right, 'little')).to_bytes(len(left), 'little')


def encode_parity(chunks) -> list[bytes]:
    """Return the two parity chunks for eight equal-length data chunks."""
    if len(chunks) != PACK_COUNT:
        raise ValueError(f'expected {PACK_COUNT} chunks, got {len(chunks)}')
    length = len(chunks[0])
    if any(len(chunk) != length for chunk in chunks):
        raise ValueError('all chunks must have the same length')
    parity = []
    for row in CAUCHY:
        result = bytes(length)
        for scalar, chunk in zip(row, chunks):
            if scalar == 1:
                result = _xor(result, chunk)
            else:
                result = _xor(result, gf_scale(chunk, scalar))
        parity.append(result)
    return parity


def _invert_matrix(matrix):
    size = len(matrix)
    augmented = [row[:] + [1 if i == j else 0 for j in range(size)] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = next((row for row in range(column, size) if augmented[row][column]), None)
        if pivot is None:
            raise ValueError('singular matrix')
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        factor = gf_inv(augmented[column][column])
        augmented[column] = [gf_mul(value, factor) for value in augmented[column]]
        for row in range(size):
            if row != column and augmented[row][column]:
                factor = augmented[row][column]
                augmented[row] = [
                    value ^ gf_mul(factor, other)
                    for value, other in zip(augmented[row], augmented[column])
                ]
    return [row[size:] for row in augmented]


def decode_missing(chunks, missing) -> dict[int, bytes]:
    """Rebuild the missing data chunks of one segment.

    :param chunks: list of 10 entries: indices 0-7 are the data chunks and 8-9
        the two parity chunks.  Entries in ``missing`` (data chunk indices) and
        unavailable parity chunks must be ``None``.
    :param missing: data chunk indices (0-based) that are unknown.
    :return: mapping from missing data index to the rebuilt chunk.
    """
    missing = sorted(set(missing))
    if not missing:
        return {}
    if len(missing) > PARITY_COUNT:
        raise ValueError('too many missing chunks')
    if any(index < 0 or index >= PACK_COUNT for index in missing):
        raise ValueError('missing index out of range')
    lengths = [len(chunk) for chunk in chunks if chunk is not None]
    if not lengths:
        raise ValueError('no chunk available')
    length = lengths[0]
    if any(value != length for value in lengths):
        raise ValueError('chunks have inconsistent lengths')
    # Parity rows that are actually available and usable as equations.
    equations = [
        parity_index
        for parity_index in range(PARITY_COUNT)
        if chunks[PACK_COUNT + parity_index] is not None
    ]
    if len(equations) < len(missing):
        raise ValueError('not enough parity chunks to rebuild the data')
    equations = equations[: len(missing)]
    # Right-hand side of each equation: parity chunk minus the known data.
    rhs = []
    for parity_index in equations:
        total = bytes(length)
        for data_index in range(PACK_COUNT):
            if data_index in missing:
                continue
            scalar = CAUCHY[parity_index][data_index]
            if scalar:
                total = _xor(total, gf_scale(chunks[data_index], scalar))
        rhs.append(_xor(chunks[PACK_COUNT + parity_index], total))
    matrix = [
        [CAUCHY[parity_index][data_index] for data_index in missing]
        for parity_index in equations
    ]
    inverse = _invert_matrix(matrix)
    rebuilt = {}
    for position, data_index in enumerate(missing):
        result = bytes(length)
        for row in range(len(missing)):
            coefficient = inverse[position][row]
            if coefficient:
                result = _xor(result, gf_scale(rhs[row], coefficient))
        rebuilt[data_index] = result
    return rebuilt


# ---------------------------------------------------------------------------
# Raw DEFLATE inflation starting at an arbitrary bit, with a preset window
# ---------------------------------------------------------------------------

def _inflate_ctypes(
    body: bytes, bit_offset: int, bit_limit: int, window: bytes, max_output: int, allow_short: bool = False
) -> bytes:
    """Inflate from ``bit_offset`` until ``bit_limit`` or ``max_output`` bytes.

    Uses libz's ``inflatePrime`` so that the stream can start in the middle of a
    byte, with ``window`` as the preset dictionary.
    """
    if _LIBZ is None:  # pragma: no cover - platform dependent
        raise DeflateParseError('libz is not available')
    lib = _LIBZ
    lib.inflatePrime.argtypes = [ctypes.POINTER(_ZStream), ctypes.c_int, ctypes.c_int]
    lib.inflateSetDictionary.argtypes = [ctypes.POINTER(_ZStream), ctypes.c_char_p, ctypes.c_uint]
    stream = _ZStream()
    if lib.inflateInit2_(ctypes.byref(stream), -15, lib.zlibVersion(), ctypes.sizeof(_ZStream)) != Z_OK:
        raise DeflateParseError('could not initialise zlib')
    try:
        if window:
            if lib.inflateSetDictionary(ctypes.byref(stream), window, len(window)) != Z_OK:
                raise DeflateParseError('could not set the DEFLATE dictionary')
        start_byte, remainder = divmod(bit_offset, 8)
        if remainder:
            # Prime the remaining low bits of the byte that contains the start.
            if start_byte >= len(body):
                raise DeflateParseError('restart offset outside the compressed stream')
            primed = (body[start_byte] >> remainder) & 0xFF
            if lib.inflatePrime(ctypes.byref(stream), 8 - remainder, primed) != Z_OK:
                raise DeflateParseError('could not prime the DEFLATE bit buffer')
            start_byte += 1
        end_byte = min(len(body), (bit_limit + 7) // 8)
        if start_byte > end_byte:
            raise DeflateParseError('invalid compressed range')
        data = body[start_byte:end_byte]
        in_buffer = ctypes.create_string_buffer(data)
        out_size = min(max(max_output, 1), 1 << 20)
        out_buffer = ctypes.create_string_buffer(out_size)
        stream.next_in = ctypes.addressof(in_buffer)
        stream.avail_in = len(data)
        chunks = []
        produced = 0
        while produced < max_output:
            stream.next_out = ctypes.addressof(out_buffer)
            stream.avail_out = min(out_size, max_output - produced)
            before = int(stream.total_out)
            code = lib.inflate(ctypes.byref(stream), 0)
            produced += int(stream.total_out) - before
            chunks.append(out_buffer.raw[: int(stream.total_out) - before])
            if code == Z_STREAM_END:
                break
            if code not in (Z_OK, Z_BUF_ERROR):
                raise DeflateParseError(f'zlib inflate failed with code {code}: {stream.msg!r}')
            if code == Z_BUF_ERROR and stream.avail_in == 0 and produced < max_output:
                if allow_short:
                    break
                raise DeflateParseError('compressed stream ended before the requested output')
        return b''.join(chunks)
    finally:
        lib.inflateEnd(ctypes.byref(stream))


class _InflateState:
    """Minimal pure-Python raw-DEFLATE inflater with preset window."""

    def __init__(self, body: bytes, bit_offset: int, window: bytes) -> None:
        self.data = body
        self.pos = bit_offset
        self.history = bytearray(window)
        self.window_len = len(window)
        self.end = len(body) * 8

    def bit(self) -> int:
        if self.pos >= self.end:
            raise DeflateParseError('unexpected end of compressed stream')
        value = (self.data[self.pos >> 3] >> (self.pos & 7)) & 1
        self.pos += 1
        return value

    def bits(self, count: int) -> int:
        value = 0
        for index in range(count):
            value |= self.bit() << index
        return value

    def align(self) -> None:
        self.pos = (self.pos + 7) & ~7

    def emit(self, value: int) -> None:
        self.history.append(value)

    def copy(self, distance: int, length: int) -> None:
        if distance <= 0 or distance > len(self.history):
            raise DeflateParseError('invalid back-reference distance')
        start = len(self.history) - distance
        for index in range(length):
            self.history.append(self.history[start + index])

    def output(self) -> bytes:
        return bytes(self.history[self.window_len:])

    def run(self, max_output: int) -> bytes:
        while len(self.history) - self.window_len < max_output:
            final = self.bit()
            btype = self.bits(2)
            if btype == 0:
                self.align()
                length = self.bits(16)
                nlength = self.bits(16)
                if length ^ nlength != 0xFFFF:
                    raise DeflateParseError('invalid stored block length')
                for _ in range(length):
                    self.emit(self.bits(8))
            elif btype == 3:
                raise DeflateParseError('invalid DEFLATE block type 3')
            else:
                if btype == 1:
                    lit_lengths, dist_lengths = _FIXED_LIT_LENGTHS, _FIXED_DIST_LENGTHS
                else:
                    n_lit = self.bits(5) + 257
                    n_dist = self.bits(5) + 1
                    n_cl = self.bits(4) + 4
                    code_lengths = [0] * 19
                    for index in range(n_cl):
                        code_lengths[_CODE_LENGTH_ORDER[index]] = self.bits(3)
                    max_len, table = _canonical_table(code_lengths)
                    lengths: list[int] = []
                    while len(lengths) < n_lit + n_dist:
                        symbol = self._decode(max_len, table)
                        if symbol < 16:
                            lengths.append(symbol)
                        elif symbol == 16:
                            if not lengths:
                                raise DeflateParseError('repeat code with no previous length')
                            lengths.extend([lengths[-1]] * (self.bits(2) + 3))
                        elif symbol == 17:
                            lengths.extend([0] * (self.bits(3) + 3))
                        else:
                            lengths.extend([0] * (self.bits(7) + 11))
                    if len(lengths) != n_lit + n_dist:
                        raise DeflateParseError('invalid code lengths')
                    lit_lengths, dist_lengths = lengths[:n_lit], lengths[n_lit:]
                max_lit, lit_table = _canonical_table(lit_lengths)
                max_dist, dist_table = _canonical_table(dist_lengths)
                while True:
                    symbol = self._decode(max_lit, lit_table)
                    if symbol < 256:
                        self.emit(symbol)
                    elif symbol == 256:
                        break
                    else:
                        index = symbol - 257
                        if index >= 29:
                            raise DeflateParseError('invalid length symbol')
                        length = _LEN_BASE[index] + self.bits(_LEN_EXTRA[index])
                        dist_symbol = self._decode(max_dist, dist_table)
                        if dist_symbol >= 30:
                            raise DeflateParseError('invalid distance symbol')
                        distance = (
                            [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
                             193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
                             6145, 8193, 12289, 16385, 24577][dist_symbol]
                            + self.bits(_DIST_EXTRA[dist_symbol])
                        )
                        self.copy(distance, length)
            if final:
                break
        return self.output()

    def _decode(self, max_len: int, table) -> int:
        code = 0
        for length in range(1, max_len + 1):
            code = (code << 1) | self.bit()
            if (length, code) in table:
                return table[(length, code)]
        raise DeflateParseError('invalid Huffman code')


def inflate_prefix(body: bytes, bit_offset: int, window: bytes, max_output: int) -> bytes:
    """Inflate up to ``max_output`` bytes from ``bit_offset``.

    Unlike :func:`inflate_span`, running out of compressed input before
    ``max_output`` bytes have been produced is not an error: the bytes produced
    so far are returned.  This lets a caller fetch compressed data
    incrementally.
    """
    if _LIBZ is not None:
        try:
            return _inflate_ctypes(
                body, bit_offset, len(body) * 8, window, max_output, allow_short=True
            )
        except DeflateParseError:
            raise
        except Exception:  # pragma: no cover - platform dependent fallback
            pass
    try:
        return _InflateState(body, bit_offset, window).run(max_output)
    except DeflateParseError:
        state = _InflateState(body, bit_offset, window)
        try:
            return state.run(max_output)
        except DeflateParseError as exc:  # pragma: no cover - fallback only
            if 'unexpected end' in str(exc):
                return state.output()
            raise


def inflate_span(body: bytes, bit_offset: int, bit_limit: int, window: bytes, max_output: int) -> bytes:
    """Inflate at most ``max_output`` bytes, starting at ``bit_offset``.

    :param body: the raw DEFLATE bytes.
    :param bit_offset: bit position of a block header in ``body``.
    :param bit_limit: bit position at which the caller guarantees the span ends
        (used to bound reads; inflation stops earlier at a final block).
    :param window: at most 32 KiB of decompressed data preceding the block.
    :param max_output: maximum number of bytes to produce.
    """
    if bit_offset < 0 or bit_limit < bit_offset:
        raise DeflateParseError('invalid compressed range')
    if _LIBZ is not None:
        try:
            return _inflate_ctypes(body, bit_offset, bit_limit, window, max_output)
        except DeflateParseError:
            raise
        except Exception:  # pragma: no cover - platform dependent fallback
            pass
    return _InflateState(body, bit_offset, window).run(max_output)
