"""Unit tests for the low-level codecs used by the repair module."""

from __future__ import annotations

import os
import random
import zlib

import pytest

from disk_objectstore import _repair_codec as codec


def _streams(seed: int = 1, count: int = 12):
    """Return ``(original, raw_deflate_body)`` pairs with varied compressibility."""
    generator = random.Random(seed)
    for trial in range(count):
        parts: list[bytes] = []
        total = 0
        while total < generator.randint(100, 200000):
            kind = generator.random()
            if kind < 0.4:
                part = generator.randbytes(generator.randint(100, 8000))
            elif kind < 0.7:
                part = bytes([trial % 251]) * generator.randint(100, 12000)
            else:
                part = (b'abcdefgh' * (trial + 1)) * generator.randint(10, 500)
            parts.append(part)
            total += len(part)
        original = b''.join(parts)
        # Include a zero run to provoke stored blocks.
        original = original[: len(original) // 2] + bytes(20000) + original[len(original) // 2 :]
        level = generator.choice([0, 1, 6, 9])
        body = zlib.compress(original, level)[2:-4]
        yield original, body


@pytest.mark.parametrize('use_libz', [True, False])
def test_block_starts_agree_and_restart(use_libz, monkeypatch):
    if use_libz and codec._LIBZ is None:
        pytest.skip('libz is not available')
    if not use_libz:
        monkeypatch.setattr(codec, '_LIBZ', None)
    for original, body in _streams():
        starts = codec.deflate_block_starts(body)
        assert starts[0] == (0, 0)
        assert starts == sorted(starts)
        previous_out = 0
        for index, (bit_offset, out_offset) in enumerate(starts):
            assert out_offset >= previous_out
            previous_out = out_offset
            assert 0 <= bit_offset <= len(body) * 8
            if index + 1 < len(starts):
                bit_end = starts[index + 1][0]
                out_end = starts[index + 1][1]
            else:
                bit_end = len(body) * 8
                out_end = len(original)
            byte_begin = bit_offset // 8
            byte_end = (bit_end + 7) // 8
            window = original[max(0, out_offset - 32768) : out_offset]
            produced = codec.inflate_span(
                body[byte_begin:byte_end],
                bit_offset - byte_begin * 8,
                bit_end - byte_begin * 8,
                window,
                out_end - out_offset,
            )
            assert produced == original[out_offset:out_end]


def test_libz_and_python_walker_agree(monkeypatch):
    if codec._LIBZ is None:
        pytest.skip('libz is not available')
    for original, body in _streams(seed=7):
        fast = codec.deflate_block_starts(body)
        monkeypatch.setattr(codec, '_LIBZ', None)
        try:
            slow = codec.deflate_block_starts(body)
        finally:
            monkeypatch.undo()
        assert fast == slow


def test_inflate_prefix_returns_partial_output():
    original = bytes(range(256)) * 400
    body = zlib.compress(original, 1)[2:-4]
    out = codec.inflate_prefix(body, 0, b'', 1000)
    assert out == original[:1000]


def test_shift_bits_round_trip():
    data = os.urandom(64)
    assert codec.shift_bits(data, 0) == data
    for bit in range(0, 9):
        shifted = codec.shift_bits(data, bit)
        assert int.from_bytes(shifted, 'little') == int.from_bytes(data, 'little') >> bit


def test_erasure_code_rebuilds_any_two():
    generator = random.Random(3)
    chunks = [generator.randbytes(codec.SEGMENT_SIZE) for _ in range(codec.PACK_COUNT)]
    parity = codec.encode_parity(chunks)
    assert len(parity) == codec.PARITY_COUNT
    full = chunks + parity
    for first in range(codec.PACK_COUNT):
        for second in range(first + 1, codec.PACK_COUNT):
            damaged = list(full)
            damaged[first] = None
            damaged[second] = None
            rebuilt = codec.decode_missing(damaged, [first, second])
            assert rebuilt[first] == chunks[first]
            assert rebuilt[second] == chunks[second]


def test_erasure_code_uses_available_parity():
    generator = random.Random(4)
    chunks = [generator.randbytes(1024) for _ in range(codec.PACK_COUNT)]
    parity = codec.encode_parity(chunks)
    damaged = chunks + parity
    # One data chunk and one parity chunk are unavailable.
    damaged[5] = None
    damaged[codec.PACK_COUNT] = None
    rebuilt = codec.decode_missing(damaged, [5])
    assert rebuilt[5] == chunks[5]
    # Too many missing chunks is an explicit error.
    damaged = chunks + parity
    damaged[0] = damaged[1] = damaged[2] = None
    damaged[codec.PACK_COUNT] = damaged[codec.PACK_COUNT + 1] = None
    with pytest.raises(ValueError, match='too many missing'):
        codec.decode_missing(damaged, [0, 1, 2])
