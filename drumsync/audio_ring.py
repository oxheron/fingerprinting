"""Read-only consumer of the C++ audio capture ring.

The application mmaps a private file whose path is passed to DrumSync with
``--ring-path``. It holds a header and a float32 ring of the last ~12 seconds
of mic audio. This module samples the most recent window of it, timestamped
on the CLOCK_MONOTONIC epoch, without any locks: the writer publishes position
and time in a single atomic u64, and keeps a 4-second safety margin between
what it writes and what readers copy.

Layout (little-endian, data at byte 64):
    0   u64  state       (frames_written << 24) | (CLOCK_MONOTONIC ms & 0xFFFFFF)
    8   u32  magic       0x31485341 "ASH1"
    12  u32  sample_rate
    16  u32  channels
    24  u64  capacity_frames
    64  f32[capacity_frames * channels]  interleaved samples
"""

import mmap
import os
import struct
import sys
import time

import numpy as np

MAGIC = 0x31485341  # "ASH1"
HEADER_SIZE = 64
MS_WRAP = 1 << 24

DEFAULT_PATH = "/tmp/audio" if sys.platform == "darwin" else "/dev/shm/audio"


def _monotonic_ms():
    return int(time.clock_gettime(time.CLOCK_MONOTONIC) * 1000)


class AudioRing:
    def __init__(self, path=DEFAULT_PATH, timeout=10.0):
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._fd = os.open(path, os.O_RDONLY)
                break
            except FileNotFoundError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        self._mm = mmap.mmap(self._fd, 0, prot=mmap.PROT_READ)
        magic, self.sample_rate, self.channels = struct.unpack_from("<III", self._mm, 8)
        (self.capacity,) = struct.unpack_from("<Q", self._mm, 24)
        if magic != MAGIC:
            raise RuntimeError(f"{path}: bad magic {magic:#x}, layout mismatch")

        self._ring = np.frombuffer(
            self._mm, dtype=np.float32, count=self.capacity * self.channels,
            offset=HEADER_SIZE,
        ).reshape(-1, self.channels)

    def state(self):
        (s,) = struct.unpack_from("<Q", self._mm, 0)
        w, lo = s >> 24, s & (MS_WRAP - 1)
        now = _monotonic_ms()
        return w, now - ((now - lo) % MS_WRAP)

    def latest(self, seconds=8.0):
        w, t_ms = self.state()
        n = min(int(seconds * self.sample_rate), self.capacity, w)
        i = (w - n) % self.capacity
        if i + n <= self.capacity:
            buf = self._ring[i:i + n]
        else:
            buf = np.concatenate([self._ring[i:], self._ring[:i + n - self.capacity]])
        return buf.copy(), t_ms

    def age_ms(self):
        _, t_ms = self.state()
        return _monotonic_ms() - t_ms

    def close(self):
        if getattr(self, "_mm", None) is None:
            return
        # numpy keeps an exported view of the mmap; release it before closing
        # the mapping so a disposable RingSource does not leak one mapping per
        # recognition session.
        del self._ring
        self._mm.close()
        os.close(self._fd)
        self._mm = None
        self._fd = None


class WavRing:
    """AudioRing test double backed by a WAV file."""

    def __init__(self, path, realtime=False):
        with open(path, "rb") as f:
            riff = f.read()
        if riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"{path}: not a WAV file")
        fmt = raw = None
        pos = 12
        while pos + 8 <= len(riff):
            cid, size = riff[pos:pos + 4], struct.unpack_from("<I", riff, pos + 4)[0]
            body = riff[pos + 8:pos + 8 + size]
            if cid == b"fmt ":
                fmt = struct.unpack_from("<HHIIHH", body)
            elif cid == b"data":
                raw = body
            pos += 8 + size + (size & 1)
        if fmt is None or raw is None:
            raise ValueError(f"{path}: missing fmt/data chunk")
        tag, self.channels, self.sample_rate, _, _, bits = fmt
        if tag == 1 and bits == 16:
            data = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
        elif tag == 3 and bits == 32:
            data = np.frombuffer(raw, np.float32)
        else:
            raise ValueError(f"unsupported WAV format tag={tag} bits={bits}")
        self._data = data.reshape(-1, self.channels)
        self._realtime = realtime
        self._epoch = time.monotonic()
        self._pos = 0

    def latest(self, seconds=8.0):
        if self._realtime:
            self._pos = int((time.monotonic() - self._epoch) * self.sample_rate)
        w = min(self._pos, len(self._data))
        n = min(int(seconds * self.sample_rate), w)
        return self._data[w - n:w].copy(), int(w * 1000 / self.sample_rate)

    def advance(self, seconds):
        self._pos += int(seconds * self.sample_rate)

    def close(self):
        pass
