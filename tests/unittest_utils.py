# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Test helpers derived from Newton's `newton/tests/unittest_utils.py`."""

import ctypes
import ctypes.util
import io
import os
import re
import sys
import tempfile
import unittest

import warp as wp

try:
    LIBC = ctypes.CDLL(ctypes.util.find_library("c"))
except OSError:
    LIBC = None


def get_test_devices(mode=None):
    """Return the CPU device followed by `get_cuda_test_devices(mode)`."""
    return [wp.get_device("cpu"), *get_cuda_test_devices(mode)]


def get_cuda_test_devices(mode=None):
    """Return one CUDA device per architecture.

    If every device shares one architecture and there are several, a second
    device is added (unless `mode == "unique"`), so multi-device paths still
    run.
    """
    cuda_devices = wp.get_cuda_devices()
    first_cuda_devices = {}
    for d in cuda_devices:
        if d.arch not in first_cuda_devices:
            first_cuda_devices[d.arch] = d
    selected = list(first_cuda_devices.values())
    if mode != "unique" and len(selected) == 1 and len(cuda_devices) > 1:
        for d in cuda_devices:
            if d not in selected:
                selected.append(d)
                break
    return selected


class StreamCapture:
    """Redirect `stdout`/`stderr` into a temp file.

    Capture runs between `begin()` and `end()`.
    """

    def __init__(self, stream_name):
        self.stream_name = stream_name
        self.saved = None
        self.stream_fd = None
        self.target = None
        self.tempfile = None

    def begin(self):
        if LIBC is not None:
            LIBC.fflush(None)
        self.saved = getattr(sys, self.stream_name)
        # Device printf writes to the process descriptor even during pytest capture.
        self.stream_fd = getattr(sys, f"__{self.stream_name}__").fileno()
        self.target = os.dup(self.stream_fd)
        # Closed in `end()`, after the captured bytes are read back.
        self.tempfile = io.TextIOWrapper(
            tempfile.TemporaryFile(buffering=0),  # noqa: SIM115
            encoding="utf-8",
            errors="replace",
            newline="",
            write_through=True,
        )
        os.dup2(self.tempfile.fileno(), self.stream_fd)
        setattr(sys, self.stream_name, self.tempfile)

    def end(self):
        if LIBC is not None:
            LIBC.fflush(None)
        os.dup2(self.target, self.stream_fd)
        os.close(self.target)
        self.tempfile.seek(0)
        res = self.tempfile.buffer.read()
        self.tempfile.close()
        setattr(sys, self.stream_name, self.saved)
        return str(res.decode("utf-8"))


class StdOutCapture(StreamCapture):
    def __init__(self):
        super().__init__("stdout")


class CheckOutput:
    """Fail the test if it prints anything but Warp module loads."""

    def __init__(self, test):
        self.test = test

    def __enter__(self):
        # Device printf output is flushed lazily, at the next synchronization;
        # without this a previous test's warning lands in this capture window.
        wp.synchronize()
        self.capture = StdOutCapture()
        self.capture.begin()

    def __exit__(self, exc_type, exc_value, traceback):
        wp.synchronize()
        s = self.capture.end()
        if s != "":
            print(s.rstrip())
            filtered_s = "\n".join(
                [
                    line
                    for line in s.splitlines()
                    if not (
                        line.startswith("Module") and "load on device" in line
                    )
                ]
            )
            if filtered_s.strip():
                self.test.fail(f"Unexpected output:\n'{s.rstrip()}'")


def create_test_func(func, device, check_output, **kwargs):
    def test_func(self):
        if check_output:
            with CheckOutput(self):
                func(self, device, **kwargs)
        else:
            func(self, device, **kwargs)

    if hasattr(func, "__unittest_expecting_failure__"):
        test_func.__unittest_expecting_failure__ = (
            func.__unittest_expecting_failure__
        )
    return test_func


@unittest.skip("No selected devices are available for this test.")
def skip_test_func(self):
    pass


def sanitize_identifier(s):
    """Replace every non-identifier character with '_'."""
    s = str(s)
    if s.isidentifier():
        return s
    return re.sub(r"\W|^(?=\d)", "_", s)


def add_function_test(
    cls, name, func, devices=None, check_output=True, **kwargs
):
    """Attach `func` to `cls` as one test method per device in `devices`."""
    if devices is None:
        setattr(cls, name, create_test_func(func, None, check_output, **kwargs))
    elif isinstance(devices, list):
        if not devices:
            setattr(cls, name, skip_test_func)
        else:
            for device in devices:
                setattr(
                    cls,
                    name + "_" + sanitize_identifier(device),
                    create_test_func(func, device, check_output, **kwargs),
                )
    else:
        setattr(
            cls,
            name + "_" + sanitize_identifier(devices),
            create_test_func(func, devices, check_output, **kwargs),
        )
