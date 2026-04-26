from __future__ import annotations

import contextlib
import os
import sys
from typing import Iterator


@contextlib.contextmanager
def suppress_stderr() -> Iterator[None]:
    """Temporarily silence noisy native-library import logs on stderr."""

    sys.stderr.flush()
    original_fd = os.dup(2)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(original_fd, 2)
        os.close(original_fd)
        os.close(devnull_fd)
