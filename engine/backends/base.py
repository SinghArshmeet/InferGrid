"""Shared backend helper utilities (process RSS, tensor byte conversions)."""

from __future__ import annotations

import os


def read_process_rss_mib() -> float | None:
    """Read current process resident set size (RSS) in MiB on Linux."""
    try:
        with open("/proc/self/statm", encoding="utf-8") as f:
            parts = f.read().split()
        if len(parts) < 2:
            return None
        rss_pages = int(parts[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((rss_pages * page_size) / (1024.0 * 1024.0), 2)
    except (OSError, ValueError):
        return None
