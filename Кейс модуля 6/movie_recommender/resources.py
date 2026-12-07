"""Измерение времени и RSS-памяти для учебного сравнения моделей."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import psutil

MB = 1024 * 1024


def measure_call(function: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, dict[str, float]]:
    """Выполняет функцию, измеряя длительность и sampled RSS процесса."""

    process = psutil.Process()
    before = process.memory_info().rss / MB
    samples = [before]
    stop = threading.Event()

    def sample_memory() -> None:
        while not stop.wait(0.01):
            try:
                samples.append(process.memory_info().rss / MB)
            except psutil.Error:
                return

    sampler = threading.Thread(target=sample_memory, name="rss-sampler", daemon=True)
    sampler.start()
    started = time.perf_counter()
    try:
        result = function(*args, **kwargs)
    finally:
        elapsed = time.perf_counter() - started
        stop.set()
        sampler.join()
    after = process.memory_info().rss / MB
    peak = max([after, *samples])
    return result, {
        "duration_seconds": float(elapsed),
        "rss_before_mb": float(before),
        "rss_after_mb": float(after),
        "rss_delta_mb": float(after - before),
        "peak_rss_mb": float(peak),
        "peak_rss_delta_mb": float(max(0.0, peak - before)),
    }
