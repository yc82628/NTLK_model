"""
memlog.py — Step timing and RAM tracking for the pipeline.

Measures the resident memory (RSS) of this process PLUS all its worker
processes (joblib/loky, multiprocessing), sampled every 0.5 s in a background
thread, so the peak of each step is reported even if it lasts a second.
Task Manager shows whole-system memory; this shows only the pipeline's share.
"""

import os
import threading
import time

try:
    import psutil
except ImportError:          # memory numbers are optional, timing still works
    psutil = None


def _tree_rss_gb() -> float:
    if psutil is None:
        return float("nan")
    proc = psutil.Process(os.getpid())
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.Error:
            pass
    return total / 2**30


class StepTracker:
    def __init__(self, interval: float = 0.5):
        self.start = time.time()
        self.step_peak = 0.0
        self.overall_peak = 0.0
        self.current_step = None
        self.summary = []                     # (step, minutes, peak GB)
        self._step_start = self.start
        if psutil is not None:
            threading.Thread(target=self._sample, args=(interval,),
                             daemon=True).start()

    def _sample(self, interval):
        while True:
            rss = _tree_rss_gb()
            self.step_peak = max(self.step_peak, rss)
            self.overall_peak = max(self.overall_peak, rss)
            time.sleep(interval)

    def _close_step(self):
        if self.current_step is not None:
            mins = (time.time() - self._step_start) / 60
            self.summary.append((self.current_step, mins, self.step_peak))
            print(f"[MEM] {self.current_step.split(' — ')[0]} finished: "
                  f"{mins:.1f} min, peak RAM {self.step_peak:.1f} GB")

    def step(self, title: str):
        """Close the previous step (printing its time + peak RAM), open a new one."""
        self._close_step()
        self.current_step = title
        self._step_start = time.time()
        self.step_peak = _tree_rss_gb()
        elapsed = (time.time() - self.start) / 60
        print("\n" + "=" * 60)
        print(f"[{elapsed:5.1f} min | RAM {self.step_peak:.1f} GB] {title}")
        print("=" * 60)

    def finish(self):
        self._close_step()
        self.current_step = None
        print("\n[MEM] Time and peak RAM per step (pipeline + worker processes):")
        for title, mins, peak in self.summary:
            print(f"   {title:<45s} {mins:6.1f} min   {peak:5.1f} GB")
        print(f"   {'OVERALL PEAK':<45s} {'':>10s}   {self.overall_peak:5.1f} GB")
