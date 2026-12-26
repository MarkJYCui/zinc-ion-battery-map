"""
Autonomous Ingestion Watchdog for Battery Cycler & Potentiostat Data Exports.
Monitors an inbox directory for automated exports from laboratory cyclers,
ensures file write stabilization, and triggers autonomous analysis pipelines.
"""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
import time
from typing import Callable, List, Optional, Set, Union

from models import ElectrochemicalAnalysisReport

logger = logging.getLogger(__name__)


class CyclerWatchdog:
    """Monitors ingestion folders for incoming cycler export files."""

    SUPPORTED_EXTENSIONS = {".xlsx", ".dat", ".csv", ".mpr", ".txt", ".mpt"}

    def __init__(
        self,
        watch_dir: Union[str, Path],
        processed_dir: Optional[Union[str, Path]] = None,
        callback: Optional[Callable[[Path], Optional[ElectrochemicalAnalysisReport]]] = None,
        stabilization_wait_s: float = 0.5,
    ) -> None:
        self.watch_dir = Path(watch_dir)
        self.processed_dir = Path(processed_dir) if processed_dir else self.watch_dir / "processed"
        self.callback = callback
        self.stabilization_wait_s = stabilization_wait_s
        self.processed_files: Set[str] = set()

        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def _is_file_stabilized(self, filepath: Path) -> bool:
        try:
            size1 = filepath.stat().st_size
            time.sleep(self.stabilization_wait_s)
            size2 = filepath.stat().st_size
            return size1 == size2 and size1 > 0
        except OSError:
            return False

    def _resolve_archive_dest(self, filename: str) -> Path:
        """Return a non-colliding archive destination inside `processed_dir`."""
        candidate = self.processed_dir / filename
        if not candidate.exists():
            return candidate
        stem = candidate.stem
        suffix = candidate.suffix
        counter = 1
        while True:
            numbered = self.processed_dir / f"{stem}_{counter}{suffix}"
            if not numbered.exists():
                return numbered
            counter += 1

    def scan_inbox(self) -> List[Path]:
        new_files: List[Path] = []
        if not self.watch_dir.exists():
            return []

        for p in self.watch_dir.iterdir():
            if not p.is_file():
                continue
            if p.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue
            if p.name in self.processed_files:
                continue
            if p.name.startswith("."):
                continue
            if not self._is_file_stabilized(p):
                continue
            new_files.append(p)
        return new_files

    def process_file(self, filepath: Path) -> Optional[ElectrochemicalAnalysisReport]:
        logger.info("Watchdog detected new cycler file: %s", filepath.name)
        report: Optional[ElectrochemicalAnalysisReport] = None
        if self.callback:
            try:
                report = self.callback(filepath)
            except Exception as exc:
                logger.error("Error processing %s: %s", filepath.name, exc)
                raise

        self.processed_files.add(filepath.name)
        if filepath.exists():
            dest = self._resolve_archive_dest(filepath.name)
            try:
                shutil.move(str(filepath), str(dest))
            except OSError as exc:
                logger.warning("Could not archive %s to %s: %s", filepath.name, dest.name, exc)

        return report

    def poll_once(self) -> List[ElectrochemicalAnalysisReport]:
        reports: List[ElectrochemicalAnalysisReport] = []
        for f in self.scan_inbox():
            rep = self.process_file(f)
            if rep is not None:
                reports.append(rep)
        return reports

    def run_polling_loop(
        self,
        interval_s: float = 2.0,
        max_iterations: Optional[int] = None,
    ) -> None:
        logger.info("Starting CyclerWatchdog on: %s", self.watch_dir)
        iterations = 0
        try:
            while max_iterations is None or iterations < max_iterations:
                self.poll_once()
                time.sleep(interval_s)
                iterations += 1
        except KeyboardInterrupt:
            logger.info("Watchdog monitoring stopped by user.")
