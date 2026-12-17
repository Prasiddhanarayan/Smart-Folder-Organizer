"""Event-driven background folder watcher using Python watchdog (macOS FSEvents).

Monitors an inbox folder (default: test_inbox/) in real time and automatically
classifies and organizes newly added files using the exact same collision-safe,
history-logged pipeline from src/organizer.py.

macOS Safeguards:
- Handles both on_created and on_moved (Chrome/Safari finalize downloads via rename)
- Ignores hidden dotfiles (.DS_Store, ._*) and temporary browser downloads (.crdownload, .download, .part, .tmp)
- Debounces & checks file-size stability before reading so large files finish copying first
- Single sequential worker queue so Ollama never spikes RAM on concurrent drops
"""

from __future__ import annotations

import argparse
import queue
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.classifier import BackendType, DEFAULT_BACKEND, DEFAULT_GEMINI_MODEL, DEFAULT_OLLAMA_MODEL
from src.organizer import DEFAULT_HISTORY_PATH, apply_plan, plan_moves
from src.reader import DEFAULT_RULES_PATH, load_rules

TEMP_DOWNLOAD_EXTENSIONS = {
    ".crdownload",
    ".download",
    ".part",
    ".tmp",
    ".temp",
    ".opdownload",
    ".partial",
}


def should_ignore_path(path: Path, watch_root: Path) -> bool:
    """Return True for directories, pinned launchers, hidden macOS junk, or incomplete browser downloads."""
    if path.suffix.lower() in TEMP_DOWNLOAD_EXTENSIONS or path.suffix.lower() == ".webloc":
        return True
    if (
        path.name.lower().startswith("00_open_smart_folder_organizer")
        or path.name.lower() in {"launch_organizer.command", "smart folder organizer.command"}
    ):
        return True
    try:
        rel_parts = path.resolve().relative_to(watch_root.resolve()).parts
    except ValueError:
        rel_parts = path.parts
    if any(
        part.startswith(".")
        or part.lower() in {"__macosx", "node_modules", ".venv", "venv"}
        or part.lower().endswith((".app", ".framework", ".bundle", ".photoslibrary", ".xcodeproj"))
        for part in rel_parts[:-1]
    ):
        return True
    if any(part.startswith(".") or part == "__MACOSX" for part in rel_parts):
        return True
    return False


def wait_until_file_stable(
    path: Path,
    *,
    settle_seconds: float = 2.0,
    max_wait_seconds: float = 30.0,
) -> bool:
    """Wait until `path` exists as a regular file and stops changing size."""
    if settle_seconds > 0:
        time.sleep(settle_seconds)

    deadline = time.monotonic() + max_wait_seconds
    prev_size = -1
    while time.monotonic() < deadline:
        if not path.exists() or not path.is_file():
            return False
        try:
            curr_size = path.stat().st_size
        except OSError:
            return False
        if curr_size == prev_size and curr_size >= 0:
            return True
        prev_size = curr_size
        time.sleep(0.5)
    return path.exists() and path.is_file()


class InboxEventHandler(FileSystemEventHandler):
    """Watchdog handler that enqueues newly added or finalized files."""

    def __init__(
        self,
        watch_root: Path,
        work_queue: "queue.Queue[Path]",
        *,
        console: Console,
    ) -> None:
        super().__init__()
        self.watch_root = watch_root.resolve()
        self.work_queue = work_queue
        self.console = console
        self._lock = threading.Lock()
        self._in_flight: set[Path] = set()

    def _enqueue(self, raw_path: str) -> None:
        path = Path(raw_path)
        if should_ignore_path(path, self.watch_root):
            return
        resolved = path.resolve()
        with self._lock:
            if resolved in self._in_flight:
                return
            self._in_flight.add(resolved)
        self.work_queue.put(resolved)

    def mark_done(self, path: Path) -> None:
        with self._lock:
            self._in_flight.discard(path.resolve())

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._enqueue(str(event.src_path))

    def on_moved(self, event: FileSystemEvent) -> None:
        # Browsers finalize downloads by renaming file.pdf.crdownload -> file.pdf
        if not event.is_directory and getattr(event, "dest_path", None):
            self._enqueue(str(event.dest_path))


class FolderWatcherService:
    """Background folder watcher orchestrating watchdog Observer + sequential AI worker."""

    def __init__(
        self,
        inbox_dir: str | Path,
        output_dir: str | Path,
        *,
        rules: Optional[dict[str, Any]] = None,
        rules_path: str | Path = DEFAULT_RULES_PATH,
        history_path: str | Path = DEFAULT_HISTORY_PATH,
        backend: BackendType = DEFAULT_BACKEND,
        model: Optional[str] = None,
        enable_vision: bool = True,
        dry_run: bool = False,
        settle_seconds: float = 2.0,
        recursive: bool = True,
        console: Optional[Console] = None,
    ) -> None:
        self.inbox_dir = Path(inbox_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.rules = rules if rules is not None else load_rules(rules_path)
        self.history_path = Path(history_path).resolve()
        self.backend: BackendType = backend
        self.model = model or (DEFAULT_GEMINI_MODEL if backend == "gemini" else DEFAULT_OLLAMA_MODEL)
        self.enable_vision = enable_vision
        self.dry_run = dry_run
        self.settle_seconds = settle_seconds
        self.recursive = recursive
        self.console = console or Console()

        self._queue: "queue.Queue[Path]" = queue.Queue()
        self._stop_event = threading.Event()
        self._handler = InboxEventHandler(self.inbox_dir, self._queue, console=self.console)
        self._observer = Observer()
        self._worker: Optional[threading.Thread] = None
        self.processed_events: list[dict[str, Any]] = []

    def _process_single_file(self, path: Path) -> None:
        try:
            if not wait_until_file_stable(path, settle_seconds=self.settle_seconds):
                return
            if should_ignore_path(path, self.inbox_dir):
                return

            t0 = time.perf_counter()
            self.console.print(f"[cyan]Detected:[/cyan] {path.name} — classifying...")
            plan = plan_moves(
                self.inbox_dir,
                self.output_dir,
                rules=self.rules,
                backend=self.backend,
                model=self.model,
                enable_vision=self.enable_vision,
                files=[path],
            )
            if not plan:
                return

            batch_id: Optional[str] = None
            if not self.dry_run:
                batch = apply_plan(
                    plan,
                    inbox_dir=self.inbox_dir,
                    output_dir=self.output_dir,
                    history_path=self.history_path,
                )
                batch_id = batch.get("batch_id")

            elapsed = time.perf_counter() - t0
            for item in plan:
                tag = "[yellow]DRY-RUN[/yellow]" if self.dry_run else "[bold green]SORTED[/bold green]"
                batch_note = f" [dim]({batch_id})[/dim]" if batch_id else ""
                self.console.print(
                    f"  {tag} {item.source_display} -> "
                    f"[green]{item.target_folder}[/green]/[bold]{item.target_filename}[/bold] "
                    f"({item.confidence}%, {elapsed:.1f}s){batch_note}"
                )
                self.processed_events.append(
                    {
                        "source": item.source_display,
                        "action": item.action,
                        "target_folder": item.target_folder,
                        "target_filename": item.target_filename,
                        "destination": str(item.destination_path),
                        "confidence": item.confidence,
                        "batch_id": batch_id,
                        "elapsed_sec": round(elapsed, 2),
                    }
                )
        except Exception as exc:
            self.console.print(f"[red]Watcher error on {path.name}:[/red] {exc}")
        finally:
            self._handler.mark_done(path)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                path = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                self._process_single_file(path)
            finally:
                self._queue.task_done()

    def start(self) -> None:
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._worker = threading.Thread(target=self._worker_loop, name="sfo-watcher-worker", daemon=True)
        self._worker.start()
        self._observer.schedule(self._handler, str(self.inbox_dir), recursive=self.recursive)
        self._observer.start()
        mode = "DRY-RUN" if self.dry_run else "LIVE AUTO-SORT"
        self.console.print(
            f"[bold cyan]Watching[/bold cyan] {self.inbox_dir} -> {self.output_dir} "
            f"([bold]{mode}[/bold], model={self.model}, settle={self.settle_seconds}s). Press Ctrl+C to stop."
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._observer.is_alive():
            self._observer.stop()
            self._observer.join(timeout=5)
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=10)
        self.console.print("[dim]Watcher stopped cleanly.[/dim]")

    def wait_until_idle(self, timeout: float = 30.0) -> bool:
        """Helper for tests: wait until all queued files have finished processing."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.2)
        return self._queue.unfinished_tasks == 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live background folder watcher using watchdog — auto-sorts newly added files."
    )
    parser.add_argument("--rules", default=str(DEFAULT_RULES_PATH), help="Path to rules.yaml")
    parser.add_argument("--inbox", default=None, help="Directory to watch (defaults to rules.yaml paths.inbox)")
    parser.add_argument("--output", default=None, help="Destination root (defaults to rules.yaml paths.output)")
    parser.add_argument("--history-file", default=str(DEFAULT_HISTORY_PATH), help="Path to history.json")
    parser.add_argument("--backend", choices=["gemini", "ollama"], default=DEFAULT_BACKEND, help="AI backend")
    parser.add_argument("--model", default=None, help="Override model name for selected backend")
    parser.add_argument("--settle-seconds", type=float, default=2.0, help="Debounce delay before reading new files")
    parser.add_argument("--dry-run", action="store_true", help="Log proposed moves without moving files")
    parser.add_argument("--no-vision", action="store_true", help="Skip Ollama VLM for images/scanned PDFs")
    args = parser.parse_args()

    rules = load_rules(args.rules)
    paths_cfg = rules.get("paths") or {}
    inbox_dir = Path(args.inbox) if args.inbox else (_PROJECT_ROOT / paths_cfg.get("inbox", "test_inbox"))
    output_dir = Path(args.output) if args.output else (_PROJECT_ROOT / paths_cfg.get("output", "sorted_output"))

    service = FolderWatcherService(
        inbox_dir,
        output_dir,
        rules=rules,
        history_path=args.history_file,
        backend=args.backend,
        model=args.model,
        enable_vision=not args.no_vision,
        dry_run=args.dry_run,
        settle_seconds=args.settle_seconds,
    )

    stop_requested = threading.Event()

    def _handle_signal(signum: int, frame: Any) -> None:
        stop_requested.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    service.start()
    try:
        while not stop_requested.is_set():
            time.sleep(0.5)
    finally:
        service.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
