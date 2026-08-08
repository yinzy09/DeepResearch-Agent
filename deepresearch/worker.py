"""Durable database-backed worker for project research runs."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
from concurrent.futures import Future, ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv()

from .chat_research import execute_research_run_with_chat_delivery, materialize_chat_research_turn  # noqa: E402
from .observability import WORKER_IN_FLIGHT  # noqa: E402 - dotenv must load before runtime modules
from .research_projects import (  # noqa: E402
    ensure_research_project_storage_ready,
    list_pending_chat_research_deliveries,
    list_runnable_research_runs,
)


LOGGER = logging.getLogger("deepresearch.worker")


class ResearchWorker:
    def __init__(self, *, concurrency: int = 2, poll_seconds: float = 2.0) -> None:
        self.concurrency = max(1, concurrency)
        self.poll_seconds = max(0.2, poll_seconds)
        self.stop_event = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="research-run")
        self.in_flight: dict[str, Future[None]] = {}

    def request_stop(self, *_: object) -> None:
        self.stop_event.set()

    def run_once(self) -> int:
        self._reap_completed()
        self._deliver_terminal_chat_runs()
        WORKER_IN_FLIGHT.set(len(self.in_flight))
        available = self.concurrency - len(self.in_flight)
        if available <= 0:
            return 0
        submitted = 0
        for run in list_runnable_research_runs(limit=available * 3):
            run_id = str(run["run_id"])
            if run_id in self.in_flight:
                continue
            future = self.executor.submit(execute_research_run_with_chat_delivery, run_id, str(run["user_id"]))
            self.in_flight[run_id] = future
            WORKER_IN_FLIGHT.set(len(self.in_flight))
            submitted += 1
            if submitted >= available:
                break
        return submitted

    def _deliver_terminal_chat_runs(self) -> None:
        for turn in list_pending_chat_research_deliveries(limit=max(self.concurrency * 4, 8)):
            try:
                materialize_chat_research_turn(str(turn["run_id"]), str(turn["user_id"]))
            except Exception:
                LOGGER.exception("chat research reconciliation failed run_id=%s", turn["run_id"])

    def serve(self) -> None:
        ensure_research_project_storage_ready()
        LOGGER.info("research worker started concurrency=%s", self.concurrency)
        while not self.stop_event.is_set():
            self.run_once()
            self.stop_event.wait(self.poll_seconds)
        self.executor.shutdown(wait=True, cancel_futures=False)
        self._reap_completed()
        LOGGER.info("research worker stopped")

    def _reap_completed(self) -> None:
        for run_id, future in list(self.in_flight.items()):
            if not future.done():
                continue
            try:
                future.result()
            except Exception:
                LOGGER.exception("research run escaped its failure handler run_id=%s", run_id)
            self.in_flight.pop(run_id, None)
        WORKER_IN_FLIGHT.set(len(self.in_flight))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run durable DeepResearch jobs")
    parser.add_argument("--once", action="store_true", help="poll once and wait for submitted work")
    parser.add_argument("--check", action="store_true", help="verify worker storage dependencies")
    args = parser.parse_args()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    ensure_research_project_storage_ready()
    if args.check:
        return 0
    worker = ResearchWorker(
        concurrency=int(os.getenv("RESEARCH_RUN_WORKERS", "2")),
        poll_seconds=float(os.getenv("RESEARCH_WORKER_POLL_SECONDS", "2")),
    )
    if args.once:
        worker.run_once()
        worker.executor.shutdown(wait=True, cancel_futures=False)
        worker._reap_completed()
        return 0
    signal.signal(signal.SIGINT, worker.request_stop)
    signal.signal(signal.SIGTERM, worker.request_stop)
    worker.serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
