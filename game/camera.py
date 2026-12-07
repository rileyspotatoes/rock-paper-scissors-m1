"""Webcam capture and hand reading on background threads, so pygame can draw the frames.

Reading the webcam and reading hands from a frame run on separate threads, so
the game can show every camera frame even though hand reading is slower.
"""

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Job:
    read: Callable[[np.ndarray], object]  # turns a BGR frame into whatever the screen needs
    mirrored: bool


@dataclass(frozen=True)
class Snapshot:
    job: Job
    number: int  # counts frames that have been read, starting at 1
    frame: np.ndarray  # the exact BGR image that `result` was read from
    result: object
    captured_at: float


class HandCamera:
    def __init__(self):
        self.error: str | None = None
        self._job: Job | None = None  # None while no screen wants the webcam
        self._frame: tuple[Job, np.ndarray, float] | None = None
        self._latest: Snapshot | None = None
        self._fresh_frame = threading.Event()
        self._stopping = threading.Event()
        self._threads = [
            threading.Thread(target=self._run, args=(work,), daemon=True)
            for work in (self._capture, self._read_frames)
        ]

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stopping.set()
        for thread in self._threads:
            thread.join(timeout=3)

    def watch(self, read: Callable[[np.ndarray], object], mirrored: bool) -> None:
        """Start showing the webcam and running `read` on its frames. Replaces any earlier job."""
        self._job = Job(read, mirrored)

    def pause(self) -> None:
        self._job = None

    def frame(self) -> np.ndarray | None:
        """The newest webcam image (BGR) for the current job, or None if there is none yet."""
        held = self._frame
        return held[1] if held is not None and held[0] is self._job else None

    def latest(self) -> Snapshot | None:
        """The newest result for the current job, or None until a frame has been read."""
        snapshot = self._latest
        return snapshot if snapshot is not None and snapshot.job is self._job else None

    def _run(self, work) -> None:
        try:
            work()
        except Exception as error:
            self.error = self.error or str(error)
            self._stopping.set()  # one half failing stops the other

    def _capture(self) -> None:
        import cv2

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)

        try:
            if not cap.isOpened():
                raise RuntimeError("Could not open webcam.")

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            while not self._stopping.is_set():
                job = self._job
                if job is None:
                    time.sleep(0.05)
                    continue
                success, frame = cap.read()
                if not success:
                    raise RuntimeError("The webcam stopped sending frames.")
                captured_at = time.monotonic()
                self._frame = (job, cv2.flip(frame, 1) if job.mirrored else frame, captured_at)
                self._fresh_frame.set()
        finally:
            cap.release()

    def _read_frames(self) -> None:
        number = 0
        while not self._stopping.is_set():
            if not self._fresh_frame.wait(timeout=0.2):
                continue
            # Take the frame before clearing, so no frame is ever read twice.
            job, frame, captured_at = self._frame
            self._fresh_frame.clear()
            if job is not self._job:
                continue

            number += 1
            self._latest = Snapshot(job, number, frame, job.read(frame), captured_at)
