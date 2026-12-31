"""Runs in the background, and what a page holds until the user opens another page, makes new data or starts a new run."""

import ctypes
import io
import sys
import threading
import time
import traceback
from contextvars import ContextVar
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import streamlit as st

JOB_KEY = "page_job"
PAGE_KEY = "page_open"
HELD_KEY = "page_held"
CLEANUP_KEY = "page_cleanup"
RESULT_SUFFIX = "_result"
STOP_SECONDS = 10
QUICK_SECONDS = 0.3

RESULT = ContextVar("result")


@dataclass
class Block:
    """One titled part of a result: kind is figure, table or image; reading says how to read it."""

    kind: str
    title: str
    content: object
    reading: str = ""


@dataclass
class Result:
    """What one run produced: headline numbers, figures, tables and images in order, the printed log, and models to keep."""

    metrics: dict = field(default_factory=dict)
    blocks: list = field(default_factory=list)
    kept: dict = field(default_factory=dict)
    log: io.StringIO = field(default_factory=io.StringIO)
    progress: tuple = ()
    error: str = ""

    @property
    def text(self) -> str:
        return self.log.getvalue()


@dataclass
class Job:
    """One run on its own thread."""

    key: str
    result: Result
    thread: threading.Thread
    started: float = field(default_factory=time.monotonic)

    @property
    def running(self) -> bool:
        return self.thread.is_alive()

    @property
    def seconds(self) -> int:
        return int(time.monotonic() - self.started)


class RunStopped(BaseException):
    """Raised inside a run's thread to end it."""


class RoutedOutput:
    """Standard output that sends what a run prints to that run's log."""

    def __init__(self, original):
        self.original = original

    def write(self, text: str) -> int:
        result = RESULT.get(None)
        return (result.log if result else self.original).write(text)

    def __getattr__(self, name: str):
        return getattr(self.original, name)


sys.stdout = RoutedOutput(getattr(sys.stdout, "original", sys.stdout))


# --------------- inside a run ---------------


def current() -> Result:
    """The result being collected by the run that calls this."""
    return RESULT.get()


def keep(values: dict) -> None:
    """Put values in the session once the run is done, such as a trained model the page goes on using."""
    current().kept.update(values)


def report(share: float, text: str = "") -> None:
    """Show how far the run is."""
    current().progress = (share, text)


def perform(result: Result, action, args: tuple, kwargs: dict) -> None:
    """Run action, collecting what it emits and prints."""
    RESULT.set(result)
    try:
        action(*args, **kwargs)
    except RunStopped:
        return
    except Exception:
        result.error = traceback.format_exc()
    finally:
        plt.close("all")


# --------------- what the page holds ---------------


def hold(values: dict) -> None:
    """Keep values in the session until the page is cleared."""
    st.session_state.update(values)
    st.session_state[HELD_KEY] = {*st.session_state.get(HELD_KEY, ()), *values}


def release(names) -> None:
    for name in names:
        st.session_state.pop(name, None)


def on_clear(cleanup) -> None:
    """Call cleanup when the page is cleared."""
    st.session_state[CLEANUP_KEY] = cleanup


def clear_page() -> None:
    """Stop the page's run and drop everything it holds."""
    stop_job()
    cleanup = st.session_state.pop(CLEANUP_KEY, None)
    if cleanup is not None:
        cleanup()
    release(st.session_state.pop(HELD_KEY, ()))


def enter_page(name: str) -> None:
    """Clear what another page held, or take in a finished run of this one. Call before drawing the page."""
    if st.session_state.get(PAGE_KEY, name) != name:
        clear_page()
    st.session_state[PAGE_KEY] = name
    collect_job()


# --------------- jobs ---------------


def page_job() -> Job | None:
    """The run started last, until its result is collected."""
    return st.session_state.get(JOB_KEY)


def start_job(key: str, action, *args, **kwargs) -> None:
    """Drop the last result of key and run action in the background; only one run per window goes on at a time."""
    stop_job()
    previous = st.session_state.get(key + RESULT_SUFFIX)
    release([key + RESULT_SUFFIX, *(previous.kept if previous else ())])
    result = Result()
    thread = threading.Thread(target=perform, args=(result, action, args, kwargs), daemon=True)
    st.session_state[JOB_KEY] = Job(key, result, thread)
    thread.start()
    thread.join(QUICK_SECONDS)


def stop_job() -> None:
    """End the run, if there is one, and forget it."""
    job = st.session_state.pop(JOB_KEY, None)
    if job is None or not job.running:
        return
    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(job.thread.ident), ctypes.py_object(RunStopped))
    job.thread.join(STOP_SECONDS)


def collect_job() -> None:
    """Move a finished run's result, and what it kept, into the session."""
    job = page_job()
    if job is None or job.running:
        return
    del st.session_state[JOB_KEY]
    hold({job.key + RESULT_SUFFIX: job.result, **job.result.kept})


@st.fragment(run_every=1)
def watch_job() -> None:
    """Progress of the run, refreshed on its own; the page is redrawn when the run is done."""
    job = page_job()
    if job is None or not job.running:
        st.rerun()
    if job.result.progress:
        share, text = job.result.progress
        st.progress(min(share, 1.0), text=text)
    st.caption(f":material/hourglass_top: Running for {job.seconds} s. Model, Code and the settings can be used meanwhile.")
