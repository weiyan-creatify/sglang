"""Keep full garbage collections out of a server process's startup.

A server process imports several thousand modules and then builds a model.
Both leave long-lived objects behind, more than a million after the imports
alone: classes, functions and their dicts. The cyclic collector starts a full
collection each time that population has grown by a quarter and walks all of
it again. While the scheduler's modules import that is about ten full
collections, 1.3 to 2 s of a 6.5 s import, which together free some 16,000
objects; a scheduler that restores CUDA graphs spends close to another second
in them.

During a pause only the young generations are collected, so cycles that die
young (an exception's frames, say, and whatever tensors they hold) are still
freed promptly. The pause ends by moving everything alive to the permanent
generation, which later collections do not walk: what the post-warmup
`freeze_gc` does anyway, only without the collection in front of it. A cycle
that became garbage after surviving the young generations is kept with it.

Standard library and `sglang.srt.environ` only, so the CLI can use it before
anything else is imported.
"""

import contextlib
import gc
from typing import Optional

# Generation 2 is collected once this many generation 1 collections have run.
_NO_FULL_COLLECTION = 1 << 30

# The generation 2 threshold a pause replaced, while one is in effect.
_replaced_threshold: Optional[int] = None


def pause_full_gc(freeze_now: bool = False) -> bool:
    """Stop full collections until `resume_full_gc`. Returns whether this call
    started the pause; False when one is in effect or the collector is off.

    `freeze_now` also freezes what is alive at the start, for a process whose
    imports are already done: the collections its startup asks for explicitly
    then walk only what the startup itself created.
    """
    global _replaced_threshold
    if _replaced_threshold is not None or not gc.isenabled():
        return False
    young, middle, old = gc.get_threshold()
    _replaced_threshold = old
    gc.set_threshold(young, middle, _NO_FULL_COLLECTION)
    if freeze_now:
        gc.freeze()
    return True


def full_gc_is_paused() -> bool:
    """Whether the process is inside a pause, that is, still starting up."""
    return _replaced_threshold is not None


def resume_full_gc() -> None:
    """End a pause: freeze what is alive and collect as before from here on."""
    global _replaced_threshold
    if _replaced_threshold is None:
        return
    replaced, _replaced_threshold = _replaced_threshold, None
    gc.freeze()
    young, middle, old = gc.get_threshold()
    if old == _NO_FULL_COLLECTION:  # else someone set thresholds meanwhile
        gc.set_threshold(young, middle, replaced)


@contextlib.contextmanager
def no_full_gc():
    """Pause full collections for a block of imports or other startup work.
    Inside another pause this does nothing; the outer one ends it."""
    started = pause_full_gc()
    try:
        yield
    finally:
        if started:
            resume_full_gc()
