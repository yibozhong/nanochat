"""Fixed geometry and accounting for the packed FineWeb future-block task."""
from dataclasses import dataclass

HISTORY = 256
HORIZON = 128
WINDOW = HISTORY + HORIZON
WINDOWS_PER_ROW = 2049 // WINDOW
ROWS_PER_STEP = 16
EXAMPLES_PER_STEP = ROWS_PER_STEP * WINDOWS_PER_ROW
CORPUS_PER_STEP = EXAMPLES_PER_STEP * WINDOW
TARGETS_PER_STEP = EXAMPLES_PER_STEP * HORIZON
STEPS = (10**9 + CORPUS_PER_STEP - 1) // CORPUS_PER_STEP
OFFSET_GROUPS = ((1, 1), (2, 8), (9, 32), (33, 64), (65, 128))


@dataclass(frozen=True)
class FutureBertConfig:
    vocab_size: int = 32768
    width: int = 256
    heads: int = 4
    layers: int = 6
    ffn_width: int = 1024


def counts(step):
    return dict(tokens=step*CORPUS_PER_STEP, corpus_tokens=step*CORPUS_PER_STEP,
                history_tokens=step*EXAMPLES_PER_STEP*HISTORY, target_tokens=step*TARGETS_PER_STEP,
                examples=step*EXAMPLES_PER_STEP, next_packed_row=step*ROWS_PER_STEP)
