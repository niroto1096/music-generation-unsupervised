"""Tokenization for musical sequences. Provides time-step resolution."""

import numpy as np

PAD = 0
BOS = 1
EOS = 2
STEP_ADVANCE = 3
PITCH_OFFSET = 4
VOCAB_SIZE = 92


def tokenize_step(step: np.ndarray, pitch_min: int = 21) -> list[int]:
    """Convert a single quantized piano-roll step into pitch tokens."""
    active = np.where(step > 0)[0]
    return (active + PITCH_OFFSET).tolist()


def tokenize_roll(roll: np.ndarray, pitch_min: int = 21) -> list[int]:
    """Convert a piano-roll sequence into a time-aware token sequence.

    Every quantized time-step ends with STEP_ADVANCE (token 3).
    """
    tokens: list[int] = []
    for step in roll:
        tokens.extend(tokenize_step(step, pitch_min=pitch_min))
        tokens.append(STEP_ADVANCE)
    return tokens


def detokenize(tokens: list[int] | np.ndarray, max_steps: int = 256, pitch_min: int = 21) -> np.ndarray:
    """
    Convert a 1D token sequence to a piano roll matrix.
    0=PAD, 1=BOS, 2=EOS, 3=STEP_ADVANCE(REST), 4-91=Pitches
    
    If multiple pitches occur sequentially without a 3(STEP_ADVANCE) token,
    they are executed concurrently at the SAME time-step.
    """
    roll = np.zeros((max_steps, 88), dtype=np.float32)
    step = 0
    for t in tokens:
        if t == EOS:  # EOS
            break
        elif t == STEP_ADVANCE:
            step += 1
        elif PITCH_OFFSET <= t <= 91:
            if step < max_steps:
                roll[step, t - PITCH_OFFSET] = 1.0
        
        if step >= max_steps:
            break
            
    return roll
