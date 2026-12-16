"""This file Load noise phrases from noise_phrases.txt for use in fact extraction."""
import os

_BASE = os.path.dirname(__file__)
_PHRASES_PATH = os.path.join(_BASE, "noise_phrases.txt")


def load_noise_phrases(path: str = _PHRASES_PATH) -> list[str]:
    """This function returns the list of noise phrases from the loaded file, ignoring
    comments and blank lines."""
    phrases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            phrases.append(line)
    return phrases
