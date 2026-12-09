from .capped_pp import CappedPlusPlusInitializer
from .greedy_pp import GreedyPlusPlusInitializer


class CappedGreedyPlusPlusInitializer(CappedPlusPlusInitializer, GreedyPlusPlusInitializer):
    """Draw capped D² candidates and choose the one with the lowest full-data SSE."""

    def __init__(self, cap_factor=4.0, local_trials=None):
        CappedPlusPlusInitializer.__init__(self, cap_factor)
        GreedyPlusPlusInitializer.__init__(self, local_trials)
