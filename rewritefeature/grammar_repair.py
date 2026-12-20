"""Grammar repair hook used by swap.py's gray-zone (provisional) swaps.

GECToR will plug in here later. The stub must return the sentence unchanged
so every gray-zone swap currently reverts at "identical after repair".
"""


def repair_grammar(sentence: str) -> str:
    # TODO: GECToR goes here. For now return the sentence unchanged.
    return sentence
