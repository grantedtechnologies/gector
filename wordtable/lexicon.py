"""Which passage words count as "hard": shared by the runtime and the builder.

The runtime uses this to decide which words to read from Cosmos; the builder
uses it to decide which words to build. Both grade words with the same
reading_level frequency table, so a word's WordGrade means the same thing
on both sides.
"""

from nltk.corpus import wordnet  # noqa: F401  (re-exported for callers)

from reading_level.word_frequency import grade_for_word

# spaCy coarse POS -> WordNet POS letters we accept for that token.
POS_TO_WN = {
    "NOUN": ["n"],
    "VERB": ["v"],
    "ADJ": ["a", "s"],
    "ADV": ["r"],
}


def discover_missing_lemmas(passage, target_grade, synonym_table, nlp, freq_table):
    """Lemmas above target_grade that WordNet knows and synonym_table lacks.

    Pass {} as synonym_table to get every hard lemma in the passage.
    """
    missing = []
    seen = set()
    for token in nlp(passage):
        if token.pos_ not in POS_TO_WN or token.pos_ == "PROPN":
            continue
        lemma = token.lemma_.lower()
        if not lemma or lemma in seen or lemma in synonym_table:
            continue
        word_grade = grade_for_word(lemma, freq_table)
        if word_grade is None or word_grade <= target_grade:
            continue
        if not wordnet.synsets(lemma):
            continue
        seen.add(lemma)
        missing.append(lemma)
    return missing
