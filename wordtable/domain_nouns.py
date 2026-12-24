"""Domain nouns the rewriter should leave alone.

A science word like kelp or lobster is often the topic of the passage.
Swapping it would change what the text is about, and counting it as a
hard word makes the passage look more difficult than a teacher would.
"""

from reading_level.word_frequency import grade_for_word

# WordNet "lexicographer file" categories. Starting list, tune from logs.
DOMAIN_LEXNAMES = {
    "noun.animal", "noun.plant", "noun.food", "noun.body",
    "noun.substance", "noun.object", "noun.artifact", "noun.person",
}

# Manual extras. Any lemma here is protected even if WordNet disagrees.
PROTECTED_WORDS = set()

# (lemma, target_grade) -> (is_domain_noun, category or None)
_CACHE = {}

_NLP = None


def _nlp():
    """Load spaCy once. Needed when scoring plain text, not a token."""
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load("en_core_web_sm")
    return _NLP


def _has_easier_synonym(lemma, original_grade):
    """True if any noun sense has a simpler single-word synonym.

    physician -> doctor and infant -> baby should stay swappable, so those
    words are not treated as domain nouns.
    """
    from nltk.corpus import wordnet

    for synset in wordnet.synsets(lemma, pos=wordnet.NOUN):
        for name in synset.lemma_names():
            other = name.lower()
            if other == lemma or "_" in other:
                continue
            other_grade = grade_for_word(other)
            if other_grade is not None and other_grade < original_grade:
                return True
    return False


def _classify_lemma(lemma, target_grade):
    """WordNet + grade checks for a noun lemma. Cached by the caller."""
    from nltk.corpus import wordnet

    synsets = wordnet.synsets(lemma, pos=wordnet.NOUN)
    if not synsets:
        return False, None

    # First synset is WordNet's most common sense.
    lexname = synsets[0].lexname()
    if lexname not in DOMAIN_LEXNAMES:
        return False, None

    word_grade = grade_for_word(lemma)
    # Only protect words that are actually hard for this target.
    if word_grade is None or word_grade <= target_grade:
        return False, None

    if _has_easier_synonym(lemma, word_grade):
        return False, None

    # "noun.animal" -> "animal"
    category = lexname.split(".", 1)[-1]
    return True, category


def is_domain_noun(token, target_grade):
    """Return (True, category) when this token should not be swapped.

    All of these must hold for a WordNet domain noun:
      a) token.pos_ == "NOUN"
      b) the lemma's first noun synset is in DOMAIN_LEXNAMES
      c) the word is harder than the target grade
      d) no easier single-word synonym exists
    Manual PROTECTED_WORDS always return (True, "manual").
    """
    lemma = (getattr(token, "lemma_", None) or getattr(token, "text", "") or "").lower()
    if lemma in PROTECTED_WORDS:
        return True, "manual"

    if getattr(token, "pos_", None) != "NOUN":
        return False, None

    key = (lemma, target_grade)
    if key not in _CACHE:
        _CACHE[key] = _classify_lemma(lemma, target_grade)
    return _CACHE[key]


def protected_domain_nouns(text, target_grade, extra_protected=None):
    """Unique domain nouns in `text`, as [{"word", "lemma", "category"}, ...]."""
    extra = {w.lower() for w in (extra_protected or [])}
    found = []
    seen = set()
    for token in _nlp()(text or ""):
        lemma = token.lemma_.lower()
        if lemma in extra:
            ok, category = True, "manual"
        else:
            ok, category = is_domain_noun(token, target_grade)
        if not ok:
            continue
        key = (token.text.lower(), category)
        if key in seen:
            continue
        seen.add(key)
        found.append({"word": token.text, "lemma": lemma, "category": category})
    return found


def domain_noun_word_set(text, target_grade):
    """Lowercased surface forms to leave out of the adjusted frequency average."""
    return {item["word"].lower() for item in protected_domain_nouns(text, target_grade)}
