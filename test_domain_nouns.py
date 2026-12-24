"""Small checks for domain-noun protection and the adjusted score."""

from pathlib import Path
from types import SimpleNamespace

from granted_shared.domain_nouns import is_domain_noun, protected_domain_nouns
from reading_level.score import (
    GRADE_CEILING,
    GRADE_FLOOR,
    estimate_grade,
    estimate_grade_adjusted,
    lexile_to_grade,
    predict_lexile,
)
from reading_level.sentences import mean_sentence_length, split_sentences
from reading_level.word_frequency import mean_log_freq, tokenize_words

HERE = Path(__file__).resolve().parent
IDEALTEXT = HERE / "rewritefeature" / "idealtext.txt"


def _token(word, pos="NOUN"):
    return SimpleNamespace(text=word, lemma_=word, pos_=pos)


def test_protected_science_nouns_at_grade_4():
    for word in ("kelp", "urchin", "lobster", "seaweed"):
        ok, category = is_domain_noun(_token(word), 4)
        assert ok, word
        assert category


def test_physician_and_infant_stay_swappable():
    # Easier synonyms exist (doctor, baby), so these are not domain nouns.
    assert is_domain_noun(_token("physician"), 4) == (False, None)
    assert is_domain_noun(_token("infant"), 4) == (False, None)


def test_chair_not_protected_when_already_easy():
    # chair is grade 5, so it is not harder than target grade 6.
    assert is_domain_noun(_token("chair"), 6) == (False, None)


def test_raw_score_unchanged_on_idealtext():
    text = IDEALTEXT.read_text(encoding="utf-8").strip()
    score = estimate_grade(text)
    # Recompute the original formula with no domain-noun exclusion.
    tokens = tokenize_words(text)
    mean_lf = mean_log_freq(tokens)
    mean_sl = mean_sentence_length(text)
    predicted = predict_lexile(mean_lf, mean_sl)
    grade = max(GRADE_FLOOR, min(GRADE_CEILING, lexile_to_grade(predicted)))
    assert score.estimated_grade == round(grade, 2)
    assert score.estimated_grade == 9.05
    assert score.word_count == len(tokens)
    assert score.sentence_count == len(split_sentences(text))


def test_adjusted_score_not_above_raw_on_kelp_passage():
    # spaCy must tag these as NOUN; "purple urchin" is tagged ADJ.
    text = "The kelp and the urchin live near the lobster and the seaweed."
    raw = estimate_grade(text)
    adjusted = estimate_grade_adjusted(text, 4)
    protected = {item["lemma"] for item in protected_domain_nouns(text, 4)}
    assert {"kelp", "urchin", "lobster", "seaweed"} <= protected
    assert adjusted.estimated_grade <= raw.estimated_grade
    # Sentence length still counts every word, including domain nouns.
    assert adjusted.word_count == raw.word_count
    assert adjusted.mean_sentence_length == raw.mean_sentence_length
