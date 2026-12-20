"""Turn GECToR's corrected tokens back into text without breaking the spacing.

GECToR works on token lists ("uncle", "’s", "house", ","). Joining them with
spaces gives "uncle ’s house ,". Instead, every token GECToR left alone keeps
the exact whitespace it had in the input; only tokens GECToR inserted or
replaced get spacing from simple punctuation rules.

Plain stdlib so it runs under endpoint.py's Python 3.7.
"""

import difflib

# Inserted tokens that hug the word before them: "word ," -> "word,".
ATTACH_LEFT = {",", ".", "!", "?", ";", ":", ")", "]", "}", "%", "”", "’"}
CLITICS = {"'s", "’s", "n't", "n’t", "'re", "’re", "'ve", "’ve", "'ll", "’ll", "'d", "’d", "'m", "’m"}
# Inserted tokens that hug the word after them: "( word" -> "(word".
ATTACH_RIGHT = {"(", "[", "{", "“", "‘", "$"}


def split_chunks(text):
    """Cut after every . ? ! so GECToR sees one sentence at a time.

    Concatenating the chunks gives back the exact input text.
    """
    chunks = []
    start = 0
    for i, ch in enumerate(text):
        if ch in ".?!":
            chunks.append(text[start:i + 1])
            start = i + 1
    if start < len(text):
        chunks.append(text[start:])
    return chunks


def tokenize_chunk(nlp, chunk):
    """Return (leading_whitespace, tokens, spaces_after) for one chunk."""
    body = chunk.lstrip()
    lead = chunk[: len(chunk) - len(body)]
    tokens, spaces = [], []
    for tok in nlp(body):
        if tok.is_space:
            # Extra whitespace (double spaces, newlines) belongs to the token before it.
            if spaces:
                spaces[-1] += tok.text + tok.whitespace_
            else:
                lead += tok.text + tok.whitespace_
            continue
        tokens.append(tok.text)
        spaces.append(tok.whitespace_)
    return lead, tokens, spaces


def detokenize(src_tokens, src_spaces, out_tokens):
    """Rebuild text for out_tokens, reusing the input's spacing where unchanged."""
    matcher = difflib.SequenceMatcher(a=src_tokens, b=out_tokens, autojunk=False)
    pieces = []  # [token, space_after, is_new]
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                pieces.append([out_tokens[j1 + k], src_spaces[i1 + k], False])
            continue
        new = out_tokens[j1:j2]
        for tok in new:
            pieces.append([tok, " ", True])
        if i2 > i1 and pieces:
            # A replaced/deleted span hands its trailing space to the last token kept.
            pieces[-1][1] = src_spaces[i2 - 1]

    for idx, piece in enumerate(pieces):
        tok, _space, is_new = piece
        if not is_new:
            continue
        if idx > 0 and (tok in ATTACH_LEFT or tok.lower() in CLITICS):
            # Move the gap to after the punctuation: "word ," -> "word, "
            prev = pieces[idx - 1]
            piece[1] = prev[1]
            prev[1] = ""
        if tok in ATTACH_RIGHT:
            piece[1] = ""
    return "".join(tok + space for tok, space, _new in pieces)
