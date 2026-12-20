from flask import Flask, request, jsonify
from spacy.lang.en import English
from gector.gec_model import GecBERTModel
from detok import detokenize, split_chunks, tokenize_chunk
import os
model = GecBERTModel(
    vocab_path=os.path.join(os.path.dirname(__file__), "data", "output_vocabulary"),
    model_paths=[os.path.join(os.path.dirname(__file__), "model.pth")],
    weigths=None,
    max_len=50,
    min_len=3,
    lowercase_tokens=False,
    log=False,
    iterations=3,
    model_name='roberta',
    special_tokens_fix=1,
    is_ensemble=False,
    min_error_probability=0.0,
    confidence=0,
    del_confidence=0,
    resolve_cycles=False,
)
nlp = English()

app = Flask(__name__)
@app.route("/fix_grammar", methods=["POST"])
def grammar_fix():
    data = request.get_json()
    text = data["text"]
    # One chunk per sentence (cut after . ? !), remembering each token's
    # original trailing space so untouched text comes back exactly as sent.
    chunks = [tokenize_chunk(nlp, chunk) for chunk in split_chunks(text)]
    to_fix = [tokens for _lead, tokens, _spaces in chunks if tokens]
    corrected, _ = model.handle_batch(to_fix) if to_fix else ([], 0)
    fixed = iter(corrected)
    new_text = ""
    for lead, tokens, spaces in chunks:
        new_text += lead
        if tokens:
            new_text += detokenize(tokens, spaces, next(fixed))
    return jsonify({"corrected_text": new_text.strip()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))