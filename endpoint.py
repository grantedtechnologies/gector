from flask import Flask, request, jsonify
from spacy.lang.en import English
from gector.gec_model import GecBERTModel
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
    start = 0
    tokens = []
    for i in range(len(text)):
        if text[i] == '.':
            tokens.append([tok.text for tok in nlp(text[start:i+1])])
            start = i+1
    if start < len(text) and text[start:].strip():
        tokens.append([tok.text for tok in nlp(text[start:])])
    corrected, _ = model.handle_batch(tokens)
    new_sentence = ""
    for sent in corrected:
        for token in sent:
            new_sentence += token + " "
        new_sentence = new_sentence.strip().replace(" , ", ",")
        new_sentence = new_sentence.strip().replace(" . ", ".")
        new_sentence = new_sentence.strip().replace(" ? ", "?")
        new_sentence = new_sentence.strip().replace(" ! ", "!")
        new_sentence = new_sentence.strip().replace(" : ", ":")
        new_sentence = new_sentence.strip().replace(" ; ", ";")
        new_sentence = new_sentence.strip().replace(" ( ", "(")
        new_sentence = new_sentence.strip().replace(" ) ", ")")
        new_sentence = new_sentence.strip().replace(" [ ", "[")
        new_sentence = new_sentence.strip().replace(" ] ", "]")
        new_sentence = new_sentence.strip().replace(" { ", "{")
        new_sentence = new_sentence.strip().replace(" } ", "}")
        new_sentence = new_sentence.strip().replace(" < ", "<")
        new_sentence = new_sentence.strip().replace(" > ", ">")
        new_sentence = new_sentence.strip().replace(" \n ", "\n")
        new_sentence = new_sentence.strip().replace(" \t ", "\t")
    return jsonify({"corrected_text": new_sentence.strip()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))