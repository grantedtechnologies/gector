"""Check per-word mean-centered sense vectors."""

import numpy as np

from vector_utils import has_synonyms, load_vector_store, sense_entries


def word_senses(word, entries, matrix):
    # Collect vectored senses for one word.
    senses = []
    for entry in entries:
        row = entry.get("VectorRow")
        if row is None:
            continue
        senses.append(
            {
                "synset": entry["Synset"],
                "pos": entry.get("POS"),
                "synonyms": entry.get("Synonyms") or {},
                "vec": np.asarray(matrix[int(row)], dtype=float),
            }
        )
    return senses


def same_pos_pairs(senses):
    # All unique same-POS pairs with their cosine similarity.
    pairs = []
    for i in range(len(senses)):
        for j in range(i + 1, len(senses)):
            if senses[i]["pos"] != senses[j]["pos"]:
                continue
            sim = float(np.dot(senses[i]["vec"], senses[j]["vec"]))
            pairs.append((sim, senses[i]["synset"], senses[j]["synset"]))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return pairs


def closest_other(senses, index):
    # Nearest neighbor among other senses of the same word.
    best_sim = None
    best_name = None
    own = senses[index]
    for j, other in enumerate(senses):
        if j == index:
            continue
        sim = float(np.dot(own["vec"], other["vec"]))
        if best_sim is None or sim > best_sim:
            best_sim = sim
            best_name = other["synset"]
    return best_name, best_sim


def print_word_report(word, senses):
    print(f"\n=== {word} ({len(senses)} senses) ===")
    pairs = same_pos_pairs(senses)
    print("5 most similar same-POS pairs:")
    if not pairs:
        print("  (none)")
        return
    for sim, left, right in pairs[:5]:
        print(f"  {sim:.4f}  {left}  <->  {right}")


def print_swap_risk(table, matrix):
    print("\n=== SWAP RISK ===")
    any_printed = False
    for word, word_data in table.items():
        senses = word_senses(word, sense_entries(word_data), matrix)
        if len(senses) < 2:
            continue
        for i, sense in enumerate(senses):
            if not has_synonyms(sense["synonyms"]):
                continue
            other, sim = closest_other(senses, i)
            if other is None:
                continue
            any_printed = True
            print(
                f"  {word}: {sense['synset']} "
                f"(synonyms={sense['synonyms']}) "
                f"closest={other} sim={sim:.4f}"
            )
    if not any_printed:
        print("  (none)")


def main():
    table, matrix, _word_means = load_vector_store()

    for word, word_data in table.items():
        senses = word_senses(word, sense_entries(word_data), matrix)
        if not senses:
            continue
        print_word_report(word, senses)

    print_swap_risk(table, matrix)


if __name__ == "__main__":
    main()
