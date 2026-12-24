"""
Check whether each transformer's tokenizer folds case or strips accents

Stanza passes words to the transformers with their original case
(except for rinna, whose model card asks for lowercased text), but a
HuggingFace tokenizer can still lowercase or strip accents on its own,
depending on do_lower_case, strip_accents, keep_accents, or its
normalizer.  For each model, this tokenizes test words as written,
lowercased, and with their combining marks removed, and lists the
words whose ids come out the same, which the tokenizer can't tell
apart.  Words with a piece the tokenizer doesn't know are listed
separately, since an unknown word gets the same ids either way.

Stripping the combining marks also removes the vowel signs and virama
of Indic scripts, so a tokenizer which strips accents, such as ALBERT
with keep_accents=False, shows up on those words as well.  Words
without case or marks are skipped for that check.

By default this checks every transformer in default_packages.TRANSFORMERS
and TRANSFORMER_NICKNAMES.  Model names given on the command line are
checked instead, for example:

  python3 -m stanza.utils.bert.check_transformer_case SZTAKI-HLT/hubert-base-cc ai4bharat/indic-bert

The output is a markdown table.  Folding is not always wrong: an
uncased model is trained on lowercased text, so it lowercases on
purpose.  Check the model card for anything unexpected.

The opposite problem is a model pretrained on lowercased text whose
tokenizer keeps the case, which Stanza has to lowercase for in
bert_embedding.LOWERCASE_MODELS.  The "known only lowercased" column
lists the words with an unknown piece as written, but none once
lowercased.  When even a plain ASCII word such as Budapest is there,
the vocabulary has no capitals at all, as in a model pretrained on
lowercased text.  A single foreign word, such as Ősszel in a Turkish
model, only means the vocabulary has that letter in lowercase but not
in uppercase.

Byte-level tokenizers, as in RoBERTa models, never have unknown pieces,
so this can't show whether they need lowercased input.  Check the
model card of an uncased byte-level model, such as
jkeruotis/LitBERTa-uncased.

compare_tokenization.py checks the other part of a new transformer,
whether it tokenizes the same way under different versions of
transformers.
"""

import json
import sys
import unicodedata

from stanza.models.common.bert_embedding import load_tokenizer
from stanza.resources.default_packages import TRANSFORMERS, TRANSFORMER_NICKNAMES

TEST_WORDS = ["Budapest", "ÉS", "Ősszel", "Naïve", "Αθήνα", "βασιλεῖς", "Москва", "Бойко", "Čeština", "Rīga",
              "नमस्ते", "सोहम्", "தமிழ்", "ಕನ್ನಡ"]

def strip_marks(word):
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn"))

def ids_by_word(tokenizer, words):
    return [tokenizer([[word]], is_split_into_words=True, add_special_tokens=False)["input_ids"][0] for word in words]

def unknown_ids(tokenizer):
    """
    The ids a tokenizer uses for unknown pieces

    This is usually just unk_token_id, but the model inside a fast
    tokenizer can send unknown pieces to a different id.  For example,
    almanach/camembert-base has the added token <unk> at id 4, while its
    Unigram model uses id 3.
    """
    ids = {tokenizer.unk_token_id}
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        model = json.loads(backend.to_str()).get("model", {})
        if model.get("unk_id") is not None:
            ids.add(model["unk_id"])
        if model.get("unk_token") is not None:
            ids.add(backend.token_to_id(model["unk_token"]))
    ids.discard(None)
    return ids

def unknown_words(tokenizer):
    """
    The test words with a piece the tokenizer doesn't know, which can't show whether it folds them
    """
    unknown = unknown_ids(tokenizer)
    return [word for word, ids in zip(TEST_WORDS, ids_by_word(tokenizer, TEST_WORDS)) if unknown.intersection(ids)]

def folded(tokenizer, change, unknown):
    """
    The test words which change under change, but which the tokenizer gives the same ids either way

    Words with unknown pieces are left out, as two unknown words also get the same ids
    """
    changed = [(word, change(word)) for word in TEST_WORDS if change(word) != word and word not in unknown]
    original = ids_by_word(tokenizer, [word for word, _ in changed])
    altered = ids_by_word(tokenizer, [other for _, other in changed])
    return [word for (word, _), x, y in zip(changed, original, altered) if x == y], len(changed)

def known_only_lowercased(tokenizer, unknown):
    """
    The test words with an unknown piece as written, but none once lowercased

    A tokenizer whose vocabulary has these words only in lowercase was
    built from lowercased text.  If it doesn't lowercase on its own,
    Stanza has to lowercase the text for it.
    """
    unknown_id_set = unknown_ids(tokenizer)
    candidates = [word for word in unknown if word.lower() != word]
    lowered = ids_by_word(tokenizer, [word.lower() for word in candidates])
    return [word for word, ids in zip(candidates, lowered) if not unknown_id_set.intersection(ids)]

def describe(words, total):
    if total == 0:
        return "n/a"
    if not words:
        return "no"
    if len(words) == total:
        return "**all %d**" % total
    return "%d of %d: %s" % (len(words), total, " ".join(words))

def main():
    if len(sys.argv) > 1:
        models = sys.argv[1:]
    else:
        models = sorted(set(TRANSFORMERS.values()) | set(TRANSFORMER_NICKNAMES.keys()))
    print("| model | folds case | strips marks | unknown words | known only lowercased | do_lower_case |")
    print("|---|---|---|---|---|---|")
    for model_name in models:
        try:
            tokenizer = load_tokenizer(model_name)
            unknown = unknown_words(tokenizer)
            case_words, case_total = folded(tokenizer, str.lower, unknown)
            mark_words, mark_total = folded(tokenizer, strip_marks, unknown)
            lowercase_only = known_only_lowercased(tokenizer, unknown)
            lower_flag = getattr(tokenizer, "do_lower_case", None)
            print("| %s | %s | %s | %s | %s | %s |" % (model_name, describe(case_words, case_total), describe(mark_words, mark_total),
                                                      " ".join(unknown) if unknown else "none",
                                                      "**%s**" % " ".join(lowercase_only) if lowercase_only else "none",
                                                      lower_flag))
        except Exception as e:
            print("| %s | error: %s | | | | |" % (model_name, str(e).splitlines()[0][:80] if str(e) else type(e).__name__))
        sys.stdout.flush()

if __name__ == "__main__":
    main()
