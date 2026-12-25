"""
Measure the size of each hidden layer of transformers, as Stanza reads them

Stanza builds its features from the hidden_states the transformer
returns: the POS tagger averages layers -4 to -2 by default, and the
depparse learns a weighting of the last 4.  Models with a LayerNorm
after each layer, such as BERT, RoBERTa, and DeBERTa, return hidden
states of about the same size in every layer.  Pre-LN models, such as
ModernBERT, return the raw residual stream, which can grow from layer
to layer and have a few very large dimensions.  An average of such
layers is dominated by the largest layer and its largest dimensions.

For each model, this prints a row per layer:

  norm:     the average L2 norm of a token's vector
  max:      the largest absolute value of any dimension, over all tokens
  top dim:  how much of a token's norm is in its largest dimension, on average
  outliers: how many dimensions are over 6 standard deviations from the
            mean in at least a quarter of the tokens

The layers Stanza uses by default are marked.

It also says whether the last hidden state is the same as the model's
last_hidden_state.  For a pre-LN model, last_hidden_state has the
final LayerNorm applied.  As of transformers 5.27.1, the last entry of
hidden_states is replaced with last_hidden_state, so it is normalized,
whereas transformers 4 returns the raw last layer there.  Running this
under both versions shows which models are affected.

Models are given as lang:name, and the test sentences are in that
language, for example:

  python3 -m stanza.utils.bert.check_hidden_states lv:AiLab-IMCS-UL/lv-roberta-base lv:AiLab-IMCS-UL/lv-mbert-large

A model without a language, or with a language which has no sentences
here, is given English sentences.
"""

import argparse

import torch
import transformers

from stanza.models.common.bert_embedding import load_bert

SENTENCES = {
    "en": [["London", "is", "the", "capital", "of", "England", "."],
           ["Yesterday", "we", "went", "to", "the", "store", "and", "bought", "bread", "."],
           ["This", "book", "is", "more", "interesting", "than", "the", "one", "I", "read", "last", "week", "."]],
    "lt": [["Vilnius", "yra", "Lietuvos", "sostinė", "."],
           ["Vakar", "mes", "nuėjome", "į", "parduotuvę", "ir", "nusipirkome", "duonos", "."],
           ["Ši", "knyga", "įdomesnė", "nei", "ta", ",", "kurią", "skaičiau", "praėjusią", "savaitę", "."]],
    "lv": [["Rīga", "ir", "Latvijas", "galvaspilsēta", "."],
           ["Vakar", "mēs", "gājām", "uz", "veikalu", "un", "nopirkām", "maizi", "."],
           ["Šī", "grāmata", "ir", "interesantāka", "nekā", "tā", ",", "ko", "lasīju", "pagājušajā", "nedēļā", "."]],
    "uk": [["Київ", "є", "столицею", "України", "."],
           ["Вчора", "ми", "ходили", "до", "магазину", "і", "купили", "хліб", "."],
           ["Ця", "книжка", "цікавіша", ",", "ніж", "та", ",", "яку", "я", "читав", "минулого", "тижня", "."]],
}

def parse_model(text):
    """
    Split lang:name into (lang, name), with English for a name without a language
    """
    lang, sep, name = text.partition(":")
    if sep and "/" not in lang:
        return lang, name
    return "en", text

def sentences_for(lang):
    """
    The test sentences for lang, or the English sentences for a language without any here
    """
    return SENTENCES.get(lang, SENTENCES["en"])

def word_piece_vectors(model, tokenizer, sentences):
    """
    The hidden states of the word pieces of each sentence, without the special tokens

    Returns one tensor per layer, and whether the last entry of
    hidden_states was the same as last_hidden_state for every sentence
    """
    layers = None
    last_is_output = True
    for words in sentences:
        tokenized = tokenizer([words], is_split_into_words=True, return_tensors="pt")
        keep = [idx for idx, word_id in enumerate(tokenized.word_ids(0)) if word_id is not None]
        with torch.no_grad():
            output = model(input_ids=tokenized["input_ids"], attention_mask=tokenized["attention_mask"], output_hidden_states=True)
        last_is_output = last_is_output and torch.equal(output.hidden_states[-1], output.last_hidden_state)
        states = [layer[0, keep] for layer in output.hidden_states]
        layers = states if layers is None else [torch.cat([x, y]) for x, y in zip(layers, states)]
    return layers, last_is_output

def describe_layer(vectors):
    """
    The average norm, largest value, average share of the largest dimension, and number of outlier dimensions
    """
    norms = vectors.norm(dim=1)
    top_share = (vectors.abs().max(dim=1).values / norms).mean()
    z = (vectors - vectors.mean()) / vectors.std()
    outliers = int(((z.abs() > 6).float().mean(dim=0) > 0.25).sum())
    return norms.mean().item(), vectors.abs().max().item(), top_share.item(), outliers

def used_by(idx, num_layers):
    """
    Which Stanza models use layer idx of num_layers hidden states by default
    """
    used = []
    if num_layers - 4 <= idx < num_layers - 1:
        used.append("POS")
    if idx >= num_layers - 4:
        used.append("depparse")
    return " ".join(used)

def report(model_name, model, tokenizer, sentences):
    """
    The lines describing one model
    """
    layers, last_is_output = word_piece_vectors(model, tokenizer, sentences)
    num_layers = len(layers)
    lines = ["%s: %s, %d hidden states" % (model_name, type(model).__name__, num_layers)]
    if last_is_output:
        lines.append("  hidden_states[-1] is last_hidden_state")
    else:
        lines.append("  hidden_states[-1] is NOT last_hidden_state")
    lines.append("  layer      norm        max  top dim  outliers  used by")
    for idx, vectors in enumerate(layers):
        norm, largest, top_share, outliers = describe_layer(vectors)
        lines.append("  %5d  %8.2f  %9.2f  %6.1f%%  %8d  %s" % (idx - num_layers, norm, largest, 100 * top_share, outliers, used_by(idx, num_layers)))
    return lines

def main():
    parser = argparse.ArgumentParser(description="Measure the size of each hidden layer of transformers, as Stanza reads them")
    parser.add_argument("models", nargs="+", help="Transformers to check, as lang:name or name")
    args = parser.parse_args()

    print("transformers %s" % transformers.__version__)
    print()
    for model_arg in args.models:
        lang, model_name = parse_model(model_arg)
        try:
            model, tokenizer = load_bert(model_name)
        except (OSError, ValueError, TypeError) as e:
            print("%s: could not load: %s" % (model_name, e))
            print()
            continue
        model.eval()
        if lang not in SENTENCES:
            print("%s: no %s sentences, using English" % (model_name, lang))
        print("\n".join(report(model_name, model, tokenizer, sentences_for(lang))))
        print()

if __name__ == "__main__":
    main()
