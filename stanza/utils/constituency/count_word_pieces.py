"""
Count how many transformer pieces each word of a constituency treebank is split into

The piece pooling method (--bert_pooling) only changes the vectors of
words with more than one piece, so the fraction of such words in a
treebank suggests how much the choice of pooling can matter there.

The words are the leaves of the trees, which is what the conparser
gives the transformer, and they are tokenized the same way the
generic extract_bert_embeddings path tokenizes them.  This includes
replacing words which the tokenizer turns into no pieces at all; those
are counted separately.

PhoBERT is tokenized the way extract_phobert_embeddings tokenizes it,
where a piece ending in @@ continues into the next piece.  The models
use the first piece of each word for PhoBERT, and piece pooling is not
implemented for it, but the counts still show how much pooling could
matter.  Sentences where the pieces do not split into the same number
of words as the sentence are skipped, with a warning.

  python3 -m stanza.utils.constituency.count_word_pieces data/constituency/*_train.mrg

Each file uses the default transformer for its language, as chosen by
the constituency training scripts, unless --bert_model is given.  The
language is the part of the filename before the first _, such as
zh-hans for zh-hans_ctb-51_train.mrg

The output is a markdown table.  --show N also lists the N most
frequent multi-piece words in each file, along with their pieces.
"""

import argparse
from collections import Counter
import os

import logging

from stanza.models.common.bert_embedding import fix_blank_tokens, load_tokenizer, tokenize_manual
from stanza.models.constituency import tree_reader
from stanza.resources.default_packages import TRANSFORMERS
from stanza.models.common.utils import bert_model_name

logger = logging.getLogger('stanza')

BATCH_SIZE = 1000

def is_phobert(model_name):
    return model_name.startswith("vinai/phobert")

def needs_other_extraction(model_name):
    """
    Models which extract_bert_embeddings handles with a model-specific path which this script does not count
    """
    return 'bart' in model_name or "xlnet" in model_name or "LLaMA" in model_name

def language_from_filename(filename):
    return os.path.split(filename)[1].split("_")[0]

def piece_counts(tokenizer, sentences):
    """
    Count the pieces for each word in each sentence

    Returns a list of lists of piece counts, along with the number of
    words which had no pieces and were replaced the way
    extract_base_embeddings replaces them
    """
    def count(sentences):
        tokenized = tokenizer(sentences, is_split_into_words=True)
        counts = []
        for idx, sentence in enumerate(sentences):
            sentence_counts = [0] * len(sentence)
            for word_id in tokenized.word_ids(batch_index=idx):
                if word_id is not None:
                    sentence_counts[word_id] += 1
            counts.append(sentence_counts)
        return counts

    counts = count(sentences)
    blank = sum(x == 0 for sentence_counts in counts for x in sentence_counts)
    if blank > 0:
        sentences = fix_blank_tokens(tokenizer, sentences)
        counts = count(sentences)
    return counts, blank

def phobert_piece_counts(model_name, tokenizer, sentences):
    """
    Count the pieces for each word in each sentence, as extract_phobert_embeddings splits them

    A word starts at the first piece and at each piece after one
    which does not end in @@.  Returns the counts, with None for any
    sentence whose pieces split into a different number of words
    """
    counts = []
    for sentence in sentences:
        pieces, _ = tokenize_manual(model_name, sentence, tokenizer)
        sentence_counts = []
        for idx, piece in enumerate(pieces):
            if idx == 0 or not pieces[idx-1].endswith("@@"):
                sentence_counts.append(0)
            sentence_counts[-1] += 1
        counts.append(sentence_counts if len(sentence_counts) == len(sentence) else None)
    return counts

def word_pieces(tokenizer, word, model_name=None):
    """
    The pieces of a single word, tokenized the same way as in a sentence
    """
    if model_name is not None and is_phobert(model_name):
        return tokenize_manual(model_name, [word], tokenizer)[0]
    input_ids = tokenizer([word], is_split_into_words=True, add_special_tokens=False).input_ids
    return tokenizer.convert_ids_to_tokens(input_ids)

def count_treebank(filename, tokenizer, model_name=None):
    trees = tree_reader.read_treebank(filename)
    sentences = [tree.leaf_labels() for tree in trees]

    histogram = Counter()
    multi_piece_words = Counter()
    blank = 0
    skipped = 0
    for start in range(0, len(sentences), BATCH_SIZE):
        batch = sentences[start:start+BATCH_SIZE]
        if model_name is not None and is_phobert(model_name):
            counts = phobert_piece_counts(model_name, tokenizer, batch)
        else:
            counts, batch_blank = piece_counts(tokenizer, batch)
            blank += batch_blank
        for sentence, sentence_counts in zip(batch, counts):
            if sentence_counts is None:
                skipped += 1
                continue
            histogram.update(sentence_counts)
            multi_piece_words.update(word for word, num_pieces in zip(sentence, sentence_counts) if num_pieces > 1)

    if skipped > 0:
        logger.warning("%s: skipped %d sentences whose pieces did not split into the same number of words", filename, skipped)

    return {
        'sentences': len(sentences) - skipped,
        'histogram': histogram,
        'multi_piece_words': multi_piece_words,
        'blank': blank,
    }

def format_row(name, model_name, result):
    histogram = result['histogram']
    words = sum(histogram.values())
    pieces = sum(num_pieces * count for num_pieces, count in histogram.items())
    def percent(count):
        return "%.1f" % (100.0 * count / words) if words > 0 else "-"
    multi = sum(count for num_pieces, count in histogram.items() if num_pieces > 1)
    four_plus = sum(count for num_pieces, count in histogram.items() if num_pieces >= 4)
    return "| %s | %s | %d | %d | %.3f | %s | %s | %s | %s | %d | %d |" % (
        name, model_name, result['sentences'], words,
        pieces / words if words > 0 else 0.0,
        percent(multi), percent(histogram[2]), percent(histogram[3]), percent(four_plus),
        max(histogram.keys(), default=0), result['blank'])

HEADER = ("| treebank | transformer | sentences | words | pieces/word | multi-piece % | 2 % | 3 % | 4+ % | most pieces | no pieces |\n"
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

def main(args=None):
    parser = argparse.ArgumentParser(description="Count the transformer pieces per word in constituency treebanks")
    parser.add_argument('filenames', nargs='+', help='Treebank files to read')
    parser.add_argument('--bert_model', type=bert_model_name, default=None, help='Transformer to use for every file.  Default is the transformer for the language of each file')
    parser.add_argument('--show', type=int, default=0, help='Show this many of the most frequent multi-piece words for each file')
    args = parser.parse_args(args=args)

    rows = []
    examples = []
    tokenizers = {}
    for filename in args.filenames:
        name = os.path.splitext(os.path.split(filename)[1])[0]
        model_name = args.bert_model
        if model_name is None:
            language = language_from_filename(filename)
            model_name = TRANSFORMERS.get(language)
            if model_name is None:
                rows.append("| %s | no default transformer for %s |" % (name, language))
                continue
        if needs_other_extraction(model_name):
            rows.append("| %s | %s | this script does not count pieces for this transformer |" % (name, model_name))
            continue
        if model_name not in tokenizers:
            tokenizers[model_name] = load_tokenizer(model_name)
        tokenizer = tokenizers[model_name]

        result = count_treebank(filename, tokenizer, model_name)
        rows.append(format_row(name, model_name, result))
        if args.show > 0:
            lines = ["%s: most frequent multi-piece words" % name]
            for word, count in result['multi_piece_words'].most_common(args.show):
                lines.append("  %6d  %s  %s" % (count, word, " ".join(word_pieces(tokenizer, word, model_name))))
            examples.append("\n".join(lines))

    print(HEADER)
    for row in rows:
        print(row)
    for example in examples:
        print()
        print(example)

if __name__ == '__main__':
    main()
