"""
Prepares train, dev, test for a treebank

For example, do
  python -m stanza.utils.datasets.prepare_tokenizer_treebank TREEBANK
such as
  python -m stanza.utils.datasets.prepare_tokenizer_treebank UD_English-EWT

and it will prepare each of train, dev, test

There are macros for preparing all of the UD treebanks at once:
  python -m stanza.utils.datasets.prepare_tokenizer_treebank ud_all
  python -m stanza.utils.datasets.prepare_tokenizer_treebank all_ud
Both are present because I kept forgetting which was the correct one

There are a few special case handlings of treebanks in this file:
  - all Vietnamese treebanks have special post-processing to handle
    some of the difficult spacing issues in Vietnamese text
  - treebanks with train and test but no dev split have the
    train data randomly split into two pieces
  - however, instead of splitting very tiny treebanks, we skip those
"""

import argparse
import copy
import glob
import io
import os
import random
import re
import sys
import tempfile
import zipfile

from collections import Counter
from contextlib import contextmanager

from stanza.models.common.constant import treebank_to_short_name
from stanza.models.common.short_name_to_treebank import canonical_treebank_name
from stanza.resources.default_packages import default_treebanks
import stanza.utils.datasets.common as common
from stanza.utils.datasets.common import read_sentences_from_conllu, write_sentences_to_conllu, write_sentences_to_file, INT_RE, MWT_RE, MWT_OR_COPY_RE
from stanza.utils.datasets.dutch import merge_colon_sentences, relabel_mood
from stanza.utils.datasets.indic.bho_bis_mapping import XPOS_TO_BIS
import stanza.utils.datasets.indic.convert_iit_bhojpuri_pos as convert_iit_bhojpuri_pos
import stanza.utils.datasets.tokenization.convert_ml_cochin as convert_ml_cochin
import stanza.utils.datasets.tokenization.convert_my_alt as convert_my_alt
import stanza.utils.datasets.tokenization.convert_vi_vlsp as convert_vi_vlsp
import stanza.utils.datasets.tokenization.convert_th_best as convert_th_best
import stanza.utils.datasets.tokenization.convert_th_lst20 as convert_th_lst20
import stanza.utils.datasets.tokenization.convert_th_orchid as convert_th_orchid

def copy_conllu_file(tokenizer_dir, tokenizer_file, dest_dir, dest_file, short_name):
    original = f"{tokenizer_dir}/{short_name}.{tokenizer_file}.conllu"
    copied = f"{dest_dir}/{short_name}.{dest_file}.conllu"

    print("Copying from %s to %s" % (original, copied))
    # do this instead of shutil.copyfile in case there are manipulations needed
    # for example, we might need to add fake dependencies (TODO: still needed?)
    sents = read_sentences_from_conllu(original)
    write_sentences_to_conllu(copied, sents)

def copy_conllu_treebank(treebank, model_type, paths, dest_dir, args, postprocess=None, augment=None):
    """
    This utility method copies only the conllu files to the given destination directory.

    Both POS, lemma, and depparse annotators need this.
    """
    os.makedirs(dest_dir, exist_ok=True)

    short_name = treebank_to_short_name(treebank)
    short_language = short_name.split("_")[0]

    with tempfile.TemporaryDirectory() as tokenizer_dir:
        paths = dict(paths)
        paths["TOKENIZE_DATA_DIR"] = tokenizer_dir

        # first we process the tokenization data
        args = copy.deepcopy(args)
        if augment is None:
            args.augment = args.augment
        else:
            args.augment = augment
        args.prepare_labels = False
        success = process_treebank(treebank, model_type, paths, args)
        if not success:
            return False

        os.makedirs(dest_dir, exist_ok=True)

        if postprocess is None:
            postprocess = copy_conllu_file

        # now we copy the processed conllu data files
        postprocess(tokenizer_dir, "train.gold", dest_dir, "train.in", short_name)
        postprocess(tokenizer_dir, "dev.gold", dest_dir, "dev.in", short_name)
        postprocess(tokenizer_dir, "test.gold", dest_dir, "test.in", short_name)

def get_text_from_sent(sent):
    # extract the #text line from the sentence, if it exists
    for line in sent:
        if line.startswith("# text"):
            text = line.split("=", maxsplit=1)[1]
            return text
    return None

def split_conllu_file(treebank, input_conllu, train_output_conllu, dev_output_conllu, test_output_conllu, xv_ratio):
    # set the seed for each data file so that the results are the same
    # regardless of how many treebanks are processed at once
    random.seed(1234)

    # read and shuffle conllu data
    sents = read_sentences_from_conllu(input_conllu)

    # BHO in particular has an issue where 1/4 of the treebank is actually just duplicates
    # so here we drop those duplicates so that the models aren't just memorizing sentences
    known_text = set()
    new_sents = []
    for sent in sents:
        text = get_text_from_sent(sent)
        assert text
        if text not in known_text:
            new_sents.append(sent)
            known_text.add(text)

    print("Train/dev/test split not present.  Randomly splitting file from %s to %s, %s, %s" % (input_conllu, train_output_conllu, dev_output_conllu, test_output_conllu))
    print("Found %d unique sentences out of %d in %s" % (len(new_sents), len(sents), input_conllu))
    sents = new_sents
    random.shuffle(sents)

    n_dev = int(len(sents) * xv_ratio)
    assert n_dev >= 1, "Dev sentence number less than one."
    n_test = int(len(sents) * xv_ratio)
    assert n_test >= 1, "Test sentence number less than one."
    n_train = len(sents) - n_dev - n_test

    # split conllu data
    dev_sents = sents[:n_dev]
    test_sents = sents[n_dev:n_dev+n_test]
    train_sents = sents[n_dev+n_test:]
    print(f"{len(sents)} total sentences found: {n_train} in train, {n_dev} in dev, {n_test} in test")

    # write conllu
    write_sentences_to_conllu(train_output_conllu, train_sents)
    write_sentences_to_conllu(dev_output_conllu, dev_sents)
    write_sentences_to_conllu(test_output_conllu, test_sents)

    return True

def split_train_file(treebank, train_input_conllu, train_output_conllu, dev_output_conllu, xv_ratio):
    # set the seed for each data file so that the results are the same
    # regardless of how many treebanks are processed at once
    random.seed(1234)

    # read and shuffle conllu data
    sents = read_sentences_from_conllu(train_input_conllu)
    random.shuffle(sents)
    n_dev = int(len(sents) * xv_ratio)
    assert n_dev >= 1, "Dev sentence number less than one."
    n_train = len(sents) - n_dev

    # split conllu data
    dev_sents = sents[:n_dev]
    train_sents = sents[n_dev:]
    print("Train/dev split not present.  Randomly splitting train file from %s to %s and %s" % (train_input_conllu, train_output_conllu, dev_output_conllu))
    print(f"{len(sents)} total sentences found: {n_train} in train, {n_dev} in dev")

    # write conllu
    write_sentences_to_conllu(train_output_conllu, train_sents)
    write_sentences_to_conllu(dev_output_conllu, dev_sents)

    return True


def has_space_after_no(piece):
    if not piece or piece == "_":
        return False
    if piece == "SpaceAfter=No":
        return True
    tags = piece.split("|")
    return any(t == "SpaceAfter=No" for t in tags)


def remove_space_after_no(piece, fail_if_missing=True):
    """
    Removes a SpaceAfter=No annotation from a single piece of a single word.
    In other words, given a list of conll lines, first call split("\t"), then call this on the -1 column
    """
    # |SpaceAfter is in UD_Romanian-Nonstandard... seems fitting
    if piece == "SpaceAfter=No" or piece == "|SpaceAfter=No":
        piece = "_"
    elif piece.startswith("SpaceAfter=No|"):
        piece = piece.replace("SpaceAfter=No|", "")
    elif piece.find("|SpaceAfter=No") > 0:
        piece = piece.replace("|SpaceAfter=No", "")
    elif fail_if_missing:
        raise ValueError("Could not find SpaceAfter=No in the given notes field")
    return piece

def add_space_after_no(piece, fail_if_found=True):
    if piece == '_':
        return "SpaceAfter=No"
    else:
        if fail_if_found:
            if has_space_after_no(piece):
                raise ValueError("Given notes field already contained SpaceAfter=No")
        return piece + "|SpaceAfter=No"


def augment_telugu(sents):
    """
    Add a few sentences with modified punctuation to Telugu_MTG

    The Telugu-MTG dataset has punctuation separated from the text in
    almost all cases, which makes the tokenizer not learn how to
    process that correctly.

    All of the Telugu sentences end with their sentence final
    punctuation being separated.  Furthermore, all commas are
    separated.  We change that on some subset of the sentences to
    make the tools more generalizable on wild text.
    """
    new_sents = []
    for sentence in sents:
        if not sentence[1].startswith("# text"):
            raise ValueError("Expected the second line of %s to start with # text" % sentence[0])
        if not sentence[2].startswith("# translit"):
            raise ValueError("Expected the second line of %s to start with # translit" % sentence[0])
        if sentence[1].endswith(". . .") or sentence[1][-1] not in ('.', '?', '!'):
            continue
        if sentence[1][-1] in ('.', '?', '!') and sentence[1][-2] != ' ' and sentence[1][-3:] != ' ..' and sentence[1][-4:] != ' ...':
            raise ValueError("Sentence %s does not end with space-punctuation, which is against our assumptions for the te_mtg treebank.  Please check the augment method to see if it is still needed" % sentence[0])
        if random.random() < 0.1:
            new_sentence = list(sentence)
            new_sentence[1] = new_sentence[1][:-2] + new_sentence[1][-1]
            new_sentence[2] = new_sentence[2][:-2] + new_sentence[2][-1]
            new_sentence[-2] = new_sentence[-2] + "|SpaceAfter=No"
            new_sents.append(new_sentence)
        if sentence[1].find(",") > 1 and random.random() < 0.1:
            new_sentence = list(sentence)
            index = sentence[1].find(",")
            new_sentence[1] = sentence[1][:index-1] + sentence[1][index:]
            index = sentence[1].find(",")
            new_sentence[2] = sentence[2][:index-1] + sentence[2][index:]
            for idx, word in enumerate(new_sentence):
                if idx < 4:
                    # skip sent_id, text, transliteration, and the first word
                    continue
                if word.split("\t")[1] == ',':
                    new_sentence[idx-1] = new_sentence[idx-1] + "|SpaceAfter=No"
                    break
            new_sents.append(new_sentence)
    return sents + new_sents

def augment_apos(sents):

    """
    If there are no instances of ’ in the dataset, but there are instances of ',
    we replace some fraction of ' with ’ so that the tokenizer will recognize it.

    # TODO: we could do it the other way around as well
    """
    has_unicode_apos = False
    has_ascii_apos = False
    for sent_idx, sent in enumerate(sents):
        if len(sent) == 0:
            raise AssertionError("Got a blank sentence in position %d!" % sent_idx)
        for line in sent:
            if line.startswith("# text"):
                if line.find("'") >= 0:
                    has_ascii_apos = True
                if line.find("’") >= 0:
                    has_unicode_apos = True
                break
        else:
            raise ValueError("Cannot find '# text' in sentences %d.  First line: %s" % (sent_idx, sent[0]))

    if has_unicode_apos or not has_ascii_apos:
        return sents

    new_sents = []
    for sent in sents:
        if random.random() > 0.05:
            new_sents.append(sent)
            continue
        new_sent = []
        for line in sent:
            if line.startswith("# text"):
                new_sent.append(line.replace("'", "’"))
            elif line.startswith("#"):
                new_sent.append(line)
            else:
                pieces = line.split("\t")
                pieces[1] = pieces[1].replace("'", "’")
                new_sent.append("\t".join(pieces))
        new_sents.append(new_sent)

    return new_sents

def augment_ellipses(sents):
    """
    Replaces a fraction of '...' with '…'
    """
    has_ellipses = False
    has_unicode_ellipses = False
    for sent in sents:
        for line in sent:
            if line.startswith("#"):
                continue
            pieces = line.split("\t")
            if pieces[1] == '...':
                has_ellipses = True
            elif pieces[1] == '…':
                has_unicode_ellipses = True

    if has_unicode_ellipses or not has_ellipses:
        return sents

    new_sents = []

    num_updated = 0
    for sent in sents:
        if random.random() > 0.1:
            new_sents.append(sent)
            continue
        found = False
        new_sent = []
        for line in sent:
            if line.startswith("#"):
                new_sent.append(line)
            else:
                pieces = line.split("\t")
                if pieces[1] == '...':
                    pieces[1] = '…'
                    found = True
                new_sent.append("\t".join(pieces))
        new_sents.append(new_sent)
        if found:
            num_updated = num_updated + 1

    print("Changed %d sentences to use fancy unicode ellipses" % num_updated)
    return new_sents

# https://en.wikipedia.org/wiki/Quotation_mark
QUOTES = ['"', '“', '”', '«', '»', '「', '」', '《', '》', '„', '″']
QUOTES_RE = re.compile("(.?)[" + "".join(QUOTES) + "](.+)[" + "".join(QUOTES) + "](.?)")
# Danish does '«' the other way around from most European languages
START_QUOTES = ['"', '“', '”', '«', '»', '「', '《', '„', '„', '″']
END_QUOTES   = ['"', '“', '”', '»', '«', '」', '》', '”', '“', '″']

def augment_quotes(sents, ratio=0.15):
    """
    Go through the sentences and replace a fraction of sentences with alternate quotes

    TODO: for certain languages we may want to make some language-specific changes
      eg Danish, don't add «...»
    """
    assert len(START_QUOTES) == len(END_QUOTES)

    counts = Counter()
    new_sents = []
    for sent in sents:
        if random.random() > ratio:
            new_sents.append(sent)
            continue

        # count if there are exactly 2 quotes in this sentence
        # this is for convenience - otherwise we need to figure out which pairs go together
        count_quotes = sum(1 for x in sent
                           if (not x.startswith("#") and
                               x.split("\t")[1] in QUOTES))
        if count_quotes != 2:
            new_sents.append(sent)
            continue

        # choose a pair of quotes from the candidates
        quote_idx = random.choice(range(len(START_QUOTES)))
        start_quote = START_QUOTES[quote_idx]
        end_quote = END_QUOTES[quote_idx]
        counts[start_quote + end_quote] = counts[start_quote + end_quote] + 1

        new_sent = []
        saw_start = False
        for line in sent:
            if line.startswith("#"):
                new_sent.append(line)
                continue
            pieces = line.split("\t")
            if pieces[1] in QUOTES:
                if saw_start:
                    # Note that we don't change the lemma.  Presumably it's
                    # set to the correct lemma for a quote for this treebank
                    pieces[1] = end_quote
                else:
                    pieces[1] = start_quote
                    saw_start = True
                new_sent.append("\t".join(pieces))
            else:
                new_sent.append(line)

        for text_idx, text_line in enumerate(new_sent):
            # look for the line that starts with "# text".
            # keep going until we find it, or silently ignore it
            # if the dataset isn't in that format
            if text_line.startswith("# text"):
                replacement = "\\1%s\\2%s\\3" % (start_quote, end_quote)
                new_text_line = QUOTES_RE.sub(replacement, text_line)
                new_sent[text_idx] = new_text_line

        new_sents.append(new_sent)

    # we go through this to make it simpler to execute on Windows
    # rather than nagging the user to set utf-8
    out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", write_through=True)
    print("Augmented {} quotes: {}".format(sum(counts.values()), counts), file=out)
    out.detach()
    return new_sents

def find_text_idx(sentence):
    """
    Return the index of the # text line or -1
    """
    for idx, line in enumerate(sentence):
        if line.startswith("# text"):
            return idx
    return -1

DIGIT_RE = re.compile("[0-9]")

def change_indices(line, delta):
    """
    Adjust all indices in the given sentence by delta.  Useful when removing a word, for example
    """
    if line.startswith("#"):
        return line

    pieces = line.split("\t")
    if MWT_RE.match(pieces[0]):
        indices = pieces[0].split("-")
        pieces[0] = "%d-%d" % (int(indices[0]) + delta, int(indices[1]) + delta)
        line = "\t".join(pieces)
        return line

    if MWT_OR_COPY_RE.match(pieces[0]):
        index_pieces = pieces[0].split(".", maxsplit=1)
        pieces[0] = "%d.%s" % (int(index_pieces[0]) + delta, index_pieces[1])
    elif not INT_RE.match(pieces[0]):
        raise NotImplementedError("Unknown index type: %s" % pieces[0])
    else:
        pieces[0] = str(int(pieces[0]) + delta)
    if pieces[6] != '_':
        # copy nodes don't have basic dependencies in the es_ancora treebank
        dep = int(pieces[6])
        if dep != 0:
            pieces[6] = str(int(dep) + delta)
    if pieces[8] != '_':
        dep_pieces = pieces[8].split(":", maxsplit=1)
        if DIGIT_RE.search(dep_pieces[1]):
            raise NotImplementedError("Need to handle multiple additional deps:\n%s" % line)
        if int(dep_pieces[0]) != 0:
            pieces[8] = str(int(dep_pieces[0]) + delta) + ":" + dep_pieces[1]
    line = "\t".join(pieces)
    return line


def augment_brackets(sents, ratio=0.1):
    """
    If there are no sentences with [], transform some () into []
    """
    new_sents = []
    for sent in sents:
        text_idx = find_text_idx(sent)
        text_line = sent[text_idx]
        if text_line.count("[") > 0 or text_line.count("]") > 0:
            # found a square bracket, so, never mind
            return sents

    for sent in sents:
        if random.random() > ratio:
            continue

        text_idx = find_text_idx(sent)
        text_line = sent[text_idx]
        if text_line.count("(") == 0 and text_line.count(")") == 0:
            continue

        text_line = text_line.replace("(", "[").replace(")", "]")
        new_sent = list(sent)
        new_sent[text_idx] = text_line
        for idx, line in enumerate(new_sent):
            if line.startswith("#"):
                continue
            pieces = line.split("\t")
            if pieces[1] == '(':
                pieces[1] = '['
            elif pieces[1] == ')':
                pieces[1] = ']'
            new_sent[idx] = "\t".join(pieces)
        new_sents.append(new_sent)

    if len(new_sents) > 0:
        print("Added %d sentences with parens replaced with square brackets" % len(new_sents))

    return sents + new_sents


def augment_punct(sents):
    """
    If there are no instances of ’ in the dataset, but there are instances of ',
    we replace some fraction of ' with ’ so that the tokenizer will recognize it.

    Also augments with ... / …
    """
    new_sents = augment_apos(sents)
    new_sents = augment_quotes(new_sents)
    new_sents = augment_ellipses(new_sents)
    new_sents = augment_brackets(new_sents)

    return new_sents

def remove_accents_from_words(sents):
    new_sents = []
    for sent in sents:
        new_sent = []
        for line in sent:
            if line.startswith("#"):
                new_sent.append(line)
            else:
                pieces = line.split("\t")
                pieces[1] = common.strip_accents(pieces[1])
                new_sent.append("\t".join(pieces))
        new_sents.append(new_sent)
    return new_sents

def augment_accents(sents):
    return sents + remove_accents_from_words(sents)

def write_augmented_dataset(input_conllu, output_conllu, augment_function):
    # set the seed for each data file so that the results are the same
    # regardless of how many treebanks are processed at once
    random.seed(1234)

    # read and shuffle conllu data
    sents = read_sentences_from_conllu(input_conllu)

    # the actual meat of the function - produce new sentences
    new_sents = augment_function(sents)

    write_sentences_to_conllu(output_conllu, new_sents)

def build_combined_italian_dataset(paths, model_type, dataset, args, context):
    udbase_dir = paths["UDBASE"]
    if dataset == 'train':
        # could maybe add ParTUT, but that dataset has a slightly different xpos set
        # (no DE or I)
        # and I didn't feel like sorting through the differences
        # TODO: for that dataset, can try adding it without the xpos or feats on ParTUT
        treebanks = [
            "UD_Italian-ISDT",
            "UD_Italian-VIT",
        ]
        if model_type is not common.ModelType.TOKENIZER:
            treebanks.extend([
                "UD_Italian-TWITTIRO",
                "UD_Italian-PoSTWITA"
            ])
        print("Building {} dataset out of {}".format(model_type, " ".join(treebanks)))
        sents = []
        for treebank in treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
            sents.extend(read_sentences_from_conllu(conllu_file))
    else:
        istd_conllu = common.find_treebank_dataset_file("UD_Italian-ISDT", udbase_dir, dataset, "conllu")
        sents = read_sentences_from_conllu(istd_conllu)

    return sents

def check_gum_ready(udbase_dir):
    gum_conllu = common.find_treebank_dataset_file("UD_English-GUMReddit", udbase_dir, "train", "conllu")
    if common.mostly_underscores(gum_conllu):
        raise ValueError("Cannot process UD_English-GUMReddit in its current form.  There should be a download script available in the directory which will help integrate the missing proprietary values.  Please run that script to update the data, then try again.")

def build_combined_english_dataset(paths, model_type, dataset, args, context):
    """
    en_combined is currently EWT, GUM, PUD, Pronouns, and handparsed
    """
    udbase_dir = paths["UDBASE_GIT"]
    check_gum_ready(udbase_dir)

    if dataset == 'train':
        # TODO: include more UD treebanks, possibly with xpos removed
        #  UD_English-ParTUT - xpos are different
        # also include "external" treebanks such as PTB
        # NOTE: in order to get the best results, make sure each of these treebanks have the latest edits applied
        train_treebanks = ["UD_English-EWT", "UD_English-GUM", "UD_English-GUMReddit"]
        test_treebanks = ["UD_English-PUD", "UD_English-Pronouns"]
        other_treebanks = ["UD_English-ParTUT", "UD_English-LinES"]
        docs = []
        for treebank in train_treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, "train", "conllu", fail=True)
            new_sents = read_sentences_from_conllu(conllu_file)
            print("Read %d sentences from %s" % (len(new_sents), conllu_file))
            docs.append(new_sents)
        for treebank in test_treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, "test", "conllu", fail=True)
            new_sents = read_sentences_from_conllu(conllu_file)
            print("Read %d sentences from %s" % (len(new_sents), conllu_file))
            docs.append(new_sents)

        sents = [sent for doc in docs for sent in doc]
        if model_type != common.ModelType.POS:
            return sents
        if not args.english_additional:
            return sents

        docs = {"ptb_xpos": sents}
        for treebank in other_treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, "test", "conllu", fail=True)
            short_name = treebank_to_short_name(treebank)
            short_name = short_name.split("_")[1]
            new_sents = read_sentences_from_conllu(conllu_file)
            print("Read %d sentences from %s" % (len(new_sents), conllu_file))
            xpos_short_name = "xpos_%s" % short_name
            new_sents = xpos_to_misc(new_sents, xpos_short_name)
            print("  Converted xpos to misc column %s" % xpos_short_name)
            docs[short_name] = new_sents
        return docs
    else:
        ewt_conllu = common.find_treebank_dataset_file("UD_English-EWT", udbase_dir, dataset, "conllu")
        sents = read_sentences_from_conllu(ewt_conllu)

    return sents

def add_english_sentence_final_punctuation(handparsed_sentences):
    """
    Add a period to the end of a sentence with no punct at the end.

    The next-to-last word has SpaceAfter=No added as well.

    Possibly English-specific because of the xpos.  Could be upgraded
    to handle multiple languages by passing in the xpos as an argument
    """
    new_sents = []
    for sent in handparsed_sentences:
        root_id = None
        max_id = None
        last_punct = False
        for line in sent:
            if line.startswith("#"):
                continue
            pieces = line.split("\t")
            if MWT_OR_COPY_RE.match(pieces[0]):
                continue
            if pieces[6] == '0':
                root_id = pieces[0]
            max_id = int(pieces[0])
            last_punct = pieces[3] == 'PUNCT'
        if not last_punct:
            new_sent = list(sent)
            pieces = new_sent[-1].split("\t")
            pieces[-1] = add_space_after_no(pieces[-1])
            new_sent[-1] = "\t".join(pieces)
            new_sent.append("%d\t.\t.\tPUNCT\t.\t_\t%s\tpunct\t%s:punct\t_" % (max_id+1, root_id, root_id))
            new_sents.append(new_sent)
        else:
            new_sents.append(sent)
    return new_sents

def build_extra_combined_french_dataset(paths, model_type, dataset, args):
    """
    Extra sentences we don't want augmented for French - currently, handparsed lemmas
    """
    handparsed_dir = paths["HANDPARSED_DIR"]
    sents = []
    if dataset == 'train':
        if model_type is common.ModelType.LEMMA:
            handparsed_path = os.path.join(handparsed_dir, "french-lemmas", "fr_lemmas.conllu")
            handparsed_sentences = read_sentences_from_conllu(handparsed_path)
            print("Loaded %d sentences from %s" % (len(handparsed_sentences), handparsed_path))
            sents.extend(handparsed_sentences)

            handparsed_path = os.path.join(handparsed_dir, "french-lemmas", "french1st_6thGrade.conllu")
            handparsed_sentences = read_sentences_from_conllu(handparsed_path)
            print("Loaded %d sentences from %s" % (len(handparsed_sentences), handparsed_path))
            sents.extend(handparsed_sentences)
    return sents

def build_extra_combined_english_dataset(paths, model_type, dataset, args):
    """
    Extra sentences we don't want augmented
    """
    handparsed_dir = paths["HANDPARSED_DIR"]
    sents = []
    if dataset == 'train':
        handparsed_path = os.path.join(handparsed_dir, "english-handparsed", "english.conll")
        handparsed_sentences = read_sentences_from_conllu(handparsed_path)
        handparsed_sentences = add_english_sentence_final_punctuation(handparsed_sentences)
        sents.extend(handparsed_sentences)
        print("Loaded %d sentences from %s" % (len(handparsed_sentences), handparsed_path))

        handparsed_path = os.path.join(handparsed_dir, "english-silver", "lemma_fix_bras_mine.conllu")
        handparsed_sentences = read_sentences_from_conllu(handparsed_path)
        sents.extend(handparsed_sentences)
        print("Loaded %d sentences from %s" % (len(handparsed_sentences), handparsed_path))

        if model_type is common.ModelType.LEMMA:
            handparsed_path = os.path.join(handparsed_dir, "english-lemmas", "en_lemmas.conllu")
            handparsed_sentences = read_sentences_from_conllu(handparsed_path)
            print("Loaded %d sentences from %s" % (len(handparsed_sentences), handparsed_path))
            sents.extend(handparsed_sentences)

            handparsed_path = os.path.join(handparsed_dir, "english-lemmas-verbs", "irregularVerbs-noNnoAdj.conllu")
            handparsed_sentences = read_sentences_from_conllu(handparsed_path)
            print("Loaded %d sentences from %s" % (len(handparsed_sentences), handparsed_path))
            sents.extend(handparsed_sentences)

            handparsed_path = os.path.join(handparsed_dir, "english-lemmas-adj", "en_adj.conllu")
            handparsed_sentences = read_sentences_from_conllu(handparsed_path)
            print("Loaded %d sentences from %s" % (len(handparsed_sentences), handparsed_path))
            sents.extend(handparsed_sentences)
    return sents

def build_extra_combined_spanish_dataset(paths, model_type, dataset, args):
    handparsed_dir = paths["HANDPARSED_DIR"]
    if dataset != 'train':
        return []

    if not args.use_spanish_future:
        return []

    extra_sents = []
    extras_spanish = [
        (handparsed_dir, "spanish-silver", "es.future.conllu"),
        (handparsed_dir, "spanish-silver", "initial_punct_sentences_train.conllu"),
        (handparsed_dir, "spanish-silver", "spanish_como_train.conllu"),
        (handparsed_dir, "spanish-silver", "spanish_lemmas.conllu"),
        (handparsed_dir, "spanish-silver", "spanish_vosotros_train.conllu"),
        (handparsed_dir, "spanish-silver", "spanish_imperative_train.conllu"),
    ]
    for extra_spanish in extras_spanish:
        extra_spanish_filename = os.path.join(*extra_spanish)
        if not os.path.exists(extra_spanish_filename):
            raise FileNotFoundError("Cannot find the extra dataset '{}' which includes various additional Spanish augmentations, expected {}".format(extra_spanish[-1], extra_spanish_filename))
        sents = read_sentences_from_conllu(extra_spanish_filename)
        extra_sents.extend(sents)
        print("Read %d sentences from %s" % (len(sents), extra_spanish_filename))
    return extra_sents

def build_extra_combined_italian_dataset(paths, model_type, dataset, args):
    """
    Extra data - the MWT data for Italian
    """
    handparsed_dir = paths["HANDPARSED_DIR"]
    if dataset != 'train':
        return []

    extra_italian = os.path.join(handparsed_dir, "italian-mwt", "italian.mwt")
    if not os.path.exists(extra_italian):
        raise FileNotFoundError("Cannot find the extra dataset 'italian.mwt' which includes various multi-words retokenized, expected {}".format(extra_italian))

    extra_sents = read_sentences_from_conllu(extra_italian)
    for sentence in extra_sents:
        if not sentence[2].endswith("_") or not MWT_RE.match(sentence[2]):
            raise AssertionError("Unexpected format of the italian.mwt file.  Has it already be modified to have SpaceAfter=No everywhere?")
        sentence[2] = sentence[2][:-1] + "SpaceAfter=No"
    print("Loaded %d sentences from %s" % (len(extra_sents), extra_italian))

    silver_paths = [#os.path.join(handparsed_dir, "italian-silver", "it.nulla.conllu"),
                    os.path.join(handparsed_dir, "italian-silver", "it.violino.conllu")]
    for silver_italian in silver_paths:
        if not os.path.exists(silver_italian):
            raise FileNotFoundError("Cannot find the extra dataset 'italian.nulla.conllu' which includes various sentences with nulla (to fix the tokenizer), expected {}".format(silver_italian))
        silver_sents = read_sentences_from_conllu(silver_italian)
        print("Loaded %d sentences from %s" % (len(silver_sents), silver_italian))
        extra_sents.extend(silver_sents)
    return extra_sents

def replace_semicolons(sentences):
    """
    Spanish GSD and AnCora have different standards for semicolons.

    GSD has semicolons at the end of sentences, AnCora has them in the middle as clause separators.
    Consecutive sentences in GSD do not seem to be related, so there is no combining that can be done.
    The easiest solution is to replace sentence final semicolons with "." in GSD
    """
    new_sents = []
    count = 0
    for sentence in sentences:
        for text_idx, text_line in enumerate(sentence):
            if text_line.startswith("# text"):
                break
        else:
            raise ValueError("Expected every sentence in GSD to have a # text field")
        if not text_line.endswith(";"):
            new_sents.append(sentence)
            continue
        count = count + 1
        new_sent = list(sentence)
        new_sent[text_idx] = text_line[:-1] + "."
        new_sent[-1] = new_sent[-1].replace(";", ".")
        count = count + 1
        new_sents.append(new_sent)
    print("Updated %d sentences to replace sentence-final ; with ." % count)
    return new_sents

def strip_column(sents, column):
    """
    Removes a specified column from the given dataset

    Particularly useful when mixing two different POS formalisms in the same tagger
    """
    new_sents = []
    for sentence in sents:
        new_sent = []
        for word in sentence:
            if word.startswith("#"):
                new_sent.append(word)
                continue
            pieces = word.split("\t")
            pieces[column] = "_"
            new_sent.append("\t".join(pieces))
        new_sents.append(new_sent)
    return new_sents

def strip_xpos(sents):
    """
    Removes all xpos from the given dataset

    Particularly useful when mixing two different POS formalisms in the same tagger
    """
    return strip_column(sents, 4)

def strip_feats(sents):
    """
    Removes all features from the given dataset

    Particularly useful when mixing two different POS formalisms in the same tagger
    """
    return strip_column(sents, 5)

def remap_xpos_to_misc(sents, mapping):
    new_sents = []
    xpos_name = "bis"
    for sentence in sents:
        new_sent = []
        for word in sentence:
            if word.startswith("#"):
                new_sent.append(word)
                continue
            pieces = word.split("\t")
            xpos = mapping(pieces[4])
            if pieces[9] == '_':
                pieces[9] = "%s=%s" % (xpos_name, xpos)
            else:
                pieces[9] += "|%s=%s" % (xpos_name, xpos)
            new_sent.append("\t".join(pieces))
        new_sents.append(new_sent)
    return new_sents

def read_tagged_sentences(input_file):
    """
    Reads a file of "word tag" from input_file, fakes a conllu file
    """
    sentences = []
    current_sentence = []
    with open(input_file, encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                if current_sentence:
                    sentences.append(current_sentence)
                current_sentence = []
                continue
            pieces = line.split()
            fake_head = "1" if current_sentence else "0"
            fake_dep = "dep" if current_sentence else "root"
            current_sentence.append("%d\t%s\t_\t_\t_\t_\t%s\t%s\t_\tbis=%s" % (len(current_sentence)+1, pieces[0], fake_head, fake_dep, pieces[1]))
    if current_sentence:
        sentences.append(current_sentence)
    return sentences

def xpos_to_misc(sents, xpos_name):
    new_sents = []
    for sentence in sents:
        new_sent = []
        for word in sentence:
            if word.startswith("#"):
                new_sent.append(word)
                continue
            pieces = word.split("\t")
            if pieces[9] == '_':
                pieces[9] = "%s=%s" % (xpos_name, pieces[4])
            else:
                pieces[9] += "|%s=%s" % (xpos_name, pieces[4])
            pieces[4] = "_"
            new_sent.append("\t".join(pieces))
        new_sents.append(new_sent)
    return new_sents

def build_combined_japanese_dataset(paths, model_type, dataset, args, context):
    """
    GSD with a handparsed dataset of some short verb phrases
    """
    udbase_dir = paths["UDBASE"]
    handparsed_dir = paths["HANDPARSED_DIR"]

    treebank = "UD_Japanese-GSD"
    conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
    gsd_sents = read_sentences_from_conllu(conllu_file)
    print("Read %d sentences from %s" % (len(gsd_sents), conllu_file))

    if dataset == 'train':
        extra_sents = []
        extra_files = ["spaces-ready-checked.conllu", "ja_gsd-ohayou.conllu"]
        for extra_file in extra_files:
            extra_japanese = os.path.join(handparsed_dir, "japanese-handparsed", extra_file)
            if not os.path.exists(extra_japanese):
                raise FileNotFoundError("Cannot find the extra dataset which includes various verb patterns, expected {}".format(extra_japanese))
            file_sents = read_sentences_from_conllu(extra_japanese)
            print("Read %d sentences from %s" % (len(file_sents), extra_japanese))
            extra_sents.extend(file_sents)

        if model_type == common.ModelType.POS:
            documents = {}
            documents[treebank] = gsd_sents
            documents['handparsed'] = extra_sents
            return documents
        else:
            sents = gsd_sents + extra_sents
            return sents
    else:
        return gsd_sents


def preprocess_dutch_file(treebank, dataset, udbase_dir, output_dir):
    """
    Apply preprocessing steps to the Dutch treebanks before using them
    in combined models

    - add more imperative tags - this is from Claude and not reviewed
    - combine colon separated sentences into one sentence
    """
    # TODO: make this a parameter?
    output_name = "nl_combined"
    short_name = treebank_to_short_name(treebank).split("_", maxsplit=1)[1]

    conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
    imp_file = os.path.join(output_dir, "%s.%s.imps.%s.conllu" % (output_name, short_name, dataset))
    relabel_mood.relabel_file(conllu_file, imp_file)

    colon_file = os.path.join(output_dir, "%s.%s.colons.%s.conllu" % (output_name, short_name, dataset))
    merge_colon_sentences.merge_file(imp_file, colon_file)

    return colon_file

def build_combined_dutch_dataset(paths, model_type, dataset, args, context):
    # According to Claude, Alpino and LassySmall are converted the same way
    # from their original non-UD parses
    udbase_dir = paths["UDBASE"]
    output_dir = paths["TOKENIZE_DATA_DIR"]
    treebanks = ["UD_Dutch-Alpino", "UD_Dutch-LassySmall"]

    sents = []
    for treebank in treebanks:
        conllu_file = preprocess_dutch_file(treebank, dataset, udbase_dir, output_dir)
        #conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
        new_sents = read_sentences_from_conllu(conllu_file)
        print("Read %d sentences from %s" % (len(new_sents), conllu_file))
        sents.extend(new_sents)

    return sents

def build_combined_albanian_dataset(paths, model_type, dataset, args, context):
    """
    sq_combined is STAF as the base, with TSA added for some things
    """
    udbase_dir = paths["UDBASE"]
    udbase_git_dir = paths["UDBASE_GIT"]
    handparsed_dir = paths["HANDPARSED_DIR"]

    treebanks = ["UD_Albanian-STAF", "UD_Albanian-TSA"]

    if dataset == 'train' and model_type == common.ModelType.POS:
        documents = {}

        conllu_file = common.find_treebank_dataset_file(treebanks[0], udbase_dir, "train", "conllu", fail=True)
        new_sents = read_sentences_from_conllu(conllu_file)
        documents[treebanks[0]] = new_sents

        # we use udbase_git_dir for TSA because of an updated MWT scheme
        conllu_file = common.find_treebank_dataset_file(treebanks[1], udbase_git_dir, "test", "conllu", fail=True)
        new_sents = read_sentences_from_conllu(conllu_file)
        new_sents = strip_xpos(new_sents)
        new_sents = strip_feats(new_sents)
        documents[treebanks[1]] = new_sents

        return documents

    if dataset == 'train' and model_type is not common.ModelType.DEPPARSE:
        sents = []

        conllu_file = common.find_treebank_dataset_file(treebanks[0], udbase_dir, "train", "conllu", fail=True)
        new_sents = read_sentences_from_conllu(conllu_file)
        print("Read %d sentences from %s" % (len(new_sents), conllu_file))
        sents.extend(new_sents)

        conllu_file = common.find_treebank_dataset_file(treebanks[1], udbase_git_dir, "test", "conllu", fail=True)
        new_sents = read_sentences_from_conllu(conllu_file)
        print("Read %d sentences from %s" % (len(new_sents), conllu_file))
        sents.extend(new_sents)

        return sents

    conllu_file = common.find_treebank_dataset_file(treebanks[0], udbase_dir, dataset, "conllu", fail=True)
    sents = read_sentences_from_conllu(conllu_file)
    return sents

def build_combined_german_dataset(paths, model_type, dataset, args, context):
    """
    de_combined is currently GSD

    The lemmatizer also uses a dictionary of lemmas from Wiktionary,
    which prepare_lemma_treebank writes as de_combined.dict.conllu

    TODO: quite a bit of HDT we could possibly use
    """
    udbase_dir = paths["UDBASE"]

    treebanks = ["UD_German-GSD"]

    treebank = treebanks[0]
    conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
    sents = read_sentences_from_conllu(conllu_file)

    return sents


def build_combined_greek_dataset(paths, model_type, dataset, args, context):
    """
    el_combined is currently GDT

    The lemmatizer also uses a dictionary of lemmas from Greek Wiktionary,
    which prepare_lemma_treebank writes as el_combined.dict.conllu.  The
    dictionary's lemmas are rewritten to follow GDT, so adding another
    treebank here means checking that it follows the same conventions,
    such as -ώ rather than -άω for contracted verbs, which GUD does not.
    See stanza/utils/datasets/lemma/convert_el_wiktionary.py

    el_gdt is GDT alone, without the dictionary, for comparison with
    other pipelines.
    """
    udbase_dir = paths["UDBASE"]
    conllu_file = common.find_treebank_dataset_file("UD_Greek-GDT", udbase_dir, dataset, "conllu", fail=True)
    return read_sentences_from_conllu(conllu_file)


def build_combined_spanish_dataset(paths, model_type, dataset, args, context):
    """
    es_combined is AnCora and GSD put together

    For POS training, we put the different datasets into a zip file so
    that we can keep the conllu files separate and remove the xpos
    from the non-AnCora training files.  It is necessary to remove the
    xpos because GSD and PUD both use different xpos schemes from
    AnCora, and the tagger can use additional data files as training
    data without a specific column if that column is entirely blank

    TODO: consider mixing in PUD?
    """
    udbase_dir = paths["UDBASE"]
    handparsed_dir = paths["HANDPARSED_DIR"]

    treebanks = ["UD_Spanish-AnCora", "UD_Spanish-GSD"]

    if dataset == 'train' and model_type == common.ModelType.POS:
        documents = {}
        for treebank in treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
            new_sents = read_sentences_from_conllu(conllu_file)
            if not treebank.endswith("AnCora"):
                new_sents = strip_xpos(new_sents)
            documents[treebank] = new_sents

        return documents

    if dataset == 'train':
        sents = []
        for treebank in treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
            new_sents = read_sentences_from_conllu(conllu_file)
            print("Read %d sentences from %s" % (len(new_sents), conllu_file))
            if treebank.endswith("GSD"):
                new_sents = replace_semicolons(new_sents)
            sents.extend(new_sents)

        if model_type in (common.ModelType.TOKENIZER, common.ModelType.MWT, common.ModelType.LEMMA):
            extra_spanish = os.path.join(handparsed_dir, "spanish-mwt", "adjectives.conllu")
            if not os.path.exists(extra_spanish):
                raise FileNotFoundError("Cannot find the extra dataset 'adjectives.conllu' which includes various multi-words retokenized, expected {}".format(extra_spanish))
            extra_sents = read_sentences_from_conllu(extra_spanish)
            print("Read %d sentences from %s" % (len(extra_sents), extra_spanish))
            sents.extend(extra_sents)
    else:
        conllu_file = common.find_treebank_dataset_file("UD_Spanish-AnCora", udbase_dir, dataset, "conllu", fail=True)
        sents = read_sentences_from_conllu(conllu_file)

    return sents

def build_combined_french_dataset(paths, model_type, dataset, args, context):
    udbase_dir = paths["UDBASE"]
    handparsed_dir = paths["HANDPARSED_DIR"]
    if dataset == 'train':
        train_treebanks = ["UD_French-GSD", "UD_French-ParisStories", "UD_French-Rhapsodie", "UD_French-Sequoia"]
        sents = []
        for treebank in train_treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, "train", "conllu", fail=True)
            new_sents = read_sentences_from_conllu(conllu_file)
            print("Read %d sentences from %s" % (len(new_sents), conllu_file))
            sents.extend(new_sents)

        extra_french = os.path.join(handparsed_dir, "french-handparsed", "handparsed_deps.conllu")
        if not os.path.exists(extra_french):
            raise FileNotFoundError("Cannot find the extra dataset 'handparsed_deps.conllu' which includes various dependency fixes, expected {}".format(extra_french))
        extra_sents = read_sentences_from_conllu(extra_french)
        print("Read %d sentences from %s" % (len(extra_sents), extra_french))
        sents.extend(extra_sents)
    else:
        gsd_conllu = common.find_treebank_dataset_file("UD_French-GSD", udbase_dir, dataset, "conllu")
        sents = read_sentences_from_conllu(gsd_conllu)

    return sents

def build_combined_slovenian_dataset(paths, model_type, dataset, args, context):
    # According to Kaja Dobrovoljc (and Claude), the annotation schemes for these two datasets are very compatible
    udbase_dir = paths["UDBASE"]
    if dataset == 'train':
        train_treebanks = ["UD_Slovenian-SSJ", "UD_Slovenian-SST"]
        sents = []
        for treebank in train_treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, "train", "conllu", fail=True)
            new_sents = read_sentences_from_conllu(conllu_file)
            print("Read %d sentences from %s" % (len(new_sents), conllu_file))
            sents.extend(new_sents)

    else:
        ssj_conllu = common.find_treebank_dataset_file("UD_Slovenian-SSJ", udbase_dir, dataset, "conllu")
        sents = read_sentences_from_conllu(ssj_conllu)

    return sents

def build_extra_combined_slovenian_dataset(paths, model_type, dataset, args):
    if dataset != 'train' or (model_type != common.ModelType.LEMMA and model_type != common.ModelType.POS):
        return []

    base_path = os.path.join(paths["STANZA_EXTERN_DIR"], "slovenian", "SUK.CoNLL-U")
    if not os.path.exists(base_path):
        raise FileNotFoundError("Cannot find SUK extra data.  Please download from https://www.clarin.si/repository/xmlui/handle/11356/1959 and put it in %s" % base_path)

    all_sents = []
    for path in ["ssj500k-tag.ud.conllu", "ambiga.ud.conllu"]:
        path = os.path.join(base_path, path)
        if not os.path.exists(path):
            raise FileNotFoundError("Expected to find SUK extra data in %s, but the directory %s exists.  Did you download the right version?" % (path, base_path))

        sents = read_sentences_from_conllu(path)
        print("Read %d sentences from %s for %s information" % (len(sents), path, model_type.name))
        all_sents.extend(sents)
    return all_sents


def build_combined_finnish_dataset(paths, model_type, dataset, args, context):
    """
    Combine the TDT dataset with a small file of tokenization fixes

    TODO: could add FTB, if we fix the tokenization of punctuation.

    MWTs are the same.  (One instance of Ellen as a PROPN aside.)

    Lemmas might be mostly compatible.
      According to ChatGPT, pron, aux, and even verbs are mostly the same
      The main difference is more capitalized lemmas in TDT, possibly
      a difference in the treatment of PROPN

    UPOS is close, would need to check the results of mixing
    same with depparse
    XPOS and features are completely different schemes, so we would need
      to drop those columns
    """
    udbase_dir = paths["UDBASE"]
    if dataset == 'train':
        train_treebanks = ["UD_Finnish-TDT"]
        sents = []
        for treebank in train_treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, "train", "conllu", fail=True)
            new_sents = read_sentences_from_conllu(conllu_file)
            print("Read %d sentences from %s" % (len(new_sents), conllu_file))
            sents.extend(new_sents)
    else:
        tdt_conllu = common.find_treebank_dataset_file("UD_Finnish-TDT", udbase_dir, dataset, "conllu")
        sents = read_sentences_from_conllu(tdt_conllu)

    return sents

def build_extra_combined_finnish_dataset(paths, model_type, dataset, args):
    """
    Load the extra MWT training data for Finnish

    dev/test and other models get nothing
    """
    if dataset == 'train':
        handparsed_dir = paths["HANDPARSED_DIR"]
        if model_type in (common.ModelType.TOKENIZER, common.ModelType.MWT):
            extra_finnish = os.path.join(handparsed_dir, "finnish-tokenization", "mwt_fixes.conllu")
            if not os.path.exists(extra_finnish):
                raise FileNotFoundError("Cannot find the extra dataset 'mwt_fixes.conllu' which includes various mwt fixes, expected {}".format(extra_finnish))
            extra_sents = read_sentences_from_conllu(extra_finnish)
            print("Read %d sentences from %s" % (len(extra_sents), extra_finnish))
            return extra_sents
    return []

def build_combined_hebrew_dataset(paths, model_type, dataset, args, context):
    """
    Combines the IAHLT treebank with an updated form of HTB where the annotation style more closes matches IAHLT

    Currently the updated HTB is not in UD, so you will need to clone
    git@github.com:IAHLT/UD_Hebrew.git to $UDBASE_GIT

    dev and test sets will be those from IAHLT
    """
    udbase_dir = paths["UDBASE"]
    udbase_git_dir = paths["UDBASE_GIT"]

    treebanks = ["UD_Hebrew-IAHLTwiki", "UD_Hebrew-IAHLTknesset"]
    if dataset == 'train':
        sents = []
        for treebank in treebanks:
            conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
            new_sents = read_sentences_from_conllu(conllu_file)
            print("Read %d sentences from %s" % (len(new_sents), conllu_file))
            sents.extend(new_sents)

        # if/when this gets ported back to UD, switch to getting both datasets from UD
        hebrew_git_dir = os.path.join(udbase_git_dir, "UD_Hebrew")
        if not os.path.exists(hebrew_git_dir):
            raise FileNotFoundError("Please download git@github.com:IAHLT/UD_Hebrew.git to %s (based on $UDBASE_GIT)" % hebrew_git_dir)
        conllu_file = os.path.join(hebrew_git_dir, "he_htb-ud-train.conllu")
        if not os.path.exists(conllu_file):
            raise FileNotFoundError("Found %s but inexplicably there was no %s" % (hebrew_git_dir, conllu_file))
        new_sents = read_sentences_from_conllu(conllu_file)
        print("Read %d sentences from %s" % (len(new_sents), conllu_file))
        sents.extend(new_sents)
    else:
        conllu_file = common.find_treebank_dataset_file(treebanks[0], udbase_dir, dataset, "conllu", fail=True)
        sents = read_sentences_from_conllu(conllu_file)

    return sents

def build_combined_bhojpuri_dataset(paths, model_type, dataset, args, context):
    output_dir, conllu_files = context
    train_conllu, dev_conllu, test_conllu = conllu_files
    if dataset == 'train':
        input_conllu = train_conllu
    elif dataset == 'dev':
        input_conllu = dev_conllu
    elif dataset == 'test':
        input_conllu = test_conllu
    else:
        raise ValueError("Unexpected dataset value: %s" % dataset)
    sents = read_sentences_from_conllu(input_conllu)
    if dataset == 'train' and model_type is common.ModelType.POS:
        sents = remap_xpos_to_misc(sents, lambda x: XPOS_TO_BIS[x])
        sents = {"bhtb": sents}
        bho_input_path = os.path.join(paths["STANZA_EXTERN_DIR"], "bhojpuri", "Bhojpuri-Magahi-and-Maithili-Linguistic-Resources", "bhojpuri", "pos-tagged", "bhojpuri-pos-tagged-ver-1.3.txt")
        if not os.path.exists(bho_input_path):
            raise FileNotFoundError("Could not find the IIT tagged BHO dataset at %s" % bho_input_path)
        bho_output_path = os.path.join(output_dir, "iit.conllu")
        convert_iit_bhojpuri_pos.convert(bho_input_path, bho_output_path)
        iit_sents = read_tagged_sentences(bho_output_path)
        print("Read %s sentences from the IIT dataset" % len(iit_sents))
        sents["iit"] = iit_sents
    return sents


COMBINED_FNS = {
    "bho_combined":build_combined_bhojpuri_dataset,
    "de_combined": build_combined_german_dataset,
    "el_combined": build_combined_greek_dataset,
    "en_combined": build_combined_english_dataset,
    "es_combined": build_combined_spanish_dataset,
    "fi_combined": build_combined_finnish_dataset,
    "fr_combined": build_combined_french_dataset,
    "he_combined": build_combined_hebrew_dataset,
    "it_combined": build_combined_italian_dataset,
    "ja_combined": build_combined_japanese_dataset,
    "nl_combined": build_combined_dutch_dataset,
    "sl_combined": build_combined_slovenian_dataset,
    "sq_combined": build_combined_albanian_dataset,
}

# some extra data for the combined models without augmenting
COMBINED_EXTRA_FNS = {
    "en_combined": build_extra_combined_english_dataset,
    "fi_combined": build_extra_combined_finnish_dataset,
    "fr_combined": build_extra_combined_french_dataset,
    "it_combined": build_extra_combined_italian_dataset,
    "sl_combined": build_extra_combined_slovenian_dataset,
    "es_combined": build_extra_combined_spanish_dataset,
}

@contextmanager
def build_combined_bhojpuri_context(paths, short_name, model_type, args):
    # always split, even though the input dataset is too small as of UD 2.18
    args = copy.deepcopy(args)
    args.small_dataset_threshold = 0
    treebank = "UD_Bhojpuri-BHTB"
    udbase_dir = paths["UDBASE"]

    with tempfile.TemporaryDirectory() as output_dir:
        conllu_files = process_test_only_ud_treebank(treebank, udbase_dir, output_dir, "bho_bthb", "bho", args)
        if not conllu_files:
            raise FileNotFoundError("Could not process %s" % treebank)
        # sanity check that it's three entries, as expected
        train_conllu, dev_conllu, test_conllu = conllu_files
        yield output_dir, conllu_files


@contextmanager
def build_null_context(*args, **kwargs):
    """ used for any combined treebank which needs no setup """
    yield None


CONTEXT_FNS = {
    "bho_combined": build_combined_bhojpuri_context,
}

def build_combined_other_dataset(language, paths, model_type, dataset):
    """
    For languages which don't have a dedicated combined building function,
    we can use this function to build the default treebank as the "combined" dataset.

    Then the user can supply any additional training datasets with --additional_files
    """
    udbase_dir = paths["UDBASE"]
    package = default_treebanks[language]
    short_name = "%s_%s" % (language, package)
    full_name = canonical_treebank_name(short_name)
    print("Using treebank %s section %s as the base for %s_combined %s" % (full_name, dataset, language, dataset))
    conllu_file = common.find_treebank_dataset_file(full_name, udbase_dir, dataset, "conllu", fail=True)
    return read_sentences_from_conllu(conllu_file)

def build_combined_dataset(paths, short_name, model_type, args):
    random.seed(1234)
    tokenizer_dir = paths["TOKENIZE_DATA_DIR"]
    if short_name not in COMBINED_FNS:
        short_lang = short_name.split("_")[0]
        build_fn = lambda paths, model_type, dataset: build_combined_other_dataset(short_lang, paths, model_type, dataset)
    else:
        build_fn = COMBINED_FNS[short_name]
    extra_fn = COMBINED_EXTRA_FNS.get(short_name, None)
    context_fn = CONTEXT_FNS.get(short_name, build_null_context)
    with context_fn(paths, short_name, model_type, args) as context:
        for dataset in ("train", "dev", "test"):
            output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, dataset)
            sents = build_fn(paths, model_type, dataset, args, context)
            if isinstance(sents, dict):
                if dataset == 'train' and args.augment:
                    for filename in list(sents.keys()):
                        sents[filename] = augment_punct(sents[filename])
                if extra_fn is not None:
                    extra_sents = extra_fn(paths, model_type, dataset, args)
                    if extra_sents:
                        sents['extra'] = extra_sents
                if dataset == 'train':
                    for additional_filename in args.additional_files:
                        additional_sentences = read_sentences_from_conllu(additional_filename)
                        print("Loaded %d additional sentences from %s" % (len(additional_sentences), additional_filename))
                        if additional_filename not in sents:
                            sents[additional_filename] = []
                        sents[additional_filename].extend(additional_sentences)
                output_zip = os.path.splitext(output_conllu)[0] + ".zip"
                with zipfile.ZipFile(output_zip, "w") as zout:
                    for filename in list(sents.keys()):
                        with zout.open(filename + ".conllu", "w") as zfout:
                            with io.TextIOWrapper(zfout, encoding='utf-8', newline='') as fout:
                                write_sentences_to_file(fout, sents[filename])
            else:
                if dataset == 'train' and args.augment:
                    sents = augment_punct(sents)
                if extra_fn is not None:
                    extra_sents = extra_fn(paths, model_type, dataset, args)
                    if extra_sents:
                        sents.extend(extra_sents)
                if dataset == 'train':
                    for additional_filename in args.additional_files:
                        additional_sentences = read_sentences_from_conllu(additional_filename)
                        print("Loaded %d additional sentences from %s" % (len(additional_sentences), additional_filename))
                        sents.extend(additional_sentences)
                write_sentences_to_conllu(output_conllu, sents)

BIO_DATASETS = ("en_craft", "en_genia", "en_mimic")

def build_bio_dataset(paths, udbase_dir, tokenizer_dir, handparsed_dir, short_name, model_type, augment):
    """
    Process the en bio datasets

    Creates a dataset by combining the en_combined data with one of the bio sets
    """
    random.seed(1234)
    name, bio_dataset = short_name.split("_")
    assert name == 'en'
    for dataset in ("train", "dev", "test"):
        output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, dataset)
        if dataset == 'train':
            sents = build_combined_english_dataset(paths, model_type, dataset)
            if dataset == 'train' and augment:
                sents = augment_punct(sents)
        else:
            sents = []
        bio_file = os.path.join(paths["BIO_UD_DIR"], "UD_English-%s" % bio_dataset.upper(), "en_%s-ud-%s.conllu" % (bio_dataset.lower(), dataset))
        new_sents = read_sentences_from_conllu(bio_file)
        print("Read %d sentences from %s" % (len(new_sents), bio_file))
        sents.extend(new_sents)
        write_sentences_to_conllu(output_conllu, sents)

def build_combined_english_gum_dataset(udbase_dir, tokenizer_dir, short_name, dataset, augment):
    """
    Build the GUM dataset by combining GUMReddit

    It checks to make sure GUMReddit is filled out using the included script
    """
    check_gum_ready(udbase_dir)
    random.seed(1234)

    output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, dataset)

    treebanks = ["UD_English-GUM", "UD_English-GUMReddit"]
    sents = []
    for treebank in treebanks:
        conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
        sents.extend(read_sentences_from_conllu(conllu_file))

    if dataset == 'train' and augment:
        sents = augment_punct(sents)

    write_sentences_to_conllu(output_conllu, sents)

def build_combined_english_gum(udbase_dir, tokenizer_dir, short_name, augment):
    for dataset in ("train", "dev", "test"):
        build_combined_english_gum_dataset(udbase_dir, tokenizer_dir, short_name, dataset, augment)
    return True

def prepare_ud_dataset(treebank, udbase_dir, tokenizer_dir, short_name, short_language, dataset, augment=True, input_conllu=None, output_conllu=None):
    if input_conllu is None:
        input_conllu = common.find_treebank_dataset_file(treebank, udbase_dir, dataset, "conllu", fail=True)
    if output_conllu is None:
        output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, dataset)
    print("Reading from %s and writing to %s" % (input_conllu, output_conllu))

    if short_name == "te_mtg" and dataset == 'train' and augment:
        write_augmented_dataset(input_conllu, output_conllu, augment_telugu)
    elif short_name.startswith("grc_") and short_name.endswith("-diacritics"):
        write_augmented_dataset(input_conllu, output_conllu, augment_accents)
    elif dataset == 'train' and augment:
        write_augmented_dataset(input_conllu, output_conllu, augment_punct)
    else:
        sents = read_sentences_from_conllu(input_conllu)
        write_sentences_to_conllu(output_conllu, sents)
    return output_conllu

def process_ud_treebank(treebank, udbase_dir, tokenizer_dir, short_name, short_language, args):
    """
    Process a normal UD treebank with train/dev/test splits

    SL-SSJ and other datasets with inline modifications all use this code path as well.
    """
    augment = args.augment
    train_conllu = prepare_ud_dataset(treebank, udbase_dir, tokenizer_dir, short_name, short_language, "train", augment)
    dev_conllu   = prepare_ud_dataset(treebank, udbase_dir, tokenizer_dir, short_name, short_language, "dev", augment)
    test_conllu  = prepare_ud_dataset(treebank, udbase_dir, tokenizer_dir, short_name, short_language, "test", augment)
    return (train_conllu, dev_conllu, test_conllu)


def process_test_only_ud_treebank(treebank, udbase_dir, tokenizer_dir, short_name, short_language, args):
    """
    Process a large UD treebank with only a test

    Return [] if the treebank is too small, returns the created files otherwise.
    """
    train_input_conllu = common.find_treebank_dataset_file(treebank, udbase_dir, "train", "conllu")
    dev_input_conllu = common.find_treebank_dataset_file(treebank, udbase_dir, "train", "conllu")
    test_input_conllu = common.find_treebank_dataset_file(treebank, udbase_dir, "test", "conllu", fail=True)
    if train_input_conllu or dev_input_conllu:
        return []

    train_output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, "train")
    dev_output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, "dev")
    test_output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, "test")

    num_words = common.num_words_in_file(test_input_conllu)
    if num_words < args.small_dataset_threshold:
        print("Only had %d words, threshold was %d" % (num_words, args.small_dataset_threshold))
        return []

    if not split_conllu_file(treebank=treebank,
                             input_conllu=test_input_conllu,
                             train_output_conllu=train_output_conllu,
                             dev_output_conllu=dev_output_conllu,
                             test_output_conllu=test_output_conllu,
                             xv_ratio=args.split_ratio):
        return []

    return [train_output_conllu, dev_output_conllu, test_output_conllu]


def process_partial_ud_treebank(treebank, udbase_dir, tokenizer_dir, short_name, short_language, args):
    """
    Process a UD treebank with only train/test splits

    For example, in UD 2.7:
      UD_Buryat-BDT
      UD_Galician-TreeGal
      UD_Indonesian-CSUI
      UD_Kazakh-KTB
      UD_Kurmanji-MG
      UD_Latin-Perseus
      UD_Livvi-KKPP
      UD_North_Sami-Giella
      UD_Old_Russian-RNC
      UD_Sanskrit-Vedic
      UD_Slovenian-SST
      UD_Upper_Sorbian-UFAL
      UD_Welsh-CCG

    Returns True if successful, False if not
    """
    train_input_conllu = common.find_treebank_dataset_file(treebank, udbase_dir, "train", "conllu")
    test_input_conllu = common.find_treebank_dataset_file(treebank, udbase_dir, "test", "conllu")

    train_output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, "train")
    dev_output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, "dev")
    test_output_conllu = common.tokenizer_conllu_name(tokenizer_dir, short_name, "test")

    if (common.num_words_in_file(train_input_conllu) <= 1000 and
        common.num_words_in_file(test_input_conllu) > 5000):
        train_input_conllu, test_input_conllu = test_input_conllu, train_input_conllu

    if not split_train_file(treebank=treebank,
                            train_input_conllu=train_input_conllu,
                            train_output_conllu=train_output_conllu,
                            dev_output_conllu=dev_output_conllu,
                            xv_ratio=args.split_ratio):
        return False

    # the test set is already fine
    # currently we do not do any augmentation of these partial treebanks
    prepare_ud_dataset(treebank, udbase_dir, tokenizer_dir, short_name, short_language, "test", augment=False, input_conllu=test_input_conllu, output_conllu=test_output_conllu)
    return True

def add_specific_args(parser):
    parser.add_argument('--no_prepare_labels', action='store_false', dest='prepare_labels', default=True,
                        help='Prepare tokenizer and MWT labels.  Expensive, but obviously necessary for training those models.')
    convert_th_lst20.add_lst20_args(parser)

    convert_vi_vlsp.add_vlsp_args(parser)

def process_treebank(treebank, model_type, paths, args):
    """
    Processes a single treebank into train, dev, test parts

    Includes processing for a few external tokenization datasets:
      vi_vlsp, th_orchid, th_best

    Also, there is no specific mechanism for UD_Arabic-NYUAD or
    similar treebanks, which need integration with LDC datsets
    """
    udbase_dir = paths["UDBASE"]
    tokenizer_dir = paths["TOKENIZE_DATA_DIR"]
    handparsed_dir = paths["HANDPARSED_DIR"]

    short_name = treebank_to_short_name(treebank)
    short_language = short_name.split("_")[0]

    os.makedirs(tokenizer_dir, exist_ok=True)

    success = True
    if short_name == "my_alt":
        convert_my_alt.convert_my_alt(paths["CONSTITUENCY_BASE"], tokenizer_dir)
    elif short_name == "vi_vlsp":
        convert_vi_vlsp.convert_vi_vlsp(paths["STANZA_EXTERN_DIR"], tokenizer_dir, args)
    elif short_name == "th_orchid":
        convert_th_orchid.main(paths["STANZA_EXTERN_DIR"], tokenizer_dir)
    elif short_name == "th_lst20":
        convert_th_lst20.convert(paths["STANZA_EXTERN_DIR"], tokenizer_dir, args)
    elif short_name == "th_best":
        convert_th_best.main(paths["STANZA_EXTERN_DIR"], tokenizer_dir)
    elif short_name == "ml_cochin":
        convert_ml_cochin.main(paths["STANZA_EXTERN_DIR"], tokenizer_dir)
    elif short_name.endswith("_combined"): # eg "it_combined", "en_combined", etc
        build_combined_dataset(paths, short_name, model_type, args)
    elif short_name in BIO_DATASETS:
        build_bio_dataset(paths, udbase_dir, tokenizer_dir, handparsed_dir, short_name, model_type, args.augment)
    elif short_name.startswith("en_gum"):
        # we special case GUM because it should include a filled-out GUMReddit
        print("Preparing data for %s: %s, %s" % (treebank, short_name, short_language))
        success = build_combined_english_gum(udbase_dir, tokenizer_dir, short_name, args.augment)
    else:
        # check that we can find the train file where we expect it
        train_conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, "train", "conllu", fail=False)
        if not train_conllu_file:
            # maybe this dataset has a huge test set we can split?
            test_conllu_file = common.find_treebank_dataset_file(treebank, udbase_dir, "test", "conllu", fail=True)
            print("Checking data for %s: %s, %s to see if the test dataset is large enough" % (treebank, short_name, short_language))
            success = process_test_only_ud_treebank(treebank, udbase_dir, tokenizer_dir, short_name, short_language, args)
        else:
            print("Preparing data for %s: %s, %s" % (treebank, short_name, short_language))

            if not common.find_treebank_dataset_file(treebank, udbase_dir, "dev", "conllu", fail=False):
                success = process_partial_ud_treebank(treebank, udbase_dir, tokenizer_dir, short_name, short_language, args)
            else:
                success = process_ud_treebank(treebank, udbase_dir, tokenizer_dir, short_name, short_language, args)

    if success and (model_type is common.ModelType.TOKENIZER or model_type is common.ModelType.MWT):
        if not short_name in ('th_orchid', 'th_lst20'):
            common.convert_conllu_to_txt(tokenizer_dir, short_name)

        if args.prepare_labels:
            common.prepare_tokenizer_treebank_labels(tokenizer_dir, short_name)

    return success

def main():
    common.main(process_treebank, common.ModelType.TOKENIZER, add_specific_args)

if __name__ == '__main__':
    main()

