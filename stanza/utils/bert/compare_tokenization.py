"""
Compare how Stanza tokenizes text for each transformer, between two setups

Each dump records the tokenization from one setup, and compare lists
the transformers which tokenize differently between two dumps.  There
are two uses:

  A new transformer, or a new version of transformers: dump with the
  same Stanza checkout under two versions of transformers, such as
  4.57.6 in one environment and 5.x in another.  Most transformers on
  HuggingFace were pretrained with transformers 4, or with the
  tokenizers and SentencePiece files which transformers 4 loaded as
  written, so a difference usually means the newer version gives the
  transformer different input than it was pretrained on.

  A change to how Stanza loads tokenizers: dump with two Stanza
  checkouts, such as dev and a branch, under the same version of
  transformers, for all of the transformers the models use.

Both setups can be wrong in the same way, which this cannot show: a
transformer reported as identical tokenizes the same way in both, not
necessarily the way it was pretrained.  check_transformer_case.py
checks for one such problem, a tokenizer which folds case or strips
accents.

The models built on a transformer only see what load_tokenizer gives
them: the word piece ids, which word each piece belongs to, and the
max length used to split long sentences into chunks.  If two setups
give the same values for a language's dev set, the models for that
language get the same input from both.

To check new transformers, dump them under each version of
transformers, then compare the two dumps:

  ~/tf4env/bin/python -m stanza.utils.bert.compare_tokenization dump --output v4.json --only_models --pieces --model lv:AiLab-IMCS-UL/lv-roberta-base
  python3 -m stanza.utils.bert.compare_tokenization dump --output v5.json --only_models --pieces --model lv:AiLab-IMCS-UL/lv-roberta-base
  python3 -m stanza.utils.bert.compare_tokenization compare v4.json v5.json

To compare two checkouts, run the script by its path, with
--stanza_dir picking the checkout to import:

  python3 stanza/utils/bert/compare_tokenization.py dump --stanza_dir ~/stanza-dev    --output dev.json
  python3 stanza/utils/bert/compare_tokenization.py dump --stanza_dir ~/stanza-branch --output branch.json
  python3 stanza/utils/bert/compare_tokenization.py compare dev.json branch.json

With python -m, Python imports Stanza from the current directory
before the script starts, so --stanza_dir has to agree with it.

--pieces keeps the pieces of each sentence, so compare can show the
pieces around the first difference in a few of the differing
sentences, not only which sentences differ.

By default, dump checks each transformer in TRANSFORMERS on the dev
set of its language's default treebank.  It uses the first of these
which exists, so the UD data does not have to be prepared first:

  {POS_DATA_DIR}/{lang}_{treebank}.dev.in.conllu
  {DEPPARSE_DATA_DIR}/{lang}_{treebank}.dev.in.conllu
  the *-ud-dev.conllu file of that treebank in UDBASE_GIT or UDBASE
  the *-ud-dev.conllu file of another treebank of that language in
    UDBASE_GIT or UDBASE, such as for the combined en and it defaults

If there is none of these, it uses a short list of test words, and
says so.  Run both dumps from the same directory, as these paths can
be relative to it.
Other transformers can be added with --model lang:name, such as
--model lv:EMBEDDIA/litlat-bert, and --only_models skips the defaults.
--all_nicknames also checks every transformer in TRANSFORMER_NICKNAMES,
which covers transformers used by packages other than the defaults.
Each one is checked on the dev set of the language in the comment
which starts its section of TRANSFORMER_NICKNAMES, such as "# ar" or
"# sv - swedish", or of each of the languages in MIXED_SECTIONS for
the sections covering several languages.  --dry_run lists which
transformers would be checked on which dev files, without loading them.

Complete end to end example on new Czech transformers:

python3 -m stanza.utils.bert.check_transformer_case \
  ufal/robeczech-base \
  UWB-AIR/Czert-B-base-cased \
  fav-kky/FERNET-C5 \
  fav-kky/FERNET-C5-RoBERTa \
  FacebookAI/xlm-roberta-large

python3 -m stanza.utils.bert.compare_tokenization dump --only_models \
    --model cs:ufal/robeczech-base \
    --model cs:UWB-AIR/Czert-B-base-cased \
    --model cs:fav-kky/FERNET-C5 \
    --model cs:fav-kky/FERNET-C5-RoBERTa \
    --output cs_v5.dump

~/tf4env/bin/python  -m stanza.utils.bert.compare_tokenization dump --only_models \
    --model cs:ufal/robeczech-base \
    --model cs:UWB-AIR/Czert-B-base-cased \
    --model cs:fav-kky/FERNET-C5 \
    --model cs:fav-kky/FERNET-C5-RoBERTa \
    --output cs_v4.dump

python3 stanza/utils/bert/compare_tokenization.py compare cs_v4.dump cs_v5.dump
"""

import argparse
import hashlib
import json
import os
import re
import sys

# clitics, abbreviations, compounds, and numbers with punctuation
# inside them, plus diacritics, capitals, and several scripts
TEST_WORDS = ["auto's", "zo'n", "'t", "don't", "l'homme", "d.w.z.", "U.S.", "e-mail", "COVID19",
              "1.000,50", "3,14", "café", "Ruïne", "naïve", "Straße", "по-русски", "Αθήνα",
              "東京都", "हिन्दी", "ภาษาไทย", "العربية", "?!", "..."]

# Sections of TRANSFORMER_NICKNAMES whose transformers cover several
# languages, and the languages to check them on
MIXED_SECTIONS = {
    "mixed slavic": ["bg", "cs", "pl", "ru"],
    "mixed scandinavian (da, sv, is, no, fo)": ["da", "sv", "is", "nb", "fo"],
    "mixed scandinavian (da, sv, no)": ["da", "sv", "nb"],
    "multi-lingual Indic": ["hi", "mr", "ta", "te", "ur"],
    "multi-lingual": ["en", "ar", "hi", "zh-hans"],
}

# section comments which use a different code than Stanza
LANGUAGE_ALIASES = {
    "zh": "zh-hans",
}

# A comment which starts a section is a language code alone, or a code
# followed by " -", ":", or " (", such as "sv - swedish", "ta: tamil",
# or "el (Greek)".  Other comments are notes within a section, so a note
# such as "it seems..." is not read as Italian
SECTION_COMMENT = re.compile(r"^([a-z]{2,3}(?:-[a-z]+)?)(?:\s*$|\s+-|:|\s+\()")

def nickname_languages(default_packages_file):
    """
    The languages to check each transformer in TRANSFORMER_NICKNAMES on,
    from the comments which start each section of it
    """
    with open(default_packages_file, encoding="utf-8") as fin:
        source = fin.read()
    block = source[source.index("TRANSFORMER_NICKNAMES = {"):]
    block = block[:block.index("\n}")]
    languages = {}
    current = []
    for line in block.splitlines()[1:]:
        line = line.strip()
        if line.startswith("#"):
            comment = line.lstrip("#").strip()
            if comment in MIXED_SECTIONS:
                current = MIXED_SECTIONS[comment]
                continue
            match = SECTION_COMMENT.match(comment)
            if match:
                lang = match.group(1)
                current = [LANGUAGE_ALIASES.get(lang, lang)]
            continue
        match = re.match(r'"([^"]+)"\s*:', line)
        if match:
            languages[match.group(1)] = list(current)
    return languages

def read_conllu_words(filename, max_sentences=None):
    """
    The words of each sentence in a CoNLL-U file, leaving out the
    multi-word token lines and empty nodes
    """
    sentences = []
    words = []
    with open(filename, encoding="utf-8") as fin:
        for line in fin:
            line = line.rstrip("\n")
            if not line:
                if words:
                    sentences.append(words)
                    words = []
                    if max_sentences is not None and len(sentences) >= max_sentences:
                        break
                continue
            if line.startswith("#"):
                continue
            pieces = line.split("\t")
            if "-" in pieces[0] or "." in pieces[0]:
                continue
            words.append(pieces[1])
    if words and (max_sentences is None or len(sentences) < max_sentences):
        sentences.append(words)
    return sentences

def ud_dev_files(ud_dirs, treebank_to_short_name):
    """
    Map the short name of each UD treebank in ud_dirs to its dev file
    """
    dev_files = {}
    for ud_dir in ud_dirs:
        if not ud_dir or not os.path.isdir(ud_dir):
            continue
        for treebank in sorted(os.listdir(ud_dir)):
            if not treebank.startswith("UD_"):
                continue
            try:
                short_name = treebank_to_short_name(treebank)
            except Exception:
                continue
            if short_name in dev_files:
                continue
            dev = sorted(x for x in os.listdir(os.path.join(ud_dir, treebank)) if x.endswith("-ud-dev.conllu"))
            if dev:
                dev_files[short_name] = os.path.join(ud_dir, treebank, dev[0])
    return dev_files

def find_dev_file(lang, treebank, prepared_dirs, dev_files):
    """
    The first dev file found for a language's default treebank, or None
    """
    if treebank:
        short_name = "%s_%s" % (lang, treebank)
        for prepared_dir in prepared_dirs:
            filename = os.path.join(prepared_dir, "%s.dev.in.conllu" % short_name)
            if os.path.exists(filename):
                return filename
        if short_name in dev_files:
            return dev_files[short_name]
    for short_name in sorted(dev_files):
        if short_name.startswith(lang + "_"):
            return dev_files[short_name]
    return None

def sentence_digest(tokenizer, words):
    """
    A short hash of the piece ids and the word each piece belongs to
    """
    tokenized = tokenizer([words], is_split_into_words=True)
    ids = tokenized["input_ids"][0]
    word_ids = tokenized.word_ids(batch_index=0) if tokenizer.is_fast else None
    return hashlib.sha1(json.dumps([ids, word_ids]).encode("utf-8")).hexdigest()[:16]

def sentence_pieces(tokenizer, words):
    """
    The pieces of a sentence, and the word each piece belongs to
    """
    tokenized = tokenizer([words], is_split_into_words=True)
    ids = tokenized["input_ids"][0]
    pieces = tokenizer.convert_ids_to_tokens(ids)
    word_ids = tokenized.word_ids(batch_index=0) if tokenizer.is_fast else None
    return pieces, ids, word_ids

def dump_model(load_tokenizer, model_name, sentences, keep_pieces=False):
    tokenizer = load_tokenizer(model_name)
    digests = [sentence_digest(tokenizer, words) for words in sentences]
    result = {
        "tokenizer_class": type(tokenizer).__name__,
        "model_max_length": tokenizer.model_max_length,
        "special_token_ids": {name: getattr(tokenizer, name + "_id", None)
                              for name in ("cls_token", "sep_token", "bos_token", "eos_token", "pad_token", "unk_token")},
        "digests": digests,
    }
    if keep_pieces:
        tokenized = [sentence_pieces(tokenizer, words) for words in sentences]
        result["words"] = sentences
        result["pieces"] = [pieces for pieces, _, _ in tokenized]
        result["ids"] = [ids for _, ids, _ in tokenized]
        result["word_ids"] = [word_ids for _, _, word_ids in tokenized]
    return result

def show_difference(a, b, idx, context=6):
    """
    Print the pieces around the first place sentence idx is tokenized differently in two dumps
    """
    first = a["pieces"][idx]
    second = b["pieces"][idx]
    # the same piece can have a different id, such as when a vocab file
    # has the same word twice, so the ids are compared as well
    first_ids = a.get("ids", [first] * (idx + 1))[idx]
    second_ids = b.get("ids", [second] * (idx + 1))[idx]
    position = next((i for i, (x, y, x_id, y_id) in enumerate(zip(first, second, first_ids, second_ids)) if x != y or x_id != y_id),
                    min(len(first), len(second)))
    description = "sentence %d: first difference at piece %d" % (idx, position)
    if position < min(len(first), len(second)) and first[position] == second[position]:
        description += ", the piece %r with id %s vs %s" % (first[position], first_ids[position], second_ids[position])
    word_ids = a["word_ids"][idx] or b["word_ids"][idx]
    if word_ids is not None and position < len(word_ids) and word_ids[position] is not None:
        description += ", in the word %r" % a["words"][idx][word_ids[position]]
    print("    " + description)
    start = max(0, position - context)
    for label, pieces in (("first: ", first), ("second:", second)):
        end = min(len(pieces), position + context)
        print("      %s %s%s%s" % (label, "... " if start > 0 else "", " ".join(pieces[start:end]), " ..." if end < len(pieces) else ""))

def use_stanza_dir(stanza_dir):
    """
    Import Stanza from the checkout in stanza_dir

    If Stanza was already imported, such as by python -m, it has to be
    the one in stanza_dir, as a module can't be imported twice
    """
    stanza_dir = os.path.abspath(os.path.expanduser(stanza_dir))
    if "stanza" in sys.modules:
        imported = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["stanza"].__file__)))
        if imported != stanza_dir:
            raise ValueError("Stanza was already imported from %s, so it can't be imported from --stanza_dir %s.  "
                             "Run this script by its path rather than with python -m to use another checkout" % (imported, stanza_dir))
    sys.path.insert(0, stanza_dir)

def dump(args):
    if args.stanza_dir:
        use_stanza_dir(args.stanza_dir)
    import stanza
    from stanza.models.common.bert_embedding import load_tokenizer
    from stanza.models.common.constant import treebank_to_short_name
    from stanza.resources import default_packages
    from stanza.resources.default_packages import TRANSFORMERS, TRANSFORMER_NICKNAMES, default_treebanks
    from stanza.utils.default_paths import get_default_paths

    stanza_file = os.path.abspath(stanza.__file__)
    print("Using Stanza from %s" % os.path.dirname(stanza_file))
    paths = get_default_paths()
    prepared_dirs = [args.data_dir or paths["POS_DATA_DIR"], paths["DEPPARSE_DATA_DIR"]]
    ud_dirs = [args.ud_dir] if args.ud_dir else [paths.get("UDBASE_GIT"), paths.get("UDBASE")]
    dev_files = ud_dev_files(ud_dirs, treebank_to_short_name)

    models = [] if args.only_models else list(TRANSFORMERS.items())
    for item in args.model:
        lang, model_name = item.split(":", 1)
        models.append((lang, model_name))
    if args.all_nicknames:
        checked = set(model_name for _, model_name in models)
        languages = nickname_languages(default_packages.__file__)
        for model_name in TRANSFORMER_NICKNAMES:
            if model_name in checked:
                continue
            for lang in languages.get(model_name) or ["-"]:
                models.append((lang, model_name))

    if args.dry_run:
        for lang, model_name in models:
            filename = find_dev_file(lang, default_treebanks.get(lang), prepared_dirs, dev_files)
            print("%-8s %-60s %s" % (lang, model_name, filename or "test words"))
        return

    results = {"stanza": os.path.dirname(stanza_file), "models": {}}
    for lang, model_name in models:
        key = "%s %s" % (lang, model_name)
        treebank = default_treebanks.get(lang)
        filename = find_dev_file(lang, treebank, prepared_dirs, dev_files)
        if filename:
            sentences = read_conllu_words(filename, args.max_sentences)
            source = filename
        else:
            sentences = [TEST_WORDS]
            source = "test words"
        try:
            result = dump_model(load_tokenizer, model_name, sentences, args.pieces)
            result["source"] = source
            print("%s: %d sentences from %s" % (key, len(sentences), source))
        except Exception as e:
            result = {"source": source, "error": "%s: %s" % (type(e).__name__, str(e).splitlines()[0][:150] if str(e) else "")}
            print("%s: error: %s" % (key, result["error"]))
        results["models"][key] = result

    with open(args.output, "w", encoding="utf-8") as fout:
        json.dump(results, fout)

# transformers 5 loads these with the class they share with other models
SHARED_TOKENIZER_CLASSES = {
    "ConvBertTokenizer":     "BertTokenizer",
    "DistilBertTokenizer":   "BertTokenizer",
    "ElectraTokenizer":      "BertTokenizer",
    "LayoutLMTokenizer":     "BertTokenizer",
    "MegatronBertTokenizer": "BertTokenizer",
    "MobileBertTokenizer":   "BertTokenizer",
    "SqueezeBertTokenizer":  "BertTokenizer",
    "BartTokenizer":         "RobertaTokenizer",
    "LongformerTokenizer":   "RobertaTokenizer",
}

def class_family(class_name):
    """
    The tokenizer class name without the differences between transformers versions

    transformers 5 dropped the Fast suffix from the class names,
    PreTrainedTokenizerFast became TokenizersBackend, and several
    model types such as ELECTRA load the BERT or RoBERTa class
    """
    if class_name in ("PreTrainedTokenizerFast", "TokenizersBackend"):
        return "TokenizersBackend"
    class_name = class_name.removesuffix("Fast")
    return SHARED_TOKENIZER_CLASSES.get(class_name, class_name)

def compare(args):
    with open(args.first, encoding="utf-8") as fin:
        first = json.load(fin)
    with open(args.second, encoding="utf-8") as fin:
        second = json.load(fin)
    print("first:  %s" % first["stanza"])
    print("second: %s" % second["stanza"])

    keys = sorted(set(first["models"]) | set(second["models"]))
    same = []
    for key in keys:
        if key not in first["models"] or key not in second["models"]:
            print("%s: only in %s" % (key, "first" if key in first["models"] else "second"))
            continue
        a = first["models"][key]
        b = second["models"][key]
        if "error" in a or "error" in b:
            print("%s: error" % key)
            print("  first:  %s" % a.get("error", "loaded"))
            print("  second: %s" % b.get("error", "loaded"))
            continue
        problems = []
        if a["source"] != b["source"]:
            problems.append("different text: %s vs %s" % (a["source"], b["source"]))
        for field in ("model_max_length", "special_token_ids"):
            if a[field] != b[field]:
                problems.append("%s: %s vs %s" % (field, a[field], b[field]))
        # the class only matters through the pieces it produces, which the digests check
        notes = []
        if class_family(a["tokenizer_class"]) != class_family(b["tokenizer_class"]):
            notes.append("tokenizer_class: %s vs %s" % (a["tokenizer_class"], b["tokenizer_class"]))
        differing = [idx for idx, (x, y) in enumerate(zip(a["digests"], b["digests"])) if x != y]
        if differing:
            problems.append("%d of %d sentences tokenized differently, first at sentence %s" %
                            (len(differing), len(a["digests"]), ", ".join(str(idx) for idx in differing[:5])))
        if problems:
            print("%s: DIFFERENT" % key)
            for problem in problems + notes:
                print("  " + problem)
            if differing and "pieces" in a and "pieces" in b:
                for idx in differing[:args.examples]:
                    show_difference(a, b, idx)
        else:
            if notes:
                print("%s: same pieces" % key)
                for note in notes:
                    print("  " + note)
            same.append(key)
    print("%d of %d tokenize identically" % (len(same), len(keys)))
    if args.verbose:
        for key in same:
            print("  same: %s" % key)

def main():
    parser = argparse.ArgumentParser(description="Compare how Stanza tokenizes text for each transformer, between two setups")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dump_parser = subparsers.add_parser("dump", help="Record the tokenization from one setup")
    dump_parser.add_argument("--stanza_dir", default=None, help="The Stanza checkout to import.  Defaults to the one Python finds, such as the current directory with python -m")
    dump_parser.add_argument("--output", default=None, help="Where to write the dump")
    dump_parser.add_argument("--data_dir", default=None, help="Where the POS dev files are.  Defaults to POS_DATA_DIR")
    dump_parser.add_argument("--ud_dir", default=None, help="A directory of UD treebanks to read dev files from.  Defaults to UDBASE_GIT, then UDBASE")
    dump_parser.add_argument("--max_sentences", type=int, default=None, help="Only use this many sentences of each dev set")
    dump_parser.add_argument("--model", action="append", default=[], help="Another transformer to check, as lang:name")
    dump_parser.add_argument("--only_models", action="store_true", help="Only check the --model transformers, not TRANSFORMERS")
    dump_parser.add_argument("--all_nicknames", action="store_true", help="Also check every transformer in TRANSFORMER_NICKNAMES")
    dump_parser.add_argument("--pieces", action="store_true", help="Also keep the pieces of each sentence, so compare can show how they differ.  Best with --only_models, as the dump gets large")
    dump_parser.add_argument("--dry_run", action="store_true", help="List which transformers would be checked on which dev files, without loading them")

    compare_parser = subparsers.add_parser("compare", help="Compare two dumps")
    compare_parser.add_argument("first", help="The first dump, such as from transformers 4 or from dev")
    compare_parser.add_argument("second", help="The second dump, such as from transformers 5 or from a branch")
    compare_parser.add_argument("--verbose", action="store_true", help="Also list the transformers which tokenize identically")
    compare_parser.add_argument("--examples", type=int, default=3, help="How many differing sentences to show, for dumps made with --pieces")

    args = parser.parse_args()
    if args.command == "dump" and not args.dry_run and not args.output:
        parser.error("dump needs --output, unless it is a --dry_run")
    if args.command == "dump":
        dump(args)
    else:
        compare(args)

if __name__ == "__main__":
    main()
