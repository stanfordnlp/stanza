import copy
import json
import math
import logging
import re
from contextlib import contextmanager
import numpy as np
from packaging import version as pkg_version
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_packed_sequence, pack_padded_sequence, pack_sequence, PackedSequence

logger = logging.getLogger('stanza')

BERT_ARGS = {
    "vinai/phobert-base": { "use_fast": True },
    "vinai/phobert-large": { "use_fast": True },
}

# The IndoBERT-lite models are ALBERT models with a BERT WordPiece
# vocab.txt and no tokenizer class in their tokenizer_config.json, so
# AutoTokenizer picks the ALBERT tokenizer from the model type, which
# needs a SentencePiece model they do not have.  Their model card loads
# them with BertTokenizer
BERT_ARGS.update({model_name: { "tokenizer_type": "bert" }
                  for model_name in ("indobenchmark/indobert-lite-base-p1", "indobenchmark/indobert-lite-base-p2",
                                     "indobenchmark/indobert-lite-large-p1", "indobenchmark/indobert-lite-large-p2")})

# The rinna Japanese transformers.  They were pretrained on Japanese
# text, which has no spaces, so the space marker which the tokenizer's
# is_split_into_words puts before each word is left out.  Their model
# card also says to lowercase the text, start each sentence with [CLS],
# and number the positions from 0.  See tokenize_rinna
RINNA_MODELS = ("rinna/japanese-roberta-base",)

SPACE_MARKER = "\u2581"

# The Thai WangchanBERTa transformers.  They were pretrained on
# lowercased, unsegmented Thai text, with each actual space replaced by
# <_>, so there was no space marker between words.
# See tokenize_wangchanberta
WANGCHANBERTA_MODELS = ("airesearch/wangchanberta-base-att-spm-uncased",)
WANGCHANBERTA_SPACE = "<_>"

# How to represent the boundaries between words to the transformer:
#   always: each word is tokenized as if there is a space before it
#   none:   there is no space between words
#   real:   <_> where the text has a space, and nothing between other words
#   both:   <_> where the text has a space, and each word is tokenized as
#           if there is a space before it.  This is how the authors of
#           WangchanBERTa finetuned it for NER
# Each setting other than always is only for WANGCHANBERTA_MODELS
BERT_WORD_SPACING = ("always", "none", "real", "both")
# These need to know which words have a space after them.  See SpacedWord
REAL_WORD_SPACING = ("real", "both")
DEFAULT_BERT_WORD_SPACING = "always"

# Transformers pretrained on lowercased text whose tokenizers keep the
# case of the text, such as the byte-level BPE of a RoBERTa model.
# Capitalized words would become pieces which the transformer rarely or
# never saw while pretraining, so these tokenizers lowercase the text
# first.  See lowercase_input
LOWERCASE_MODELS = ("jkeruotis/LitBERTa-uncased",)

def lowercase_input(tokenizer, model_name):
    """
    Add lowercasing to the start of the tokenizer's normalizer, for the transformers in LOWERCASE_MODELS
    """
    if model_name not in LOWERCASE_MODELS:
        return
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("%s is pretrained on lowercased text, but its tokenizer has no tokenizers backend to lowercase with" % model_name)
    from tokenizers import normalizers

    if backend.normalizer is None:
        backend.normalizer = normalizers.Lowercase()
    else:
        backend.normalizer = normalizers.Sequence([normalizers.Lowercase(), backend.normalizer])

def is_rinna_model(model_name):
    return model_name in RINNA_MODELS

def add_word_spacing_args(parser):
    """
    Add --bert_word_spacing to the argparse for a model which uses a transformer
    """
    parser.add_argument('--bert_word_spacing', type=str, default=DEFAULT_BERT_WORD_SPACING, choices=BERT_WORD_SPACING,
                        help='How to represent word boundaries to the transformer.  always: each word is tokenized as if there is a space before it.  The others are for the Thai WangchanBERTa, and also lowercase the text.  none: no spaces between words.  real: only the actual spaces in the text, to match its pretraining.  both: the actual spaces, along with a space marker before each word.  For NER, real and both need a dataset with SpaceAfter, such as th_lst20-nows.  Default: %(default)s')

def check_word_spacing(model_name, word_spacing):
    """
    Raise a ValueError if this transformer does not support this word_spacing
    """
    if word_spacing not in BERT_WORD_SPACING:
        raise ValueError("Unknown bert_word_spacing %s.  Expected one of: %s" % (word_spacing, " ".join(BERT_WORD_SPACING)))
    if word_spacing != "always" and model_name not in WANGCHANBERTA_MODELS:
        raise ValueError("bert_word_spacing %s is only for %s, not %s" % (word_spacing, " ".join(WANGCHANBERTA_MODELS), model_name))

class SpacedWord(str):
    """
    A word which knows if there is a space after it in the original text

    Otherwise the same as the str, so a sentence with these can be used
    anywhere the text of a sentence is used, and removing words from a
    sentence keeps the spaces of the remaining words.
    """
    def __new__(cls, text, space_after):
        word = super().__new__(cls, text)
        word.space_after = space_after
        return word

def add_real_spaces(args, doc, data, from_token=False):
    """
    If args['bert_word_spacing'] uses the actual spaces, turn the text of each word in data into a SpacedWord

    data: a list of sentences, each a list of words, each a list of fields with the text first.
    The sentences and words are the same as in doc.
    A space inside an MWT does not exist, so only the last word of a token can have a space after it.
    from_token: data has the tokens of each sentence instead of the words, as in NER
    """
    if args.get('bert_word_spacing') not in REAL_WORD_SPACING:
        return
    for sentence, sentence_data in zip(doc.sentences, data):
        if from_token:
            assert len(sentence.tokens) == len(sentence_data)
            for token, token_data in zip(sentence.tokens, sentence_data):
                token_data[0] = SpacedWord(token_data[0], bool(token.spaces_after))
            continue
        assert len(sentence.words) == len(sentence_data)
        word_idx = 0
        for token in sentence.tokens:
            for word in token.words:
                space_after = word is token.words[-1] and bool(token.spaces_after)
                sentence_data[word_idx][0] = SpacedWord(sentence_data[word_idx][0], space_after)
                word_idx += 1

class TextTooLongError(ValueError):
    """
    A text was too long for the underlying model (possibly BERT)
    """
    def __init__(self, length, max_len, line_num, text):
        super().__init__("Found a text of length %d (possibly after tokenizing).  Maximum handled length is %d  Error occurred at line %d" % (length, max_len, line_num))
        self.line_num = line_num
        self.text = text


def update_max_length(model_name, tokenizer):
    # see https://github.com/huggingface/transformers/issues/14561
    if model_name in ('hf-internal-testing/tiny-bert',
                      'google/muril-base-cased',
                      'google/muril-large-cased',
                      'airesearch/wangchanberta-base-att-spm-uncased',
                      'camembert/camembert-large',
                      'hfl/chinese-electra-180g-large-discriminator',
                      'hfl/chinese-macbert-large',
                      'rmihaylov/bert-base-bg',
                      'rmihaylov/bert-base-theseus-bg',
                      'NYTK/electra-small-discriminator-hungarian',
                      'ibm-research/ia-multilingual-original-script-roberta',
                      'ibm-research/ia-multilingual-transliterated-roberta',
                      'AiLab-IMCS-UL/lv-deberta-base',
                      'AiLab-IMCS-UL/lv-roberta-base',
                      'AiLab-IMCS-UL/lvbert',
                      'EMBEDDIA/litlat-bert',
                      ):
        tokenizer.model_max_length = 512


def limit_max_length(model, tokenizer):
    """
    Lower the tokenizer's model_max_length if the model does not have that many positions

    build_cloned_features uses model_max_length to split long sentences.

    RoBERTa style models, including CamemBERT, start counting positions
    from after the padding_idx, so two of their positions are not usable.
    Most have 514 positions to make up for that, but WangchanBERTa has
    512, and so it can only process 510 pieces at once.
    """
    embeddings = getattr(model, "embeddings", None)
    positions = getattr(embeddings, "position_embeddings", None)
    if not isinstance(positions, torch.nn.Embedding):
        return
    max_length = positions.num_embeddings
    if positions.padding_idx is not None:
        max_length -= positions.padding_idx + 1
    if tokenizer.model_max_length > max_length:
        logger.debug("Lowering the maximum length for %s from %d to %d, the number of positions it can use", tokenizer.name_or_path, tokenizer.model_max_length, max_length)
        tokenizer.model_max_length = max_length

def model_file_path(model_name, filename, local_files_only=False):
    """
    The path of a file of the model, downloading it if needed, or None if the model has no such file
    """
    from transformers.utils import cached_file

    return cached_file(model_name, filename, local_files_only=local_files_only,
                       _raise_exceptions_for_missing_entries=False,
                       _raise_exceptions_for_connection_errors=False)

def class_vocab_file_path(tokenizer, model_name, extension, local_files_only=False):
    """
    The path of the vocabulary file which the tokenizer's class reads, such as spiece.model or vocab.txt

    Returns None if the class reads no vocabulary file with that
    extension, or if the model has no such file
    """
    vocab_file = getattr(tokenizer, "vocab_files_names", {}).get("vocab_file")
    if not vocab_file or not vocab_file.endswith(extension):
        return None
    return model_file_path(model_name, vocab_file, local_files_only)

def tokenizer_json_path(model_name, local_files_only=False):
    """
    The path of the model's tokenizer.json, or None if it has none

    This only finds the file, without parsing it.  The tokenizer.json
    of a large vocabulary, such as XLM-R's, is tens of megabytes of JSON.
    """
    return model_file_path(model_name, "tokenizer.json", local_files_only)

def read_tokenizer_json(model_name, local_files_only=False):
    """
    The model's tokenizer.json as a tokenizers.Tokenizer, or None if it has none
    """
    from tokenizers import Tokenizer

    path = tokenizer_json_path(model_name, local_files_only)
    if path is None:
        return None
    return Tokenizer.from_file(path)

def component_state(component):
    """
    The JSON state of one part of a tokenizers.Tokenizer, such as its normalizer or model, or None if it has none

    This serializes only that part, rather than the whole tokenizer
    """
    if component is None:
        return None
    return json.loads(component.__getstate__())

def pre_tokenizer_from_state(state):
    """
    Build a pre-tokenizer from its JSON state
    """
    from tokenizers import Tokenizer

    tokenizer_state = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
                       "normalizer": None, "pre_tokenizer": state, "post_processor": None, "decoder": None,
                       "model": {"type": "WordLevel", "vocab": {}, "unk_token": "[UNK]"}}
    return Tokenizer.from_str(json.dumps(tokenizer_state)).pre_tokenizer

def prefix_space_settings(node):
    """
    Turn on the prefix space in the first ByteLevel or Metaspace step of a pre-tokenizer state

    This does what add_prefix_space=True does for the tokenizer
    classes, so that each word given with is_split_into_words starts
    with a space marker.

    Only the first such step marks where words start.  A later step
    can have another job, such as the ByteLevel step after the
    Metaspace step in AiLab-IMCS-UL/lv-deberta-base, which only
    encodes the bytes, so it is left as it is.  Turning on its prefix
    space would put a bare space piece in front of every piece.  A
    Metaspace with prepend_scheme never is also left as it is.

    Returns a new state, leaving the given one unchanged
    """
    node = copy.deepcopy(node)

    def turn_on(step):
        """
        Turn on the prefix space in the first ByteLevel or Metaspace
        step within step.  Returns True once it has found one
        """
        if isinstance(step, list):
            return any(turn_on(x) for x in step)
        if not isinstance(step, dict):
            return False
        if step.get("type") == "ByteLevel":
            step["add_prefix_space"] = True
            return True
        if step.get("type") == "Metaspace":
            if step.get("prepend_scheme") == "first":
                step["prepend_scheme"] = "always"
            return True
        return any(turn_on(value) for value in step.values())

    turn_on(node)
    return node

def set_prefix_space(backend):
    """
    Turn on the prefix space in the pre-tokenizer of a tokenizers.Tokenizer, in place
    """
    state = component_state(backend.pre_tokenizer)
    if state is not None:
        backend.pre_tokenizer = pre_tokenizer_from_state(prefix_space_settings(state))

def use_tokenizer_json_pipeline(tokenizer, file_tokenizer, model_name):
    """
    Give a loaded tokenizer the normalizer and pre-tokenizer from the model's tokenizer.json

    file_tokenizer is the model's tokenizer.json, as a tokenizers.Tokenizer

    AutoTokenizer builds the tokenizer class named in
    tokenizer_config.json, and in transformers 5 that class builds its
    own normalizer and pre-tokenizer rather than using the ones in
    tokenizer.json.  These can split words differently from
    pretraining.  For example:

      DTAI-KULeuven/robbert-2023-dutch-large names RobertaTokenizer,
      but its tokenizer.json splits words at punctuation before the
      ByteLevel step, which RobertaTokenizer leaves out

      lgessler/microbert-ancient-greek-m names BertTokenizer, but its
      tokenizer.json normalizes with NFD and lowercasing and keeps the
      accents, whereas the BertNormalizer which BertTokenizer builds
      strips them

    The pre-tokenizer from tokenizer.json is used with the prefix space
    turned on.  The normalizer from tokenizer.json is used as well,
    unless both it and the class's normalizer are BertNormalizers, in
    which case the class's is kept, as it follows tokenizer_config.json
    settings such as do_lower_case.  This is how the tokenizer classes
    in transformers 4 used tokenizer.json.  The special tokens and other
    settings come from the tokenizer class.

    The tokenizer is left as it is if it has no tokenizers backend, or
    if the tokenizer.json has no pre-tokenizer.  Some tokenizer.json
    files, such as those of LLaMA 2 models, mark spaces in the
    normalizer and have no pre-tokenizer, which only works with the
    normalizer and pre-tokenizer from the same place.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or file_tokenizer.pre_tokenizer is None:
        return
    set_prefix_space(file_tokenizer)
    previous = {"normalizer": component_state(backend.normalizer),
                "pre_tokenizer": component_state(backend.pre_tokenizer)}

    backend.pre_tokenizer = file_tokenizer.pre_tokenizer
    file_normalizer = component_state(file_tokenizer.normalizer)
    class_normalizer = previous["normalizer"]
    both_bert = (file_normalizer is not None and class_normalizer is not None and
                 file_normalizer.get("type") == "BertNormalizer" and class_normalizer.get("type") == "BertNormalizer")
    if not both_bert:
        backend.normalizer = file_tokenizer.normalizer

    current = {"normalizer": component_state(backend.normalizer),
               "pre_tokenizer": component_state(backend.pre_tokenizer)}
    for part in ("normalizer", "pre_tokenizer"):
        if current[part] != previous[part]:
            logger.debug("Using the %s from tokenizer.json for %s in place of the one from its tokenizer class", part, model_name)

def load_tokenizer_json(model_name, tokenizer_kwargs=None, local_files_only=False):
    """
    Build the tokenizer from the model's tokenizer.json as written,
    except that each word gets a prefix space

    TokenizersBackend reads tokenizer.json directly in transformers 5,
    whatever class tokenizer_config.json names.  In transformers 4, the
    same class is PreTrainedTokenizerFast.  It does not take
    add_prefix_space, so the prefix space is set in the pre-tokenizer
    here instead.
    """
    try:
        from transformers import TokenizersBackend
    except ImportError:
        from transformers import PreTrainedTokenizerFast as TokenizersBackend

    backend_args = dict(tokenizer_kwargs) if tokenizer_kwargs else dict()
    backend_args['local_files_only'] = local_files_only
    tokenizer = TokenizersBackend.from_pretrained(model_name, **backend_args)
    set_prefix_space(tokenizer.backend_tokenizer)
    return tokenizer

def read_sentencepiece_model(tokenizer, model_name, local_files_only=False):
    """
    The SentencePiece model file a tokenizer class reads, as a ModelProto, or None if the model has none
    """
    path = class_vocab_file_path(tokenizer, model_name, ".model", local_files_only)
    if path is None:
        return None
    from transformers.convert_slow_tokenizer import import_protobuf

    proto = import_protobuf().ModelProto()
    with open(path, "rb") as fin:
        proto.ParseFromString(fin.read())
    return proto

def sentencepiece_bpe_merges(vocab, scores):
    """
    The merges of a SentencePiece BPE model, in the order they are applied

    A SentencePiece BPE model keeps its pieces with a score for each,
    which is higher for pieces merged earlier, rather than a list of
    merges.  Each way of splitting a piece into two pieces which are
    both in the vocabulary is a merge, ranked by the score of the piece
    it builds.

    vocab maps each piece to its id, and scores is a list of (piece, score)
    """
    merges = []
    for piece, score in scores:
        splits = [(piece[:idx], piece[idx:]) for idx in range(1, len(piece))
                  if piece[:idx] in vocab and piece[idx:] in vocab]
        splits.sort(key=lambda split: (vocab[split[0]], vocab[split[1]]))
        merges.extend((score, left, right) for left, right in splits)
    # sorting is stable, so merges with the same score keep the order of the ids
    merges.sort(key=lambda merge: (merge[0], len(merge[1]), len(merge[2])), reverse=True)
    return [(left, right) for _, left, right in merges]

def use_sentencepiece_model_type(tokenizer, model_state, model_name, local_files_only=False):
    """
    Rebuild a tokenizer's Unigram model as BPE if its SentencePiece model is a BPE model

    SentencePiece models are either Unigram or BPE models.  As of
    transformers 5.27.1, tokenizer classes such as AlbertTokenizer build
    a Unigram model, regardless of which kind the SentencePiece model
    says it is.
    With the scores of a BPE model, a Unigram model splits words into
    much smaller pieces than the SentencePiece model does, such as
    KBLab/albert-base-swedish-cased-alpha, which splits "Ett" into
    "▁E tt" rather than keeping "▁Ett" whole.

    The BPE model uses the same pieces and ids as the Unigram model,
    with the merges ranked by the scores in the SentencePiece model, so
    that it splits words the same way SentencePiece does.  The user
    defined symbols of the SentencePiece model become added tokens, as
    in transformers 4, which keeps them whole.  For example, a word
    which is only "." is the piece "." rather than "▁ ." when "." is
    a user defined symbol.

    model_state is the JSON state of the tokenizer's Unigram model.
    Returns True if the model was rebuilt as BPE.

    See https://github.com/huggingface/transformers/issues/52182
    """
    proto = read_sentencepiece_model(tokenizer, model_name, local_files_only)
    # model_type 2 is BPE in the SentencePiece model proto
    if proto is None or proto.trainer_spec.model_type != 2:
        return False

    from tokenizers.models import BPE

    backend = tokenizer.backend_tokenizer

    scores = [(piece, score) for piece, score in model_state["vocab"]]
    vocab = {piece: idx for idx, (piece, _) in enumerate(scores)}
    merges = sentencepiece_bpe_merges(vocab, scores)
    backend.model = BPE(vocab, merges, unk_token=proto.trainer_spec.unk_piece, fuse_unk=True,
                        byte_fallback=proto.trainer_spec.byte_fallback, dropout=None)
    # type 4 is USER_DEFINED in the SentencePiece model proto
    user_defined = [piece.piece for piece in proto.pieces if piece.type == 4]
    if user_defined:
        from tokenizers import AddedToken
        tokenizer.add_tokens([AddedToken(piece, normalized=False, special=False) for piece in user_defined])
    logger.debug("Rebuilt the tokenizer for %s as a BPE model, as its SentencePiece model is a BPE model", model_name)
    return True

def use_unk_token_id(tokenizer, model_state, model_name):
    """
    Make a tokenizer's Unigram model use the id of its unk_token for unknown pieces

    As of transformers 5.27.1, some tokenizer classes build their Unigram
    model with a fixed unknown id rather than the id of the unk_token in the
    model's vocabulary.  T5Tokenizer and RemBertTokenizer use id 2.
    rinna/japanese-roberta-base has <unk> at id 0 and </s> at id 2, so
    words with unknown characters, such as "ED" and "CPU", get </s> in
    place of <unk>.  The tokenizer's unk_token_id is still correct, so
    the Unigram model is rebuilt with it.

    model_state is the JSON state of the tokenizer's Unigram model.

    See https://github.com/huggingface/transformers/issues/50851
    """
    if tokenizer.unk_token_id is None or model_state.get("unk_id") == tokenizer.unk_token_id:
        return

    from tokenizers.models import Unigram

    vocab = [(piece, score) for piece, score in model_state["vocab"]]
    if tokenizer.unk_token_id >= len(vocab) or vocab[tokenizer.unk_token_id][0] != tokenizer.unk_token:
        return
    backend = tokenizer.backend_tokenizer
    logger.debug("The tokenizer for %s uses id %s for unknown pieces rather than the id of %s, %d.  Rebuilding its Unigram model with id %d",
                 model_name, model_state.get("unk_id"), tokenizer.unk_token, tokenizer.unk_token_id, tokenizer.unk_token_id)
    backend.model = Unigram(vocab, unk_id=tokenizer.unk_token_id, byte_fallback=model_state.get("byte_fallback", False))

def read_vocab_txt(tokenizer, model_name, local_files_only=False):
    """
    The WordPiece vocabulary file a tokenizer class reads, as a dict from each line to its line number, or None if the model has none

    Only the newline is removed from each line.  A few vocabularies
    have pieces which end in other whitespace, such as the no-break
    spaces in google/muril-base-cased
    """
    path = class_vocab_file_path(tokenizer, model_name, ".txt", local_files_only)
    if path is None:
        return None
    vocab = {}
    with open(path, encoding="utf-8") as fin:
        for idx, line in enumerate(fin):
            vocab[line.rstrip("\n")] = idx
    return vocab

def use_vocab_txt_lines(tokenizer, model_state, model_name, local_files_only=False):
    """
    Rebuild a tokenizer's WordPiece model from the lines of its vocab.txt if its vocabulary differs from them

    As of transformers 5.27.1, BertTokenizer gives the path of vocab.txt
    to the WordPiece model of the tokenizers library, which strips whitespace
    from both ends of each line.  google/muril-base-cased has pieces
    such as "छ\u202f" and "ସମୂହ\xa0", which become "छ" and "ସମୂହ" and
    take the place of those pieces, so the words get the ids of pieces
    the transformer saw much less often.  The vocabulary here is read
    with only the newline removed from each line, so each piece keeps
    its own id.

    model_state is the JSON state of the tokenizer's WordPiece model.

    See https://github.com/huggingface/transformers/issues/52187
    """
    vocab = read_vocab_txt(tokenizer, model_name, local_files_only)
    if vocab is None or vocab == model_state.get("vocab"):
        return

    from tokenizers.models import WordPiece

    backend = tokenizer.backend_tokenizer

    logger.debug("The WordPiece vocabulary of %s differs from the lines of its vocab.txt.  Rebuilding it from vocab.txt", model_name)
    backend.model = WordPiece(vocab, unk_token=model_state["unk_token"],
                              continuing_subword_prefix=model_state.get("continuing_subword_prefix", "##"),
                              max_input_chars_per_word=model_state.get("max_input_chars_per_word", 100))

def repair_vocab_file_model(tokenizer, model_name, local_files_only=False):
    """
    Repair the model of a tokenizer which its class built from vocabulary files rather than a tokenizer.json

    As of transformers 5.27.1, tokenizer classes build their model from
    files such as spiece.model and vocab.txt in ways which can differ
    from the files.  The model's state is read once, and the repair for
    its type is applied:

      Unigram: rebuilt as BPE if the SentencePiece model is a BPE
      model, otherwise given the id of the unk_token for unknown pieces

      WordPiece: rebuilt from the lines of vocab.txt

    Only for tokenizers without a tokenizer.json, which already
    describes the model exactly as it was saved.  Each repair checks for
    its problem first, so a model which transformers builds correctly
    is left as it is.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return
    model_state = component_state(backend.model)
    model_type = model_state.get("type")
    if model_type == "Unigram":
        if not use_sentencepiece_model_type(tokenizer, model_state, model_name, local_files_only):
            use_unk_token_id(tokenizer, model_state, model_name)
    elif model_type == "WordPiece":
        use_vocab_txt_lines(tokenizer, model_state, model_name, local_files_only)

class GatedTransformerError(OSError):
    """
    A transformer is gated on HuggingFace, and the current user cannot download it

    Gated models need a HuggingFace account which has accepted the
    model's terms, and a login or token for that account
    """
    def __init__(self, model_name):
        super().__init__(("%s is a gated model on HuggingFace.  To download it, you need a HuggingFace account which has accepted its terms:\n"
                          "  1. Log in to https://huggingface.co and accept the model's terms at https://huggingface.co/%s\n"
                          "  2. Log in on this machine with `hf auth login`, or set the HF_TOKEN environment variable to an access token for that account\n"
                          "Then load the model again") % (model_name, model_name))
        self.model_name = model_name

def is_gated_repo_error(error):
    """
    Whether an error, or any error it was raised from, is a huggingface_hub GatedRepoError

    transformers turns a GatedRepoError into an OSError raised from it,
    so this follows the chain of causes rather than checking messages
    """
    from huggingface_hub.utils import GatedRepoError

    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, GatedRepoError):
            return True
        seen.add(id(error))
        error = error.__cause__ if error.__cause__ is not None else error.__context__
    return False

@contextmanager
def explain_gated_repo(model_name):
    """
    Raise a GatedTransformerError if loading model_name fails because it is gated
    """
    try:
        yield
    except GatedTransformerError:
        raise
    except Exception as e:
        if is_gated_repo_error(e):
            raise GatedTransformerError(model_name) from e
        raise

def load_tokenizer(model_name, tokenizer_kwargs=None, local_files_only=False):
    if model_name:
        # note that use_fast is the default
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise ImportError("Please install transformers library for BERT support! Try `pip install transformers`.")
        bert_args = dict(BERT_ARGS.get(model_name, dict()))
        if not model_name.startswith("vinai/phobert"):
            bert_args["add_prefix_space"] = True
        if tokenizer_kwargs:
            bert_args.update(tokenizer_kwargs)
        bert_args['local_files_only'] = local_files_only
        try:
            with explain_gated_repo(model_name):
                bert_tokenizer = AutoTokenizer.from_pretrained(model_name, **bert_args)
        except (ValueError, TypeError) as e:
            # The vocabulary in tokenizer.json might not fit the class
            # named in tokenizer_config.json, such as the BPE
            # vocabularies of the sloberta models, which are named as
            # CamembertTokenizer, and of EMBEDDIA/litlat-bert, which is
            # named as XLMRobertaTokenizer.  Depending on the class,
            # building it fails with a ValueError or a TypeError.
            # see https://github.com/huggingface/transformers/issues/44488
            if tokenizer_json_path(model_name, local_files_only) is None:
                raise
            logger.debug("Could not build the tokenizer class named for %s (%s).  Building it from its tokenizer.json instead", model_name, e)
            bert_tokenizer = load_tokenizer_json(model_name, tokenizer_kwargs, local_files_only)
        else:
            # A model with a tokenizer.json gets the pipeline written
            # there.  A model without one gets the model its class
            # built from the vocabulary files repaired where needed.
            file_tokenizer = read_tokenizer_json(model_name, local_files_only)
            if file_tokenizer is not None:
                use_tokenizer_json_pipeline(bert_tokenizer, file_tokenizer, model_name)
            else:
                repair_vocab_file_model(bert_tokenizer, model_name, local_files_only)
        lowercase_input(bert_tokenizer, model_name)
        # transformers 5.27.1 builds a tokenizer even when the model has no
        # vocabulary file for its tokenizer class, such as
        # altsoph/bert-base-ancientgreek-uncased, which has no tokenizer
        # files at all.  It has only the special tokens, so every word
        # would become an unknown token
        if len(bert_tokenizer) <= len(bert_tokenizer.all_special_tokens):
            raise OSError("The tokenizer for %s has no vocabulary besides its special tokens.  "
                          "Its files on HuggingFace probably do not include a vocabulary for its tokenizer class %s, "
                          "such as vocab.txt or tokenizer.json" % (model_name, type(bert_tokenizer).__name__))
        update_max_length(model_name, bert_tokenizer)
        if model_name == 'princeton-nlp/Sheared-LLaMA-1.3B':
            bert_tokenizer.pad_token = bert_tokenizer.eos_token
            logger.debug("Tokenizer does not have a pad_token - setting to %s (%s)", bert_tokenizer.pad_token, bert_tokenizer.eos_token)
        if model_name in ('rmihaylov/bert-base-bg', 'rmihaylov/bert-base-theseus-bg'):
            if max(bert_tokenizer.added_tokens_decoder.keys()) > bert_tokenizer.vocab_size:
                logger.debug("Tokenizer for %s has a bug in its pad/unk tokens, in that they are outside the embedding range of the tokenizer.  tokenizer.vocab_size %s, tokenizer.added_tokens_decoder %s - fixing the pad_token and unk_token by setting them to match mask_token (%s)", model_name, bert_tokenizer.vocab_size, bert_tokenizer.added_tokens_decoder, bert_tokenizer.mask_token)
                bert_tokenizer.pad_token = bert_tokenizer.mask_token
                bert_tokenizer.unk_token = bert_tokenizer.mask_token
        return bert_tokenizer
    return None

def load_bert(model_name, tokenizer_kwargs=None, local_files_only=False, enable_gradient_checkpointing=False):
    if model_name:
        # such as: "vinai/phobert-base"
        try:
            import transformers
            from transformers import AutoModel
        except ImportError:
            raise ImportError("Please install transformers library for BERT support! Try `pip install transformers`.")
        # Hub kernels replace some of the model's layers, such as GELU on
        # CUDA, with compiled kernels downloaded from the HuggingFace Hub,
        # both when the model is loaded and whenever it switches between
        # train and eval mode.  That makes training depend on whichever
        # kernel the Hub serves, needs Hub access during training, and the
        # kernels library adds a root logging handler, which doubles every
        # line from our logger.
        # Recent versions of transformers turn them on by default, so we
        # turn them off.  from_pretrained accepts use_kernels starting
        # with transformers 4.53.0.
        model_kwargs = {}
        if pkg_version.parse(transformers.__version__) >= pkg_version.parse("4.53.0"):
            model_kwargs["use_kernels"] = False
        with explain_gated_repo(model_name):
            bert_model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only, **model_kwargs)
        bert_tokenizer = load_tokenizer(model_name, tokenizer_kwargs=tokenizer_kwargs, local_files_only=local_files_only)
        limit_max_length(bert_model, bert_tokenizer)
        if enable_gradient_checkpointing:
            bert_model.gradient_checkpointing_enable()
            # not all versions will enable input grads
            # in which case some versions of peft might think the model
            # doesn't need grads and winds up not finetuning anything
            # enabling it ourselves here prevents that from happening
            bert_model.enable_input_require_grads()
        return bert_model, bert_tokenizer
    return None, None

def tokenize_manual(model_name, sent, tokenizer):
    """
    Tokenize a sentence manually, using for checking long sentences and PHOBert.
    """
    #replace \xa0 or whatever the space character is by _ since PhoBERT expects _ between syllables
    tokenized = [word.replace("\xa0","_").replace(" ", "_") for word in sent] if model_name.startswith("vinai/phobert") else [word.replace("\xa0"," ") for word in sent]

    #concatenate to a sentence
    sentence = ' '.join(tokenized)

    #tokenize using AutoTokenizer PhoBERT
    tokenized = tokenizer.tokenize(sentence)

    #convert tokens to ids
    sent_ids = tokenizer.convert_tokens_to_ids(tokenized)

    #add start and end tokens to sent_ids
    tokenized_sent = [tokenizer.bos_token_id] + sent_ids + [tokenizer.eos_token_id]

    return tokenized, tokenized_sent

def filter_data(model_name, data, tokenizer = None, log_level=logging.DEBUG):
    """
    Filter out the (NER, POS) data that is too long for BERT model.
    """
    if tokenizer is None:
        tokenizer = load_tokenizer(model_name) 
    filtered_data = []
    #eliminate all the sentences that are too long for bert model
    for sent in data:
        sentence = [word if isinstance(word, str) else word[0] for word in sent]
        _, tokenized_sent = tokenize_manual(model_name, sentence, tokenizer)
        
        if len(tokenized_sent) > tokenizer.model_max_length - 2:
            continue

        filtered_data.append(sent)

    logger.log(log_level, "Eliminated %d of %d datapoints because their length is over maximum size of BERT model.", (len(data)-len(filtered_data)), len(data))
    
    return filtered_data

def needs_length_filter(model_name):
    """
    TODO: we were lazy and didn't implement any form of length fudging for models other than bert/roberta/electra
    """
    if 'bart' in model_name or 'xlnet' in model_name:
        return True
    if model_name.startswith("vinai/phobert"):
        return True
    return False

def run_transformer(model, detach, *args, **kwargs):
    """
    Call the transformer, with no gradients tracked if detach is set

    Callers apply the bert_layer_mix to the result outside of this call,
    so the mix still gets trained when the transformer itself is not.
    """
    if detach:
        with torch.no_grad():
            return model(*args, **kwargs)
    return model(*args, **kwargs)

def cloned_feature(feature, detach=True, bert_layer_mix=None):
    """
    Clone & detach the feature, averaging the last N layers (or averaging -2,-3,-4 if not specified)

    averaging 3 of the last 4 layers worked well for non-VI languages.
    otherwise, can pass in a torch.Linear (without bias) for a weighted average
    """
    # in most cases, need to call with features.hidden_states
    # bartpho is different - it has features.decoder_hidden_states
    # feature[2] is the same for bert, but it didn't work for
    # older versions of transformers for xlnet
    if bert_layer_mix is not None:
        N = bert_layer_mix.in_features
        layers = feature[-N:]
    else:
        layers = feature[-4:-1]  # legacy: average of last 3 layers

    if detach:
        layers = [f.clone().detach() for f in layers]

    if bert_layer_mix is not None:
        uniform = sum(layers) / N
        weighted = sum(w * f for w, f in zip(bert_layer_mix.weight[0], layers))
        return uniform + weighted
    else:
        # this was a historical miscounting
        # probably no models still use it anyway
        return sum(layers) / 4

def extract_bart_word_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach=True, bert_layer_mix=None):
    """
    Handles vi-bart.  May need testing before using on other bart

    https://github.com/VinAIResearch/BARTpho
    """
    processed = [] # final product, returns the list of list of word representation

    sentences = [" ".join([word.replace(" ", "_") for word in sentence]) for sentence in data]
    tokenized = tokenizer(sentences, return_tensors='pt', padding=True, return_attention_mask=True)
    input_ids = tokenized['input_ids'].to(device)
    attention_mask = tokenized['attention_mask'].to(device)

    for i in range(int(math.ceil(len(sentences)/128))):
        start_sentence = i * 128
        end_sentence = min(start_sentence + 128, len(sentences))
        input_ids = input_ids[start_sentence:end_sentence]
        attention_mask = attention_mask[start_sentence:end_sentence]

        features = run_transformer(model, detach, input_ids, attention_mask=attention_mask, output_hidden_states=True)
        features = cloned_feature(features.decoder_hidden_states, detach, bert_layer_mix)

        for feature, sentence in zip(features, data):
            # +2 for the endpoints
            feature = feature[:len(sentence)+2]
            if not keep_endpoints:
                feature = feature[1:-1]
            processed.append(feature)

    return processed

def extract_phobert_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach=True, bert_layer_mix=None):
    """
    Extract transformer embeddings using a method specifically for phobert

    Since phobert doesn't have the is_split_into_words / tokenized.word_ids(batch_index=0)
    capability, we instead look for @@ to denote a continued token.
    data: list of list of string (the text tokens)
    """
    processed = [] # final product, returns the list of list of word representation
    tokenized_sents = [] # list of sentences, each is a torch tensor with start and end token
    list_tokenized = [] # list of tokenized sentences from phobert
    for idx, sent in enumerate(data):

        tokenized, tokenized_sent = tokenize_manual(model_name, sent, tokenizer)

        #add tokenized to list_tokenzied for later checking
        list_tokenized.append(tokenized)

        if len(tokenized_sent) > tokenizer.model_max_length:
            logger.error("Invalid size, max size: %d, got %d %s", tokenizer.model_max_length, len(tokenized_sent), data[idx])
            raise TextTooLongError(len(tokenized_sent), tokenizer.model_max_length, idx, " ".join(data[idx]))

        #add to tokenized_sents
        tokenized_sents.append(torch.tensor(tokenized_sent).detach())

        processed_sent = []
        processed.append(processed_sent)

        # done loading bert emb

    size = len(tokenized_sents)

    #padding the inputs
    tokenized_sents_padded = torch.nn.utils.rnn.pad_sequence(tokenized_sents,batch_first=True,padding_value=tokenizer.pad_token_id)

    features = []

    # Feed into PhoBERT 128 at a time in a batch fashion. In testing, the loop was
    # run only 1 time as the batch size for the outer model was less than that
    # (30 for conparser, for example)
    for i in range(int(math.ceil(size/128))):
        padded_input = tokenized_sents_padded[128*i:128*i+128]
        start_sentence = i * 128
        end_sentence = start_sentence + padded_input.shape[0]
        attention_mask = torch.zeros(end_sentence - start_sentence, padded_input.shape[1], device=device)
        for sent_idx, sent in enumerate(tokenized_sents[start_sentence:end_sentence]):
            attention_mask[sent_idx, :len(sent)] = 1
        if detach:
            # TODO: is the clone().detach() necessary?
            padded_input = padded_input.clone().detach()
        feature = run_transformer(model, detach, padded_input.to(device), attention_mask=attention_mask, output_hidden_states=True)
        features += cloned_feature(feature.hidden_states, detach, bert_layer_mix)

    assert len(features)==size
    assert len(features)==len(processed)

    #process the output
    # this takes the vector of the first piece of each word: a piece
    # ending in @@ continues into the next piece, so a word starts at
    # the first piece and at each piece after one which does not end in @@
    # (the other extraction methods take the last piece of each word)
    # idx2+1 compensates for the start token at the start of a sentence
    offsets = [[idx2+1 for idx2, _ in enumerate(list_tokenized[idx]) if (idx2 > 0 and not list_tokenized[idx][idx2-1].endswith("@@")) or (idx2==0)]
                for idx, sent in enumerate(processed)]
    if keep_endpoints:
        # [0] and [-1] grab the start and end representations as well
        offsets = [[0] + off + [-1] for off in offsets]
    processed = [feature[offset] for feature, offset in zip(features, offsets)]

    # This is a list of tensors
    # Each tensor holds the representation of a sentence extracted from phobert
    return processed

BAD_TOKENIZERS = ('bert-base-german-cased',
                  # the dbmdz tokenizers turn one or more types of characters into empty words
                  # for example, from PoSTWITA:
                  #   ewww 󾓺 — in viaggio Roma
                  # the character which may not be rendering properly is 0xFE4FA
                  # https://github.com/dbmdz/berts/issues/48
                  'dbmdz/bert-base-german-cased',
                  'dbmdz/bert-base-italian-xxl-cased',
                  'dbmdz/bert-base-italian-cased',
                  'dbmdz/electra-base-italian-xxl-cased-discriminator',
                  # each of these (perhaps using similar tokenizers?)
                  # does not digest the script-flip-mark \u200f
                  'avichr/heBERT',
                  'onlplab/alephbert-base',
                  'imvladikon/alephbertgimmel-base-512',
                  # these indonesian models fail on a sentence in the Indonesian GSD dataset:
                  # 'Tak', 'dapat', 'disangkal', 'jika', '\u200e', 'kemenangan', ...
                  # weirdly some other indonesian models (even by the same group) don't have that problem
                  'cahya/bert-base-indonesian-1.5G',
                  'indolem/indobert-base-uncased',
                  'google/muril-base-cased',
                  'l3cube-pune/marathi-roberta')

def fix_blank_tokens(tokenizer, data):
    """Patch bert tokenizers with missing characters

    There is an issue that some tokenizers (so far the German ones identified above)
    tokenize soft hyphens or other unknown characters into nothing
    If an entire word is tokenized as a soft hyphen, this means the tokenizer
    simply vaporizes that word.  The result is we're missing an embedding for
    an entire word we wanted to use.

    The solution we take here is to look for any words which get vaporized
    in such a manner, eg `len(token) == 2`, and replace it with a regular "-"

    Actually, recently we have found that even the Bert / Electra tokenizer
    can do this in the case of "words" which are one special character long,
    so the easiest thing to do is just always run this function
    """
    new_data = []
    for sentence in data:
        tokenized = tokenizer(sentence, is_split_into_words=False).input_ids
        new_sentence = [word if len(token) > 2 else "-" for word, token in zip(sentence, tokenized)]
        new_data.append(new_sentence)
    return new_data

def extract_llama_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach=True, bert_layer_mix=None):
    # will calculate attention masks ourselves later
    tokenized = tokenizer(data, is_split_into_words=True, return_offsets_mapping=False, return_attention_mask=False)

    list_offsets = []
    for idx in range(len(data)):
        converted_offsets = convert_to_position_list(data[idx], tokenized.word_ids(batch_index=idx))
        list_offsets.append(converted_offsets)

    if any(any(x is None for x in converted_offsets) for converted_offsets in list_offsets):
        raise ValueError("OOPS, hit None when preparing to use transformer at idx {}\ndata[idx]: {}\nlist_offsets[idx]: {}\ntokenizer output: {}".format(idx, data[idx], list_offsets[idx], tokenized))

    features = []
    for i in range(int(math.ceil(len(data)/128))):
        id_rows = [id_row + [tokenizer.eos_token_id] for id_row in tokenized['input_ids'][128*i:128*i+128]]
        max_id_len = max(len(x) for x in id_rows)
        attention_tensor = torch.zeros((len(id_rows), max_id_len), dtype=torch.long, device=device)
        for idx, id_row in enumerate(id_rows):
            attention_tensor[idx, :len(id_row)] = 1
            if len(id_row) < max_id_len:
                # actually this value doesn't matter... autoregressive
                id_row.extend([0] * (max_id_len - len(id_row)))
        id_tensor = torch.tensor(id_rows, device=device)

        features += build_cloned_features(model, tokenizer, attention_tensor, id_tensor, detach, bert_layer_mix, device)

    processed = []
    #process the output
    if not keep_endpoints:
        #remove the bos and eos tokens
        list_offsets = [sent[1:-1] for sent in list_offsets]
    for feature, offsets in zip(features, list_offsets):
        new_sent = feature[offsets]
        processed.append(new_sent)

    return processed


def extract_xlnet_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach=True, bert_layer_mix=None):
    # using attention masks makes contextual embeddings much more useful for downstream tasks
    tokenized = tokenizer(data, is_split_into_words=True, return_offsets_mapping=False, return_attention_mask=False)
    #tokenized = tokenizer(data, padding="longest", is_split_into_words=True, return_offsets_mapping=False, return_attention_mask=True)

    list_offsets = [[None] * (len(sentence)+2) for sentence in data]
    for idx in range(len(data)):
        offsets = tokenized.word_ids(batch_index=idx)
        list_offsets[idx][0] = 0
        for pos, offset in enumerate(offsets):
            if offset is None:
                break
            # this uses the last token piece for any offset by overwriting the previous value
            # this will be one token earlier
            # we will add a <pad> to the start of each sentence for the endpoints
            list_offsets[idx][offset+1] = pos + 1
        list_offsets[idx][-1] = list_offsets[idx][-2] + 1
        if any(x is None for x in list_offsets[idx]):
            raise ValueError("OOPS, hit None when preparing to use Bert\ndata[idx]: {}\noffsets: {}\nlist_offsets[idx]: {}".format(data[idx], offsets, list_offsets[idx], tokenized))

        if len(offsets) > tokenizer.model_max_length - 2:
            logger.error("Invalid size, max size: %d, got %d %s", tokenizer.model_max_length, len(offsets), data[idx])
            raise TextTooLongError(len(offsets), tokenizer.model_max_length, idx, " ".join(data[idx]))

    features = []
    for i in range(int(math.ceil(len(data)/128))):
        # TODO: find a suitable representation for attention masks for xlnet
        # xlnet base on WSJ:
        # sep_token_id at beginning, cls_token_id at end:     0.9441
        # bos_token_id at beginning, eos_token_id at end:     0.9463
        # bos_token_id at beginning, sep_token_id at end:     0.9459
        # bos_token_id at beginning, cls_token_id at end:     0.9457
        # bos_token_id at beginning, sep/cls at end:          0.9454
        # use the xlnet tokenization with words at end,
        # begin token is last pad, end token is sep, no mask: 0.9463
        # same, but with masks:                               0.9440
        input_ids = [[tokenizer.bos_token_id] + x[:-2] + [tokenizer.eos_token_id] for x in tokenized['input_ids'][128*i:128*i+128]]
        max_len = max(len(x) for x in input_ids)
        attention_mask = torch.zeros(len(input_ids), max_len, dtype=torch.long, device=device)
        for idx, input_row in enumerate(input_ids):
            attention_mask[idx, :len(input_row)] = 1
            if len(input_row) < max_len:
                input_row.extend([tokenizer.pad_token_id] * (max_len - len(input_row)))
        id_tensor = torch.tensor(input_ids, device=device)
        feature = run_transformer(model, detach, id_tensor, attention_mask=attention_mask, output_hidden_states=True)
        # feature[2] is the same for bert, but it didn't work for
        # older versions of transformers for xlnet
        # feature = feature[2]
        features += cloned_feature(feature.hidden_states, detach, bert_layer_mix)

    processed = []
    #process the output
    if not keep_endpoints:
        #remove the bos and eos tokens
        list_offsets = [sent[1:-1] for sent in list_offsets]
    for feature, offsets in zip(features, list_offsets):
        new_sent = feature[offsets]
        processed.append(new_sent)

    return processed

def build_cloned_features(model, tokenizer, attention_tensor, id_tensor, detach, bert_layer_mix, device, position_zero=False):
    """
    Extract an embedding from the given transformer for a certain attention mask and tokens range

    In the event that the tokens are longer than the max length
    supported by the model, the range is split up into overlapping
    sections and the overlapping pieces are connected.  No idea if
    this is actually any good, but at least it returns something
    instead of horribly failing

    TODO: at least two upgrades are very relevant
      1) cut off some overlap at the end as well
      2) use this on the phobert, bart, and xln versions as well

    If position_zero, the position ids of each section start from 0
    """
    def position_kwargs(ids):
        if not position_zero:
            return {}
        return {"position_ids": torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1)}

    if attention_tensor.shape[1] <= tokenizer.model_max_length:
        features = run_transformer(model, detach, id_tensor, attention_mask=attention_tensor, output_hidden_states=True, **position_kwargs(id_tensor))
        features = cloned_feature(features.hidden_states, detach, bert_layer_mix)
        return features

    slices = []
    slice_len = max(tokenizer.model_max_length - 20, tokenizer.model_max_length // 2)
    prefix_len = tokenizer.model_max_length - slice_len
    if slice_len < 5:
        raise RuntimeError("Really tiny tokenizer!")
    remaining_attention = attention_tensor
    remaining_ids = id_tensor
    while True:
        attention_slice = remaining_attention[:, :tokenizer.model_max_length]
        id_slice = remaining_ids[:, :tokenizer.model_max_length]
        features = run_transformer(model, detach, id_slice, attention_mask=attention_slice, output_hidden_states=True, **position_kwargs(id_slice))
        features = cloned_feature(features.hidden_states, detach, bert_layer_mix)
        if len(slices) > 0:
            features = features[:, prefix_len:, :]
        slices.append(features)
        if remaining_attention.shape[1] <= tokenizer.model_max_length:
            break
        remaining_attention = remaining_attention[:, slice_len:]
        remaining_ids = remaining_ids[:, slice_len:]
    slices = torch.cat(slices, axis=1)
    return slices


class WordTokenized:
    """
    Padded input ids and attention masks, along with the word id of each piece

    Has the parts of a transformers BatchEncoding which extract_base_embeddings uses
    """
    def __init__(self, input_ids, word_ids, pad_id):
        length = max(len(ids) for ids in input_ids)
        self.data = {
            'input_ids': [ids + [pad_id] * (length - len(ids)) for ids in input_ids],
            'attention_mask': [[1] * len(ids) + [0] * (length - len(ids)) for ids in input_ids],
        }
        self.sentence_word_ids = [w + [None] * (length - len(w)) for w in word_ids]

    def __getitem__(self, key):
        return self.data[key]

    def word_ids(self, batch_index):
        return self.sentence_word_ids[batch_index]

def tokenize_rinna(tokenizer, data):
    """
    Tokenize sentences for the rinna transformers

    The words are lowercased, and the tokenizer's is_split_into_words
    output is rewritten word by word to leave out the space marker.  A
    first piece which is only the space marker is dropped, and a first
    piece which starts with it, such as ▁ある, is resegmented without
    it by the tokenizer's own model.  Each piece still belongs to
    exactly one word.  A word left with no pieces gets the pieces of
    "-", as fix_blank_tokens does for the other transformers.  Each
    sentence starts with [CLS], and the tokenizer's own special
    tokens stay where it put them.

    Requires a fast tokenizer, as the resegmenting uses its model
    """
    if not tokenizer.is_fast:
        raise ValueError("Tokenizing for rinna requires a fast tokenizer")
    data = [[word.lower() for word in sentence] for sentence in data]
    tokenized = tokenizer(data, is_split_into_words=True, return_attention_mask=False)
    segmenter = tokenizer.backend_tokenizer.model
    blank_word_ids = [token.id for token in segmenter.tokenize("-")]

    all_ids = []
    all_word_ids = []
    for idx, sentence in enumerate(data):
        ids = tokenized['input_ids'][idx]
        word_ids = tokenized.word_ids(batch_index=idx)
        pieces = tokenizer.convert_ids_to_tokens(ids)

        prefix = []
        suffix = []
        word_pieces = [[] for _ in sentence]
        for piece, piece_id, word_id in zip(pieces, ids, word_ids):
            if word_id is None:
                # special tokens before the first word or after the last
                if all(len(x) == 0 for x in word_pieces):
                    prefix.append(piece_id)
                else:
                    suffix.append(piece_id)
                continue
            if len(word_pieces[word_id]) == 0 and piece.startswith(SPACE_MARKER):
                rest = piece[len(SPACE_MARKER):]
                word_pieces[word_id].extend(token.id for token in segmenter.tokenize(rest))
                continue
            word_pieces[word_id].append(piece_id)

        sentence_ids = [tokenizer.cls_token_id] + prefix
        sentence_word_ids = [None] * len(sentence_ids)
        for word_id, piece_ids in enumerate(word_pieces):
            if len(piece_ids) == 0:
                piece_ids = blank_word_ids
            sentence_ids.extend(piece_ids)
            sentence_word_ids.extend([word_id] * len(piece_ids))
        sentence_ids.extend(suffix)
        sentence_word_ids.extend([None] * len(suffix))
        all_ids.append(sentence_ids)
        all_word_ids.append(sentence_word_ids)
    return WordTokenized(all_ids, all_word_ids, tokenizer.pad_token_id)

def tokenize_wangchanberta(tokenizer, data, word_spacing="none"):
    """
    Tokenize sentences for WangchanBERTa, with word_spacing one of none, real, or both

    The words are lowercased, and each one is segmented by the
    tokenizer's own model.  Only the first word has a space marker, as
    SentencePiece puts one at the start of a text, unless word_spacing
    is both, in which case each word has one.

    For real and both, the words must be SpacedWord, and <_> goes
    between two words with a space between them.  It does not belong
    to either word.  Whitespace inside a word also becomes <_>, which
    does belong to that word.

    A word left with no pieces gets the pieces of "-", as
    fix_blank_tokens does for the other transformers.

    Requires a fast tokenizer, as the segmenting uses its model
    """
    if not tokenizer.is_fast:
        raise ValueError("Tokenizing for WangchanBERTa requires a fast tokenizer")
    normalizer = tokenizer.backend_tokenizer.normalizer
    segmenter = tokenizer.backend_tokenizer.model
    space_id = tokenizer.convert_tokens_to_ids(WANGCHANBERTA_SPACE)
    real_spaces = word_spacing in REAL_WORD_SPACING
    if real_spaces and not all(isinstance(word, SpacedWord) for sentence in data for word in sentence):
        raise ValueError("bert_word_spacing %s needs to know where the spaces are in the text, which is not available for this data" % word_spacing)

    def segment(word, prefix):
        word = normalizer.normalize_str(word.lower())
        word = re.sub(r"\s+", WANGCHANBERTA_SPACE, word)
        if not word:
            word = "-"
        return [token.id for token in segmenter.tokenize(prefix + word)]

    all_ids = []
    all_word_ids = []
    for sentence in data:
        sentence_ids = [tokenizer.cls_token_id]
        sentence_word_ids = [None]
        for word_id, word in enumerate(sentence):
            if real_spaces and word_id > 0 and sentence[word_id-1].space_after:
                sentence_ids.append(space_id)
                sentence_word_ids.append(None)
            piece_ids = segment(word, SPACE_MARKER if word_id == 0 or word_spacing == "both" else "")
            sentence_ids.extend(piece_ids)
            sentence_word_ids.extend([word_id] * len(piece_ids))
        sentence_ids.append(tokenizer.sep_token_id)
        sentence_word_ids.append(None)
        all_ids.append(sentence_ids)
        all_word_ids.append(sentence_word_ids)
    return WordTokenized(all_ids, all_word_ids, tokenizer.pad_token_id)

# Each word is represented by the transformer output of its last
# piece, except with PhoBERT, which uses the first piece (see
# extract_phobert_embeddings).  In Dec 2026 we tried other ways of
# combining a word's pieces, with peft and the default transformer for
# each language, but not with PhoBERT:
#   first: the first piece
#   max:   the elementwise max over the pieces
#   attn:  a learned weighted sum of the pieces, starting close to last
#   lstm:  a small BiLSTM over the pieces, added to the last piece
# The idea was that languages where many words are split into several
# pieces might benefit.  The share of words with more than one piece
# in the conparser training data: zh-hans_ctb-51 51.9%, it_vit 12.3%,
# and id_icon 6.2%.
#
# Final dev and test scores, mean (std) of five seeds (four for the zh
# conparser with attn), with the change from last and the p-value of a
# Welch t-test:
#
#   task       data             method  dev           test          dev change    test change
#   conparser  zh-hans_ctb-51   last    91.49 (0.05)  91.46 (0.11)
#                               first   91.48 (0.14)  91.41 (0.06)  -0.01 p=0.87  -0.05 p=0.42
#                               max     91.64 (0.11)  91.57 (0.05)  +0.15 p=0.04  +0.12 p=0.07
#                               attn    91.54 (0.07)  91.56 (0.04)  +0.05 p=0.26  +0.10 p=0.12
#                               lstm    91.50 (0.08)  91.53 (0.14)  +0.01 p=0.87  +0.08 p=0.36
#   conparser  id_icon          last    89.07 (0.11)  88.17 (0.10)
#                               first   89.20 (0.18)  88.49 (0.27)  +0.14 p=0.19  +0.32 p=0.05
#                               max     89.15 (0.14)  88.27 (0.14)  +0.08 p=0.34  +0.10 p=0.23
#                               attn    89.17 (0.10)  88.43 (0.18)  +0.10 p=0.16  +0.26 p=0.03
#                               lstm    89.11 (0.09)  88.19 (0.19)  +0.04 p=0.53  +0.02 p=0.81
#   conparser  it_vit           last    83.91 (0.19)  83.63 (0.34)
#                               first   83.62 (0.22)  83.67 (0.16)  -0.28 p=0.06  +0.04 p=0.82
#                               max     83.78 (0.13)  83.71 (0.21)  -0.13 p=0.26  +0.08 p=0.66
#                               attn    83.87 (0.20)  83.84 (0.33)  -0.04 p=0.77  +0.21 p=0.35
#                               lstm    83.63 (0.15)  83.84 (0.14)  -0.27 p=0.04  +0.21 p=0.26
#   NER        zh_ontonotes     last    79.04 (0.31)  81.01 (0.15)
#                               max     78.77 (0.38)  80.65 (0.38)  -0.27 p=0.26  -0.36 p=0.10
#   POS        zh-hans_gsdsimp  last    96.93 (0.03)  96.68 (0.07)
#                               max     96.89 (0.04)  96.67 (0.05)  -0.03 p=0.16  -0.01 p=0.71
#   depparse   zh-hans_gsdsimp  last    87.55 (0.11)  87.79 (0.08)
#                               max     87.55 (0.13)  87.78 (0.27)  -0.01 p=0.94  -0.02 p=0.90
#
# The zh conparser was the only result to suggest a gain, with max,
# and the same change did nothing for zh NER, POS, or depparse.
# Elsewhere, the few p-values near 0.05 point in different directions
# on dev and test.  None of the methods was consistently better than
# last, which needs no extra parameters, so last is what is used.
def convert_to_position_list(sentence, offsets):
    """
    Convert a transformers-tokenized sentence's offsets to a list of word to position
    """
    # +2 for the beginning and end
    list_offsets = [None] * (len(sentence) + 2)
    for pos, offset in enumerate(offsets):
        if offset is None:
            continue
        # this uses the last token piece for any offset by overwriting the previous value
        list_offsets[offset+1] = pos
    list_offsets[0] = 0
    for offset in list_offsets[-2::-1]:
        # count backwards in case the last position was
        # a word or character that got erased by the tokenizer
        # this loop should eventually find something...
        # after all, we just set the first one to be 0
        if offset is not None:
            list_offsets[-1] = offset + 1
            break
    return list_offsets

def features_from_tokenized(model, tokenizer, tokenized, list_offsets, device, keep_endpoints, detach, bert_layer_mix, position_zero=False):
    """
    Run the transformer over tokenized sentences and pick out one vector per word

    list_offsets has, for each sentence, the position of each word's
    piece, with the start and end tokens at either end
    """
    features = []
    for i in range(int(math.ceil(len(list_offsets)/128))):
        attention_tensor = torch.tensor(tokenized['attention_mask'][128*i:128*i+128], device=device)
        id_tensor = torch.tensor(tokenized['input_ids'][128*i:128*i+128], device=device)
        features += build_cloned_features(model, tokenizer, attention_tensor, id_tensor, detach, bert_layer_mix, device, position_zero)

    processed = []
    #process the output
    if not keep_endpoints:
        #remove the bos and eos tokens
        list_offsets = [sent[1:-1] for sent in list_offsets]
    for feature, offsets in zip(features, list_offsets):
        new_sent = feature[offsets]
        processed.append(new_sent)

    return processed

def extract_rinna_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix):
    """
    Extract embeddings from a rinna transformer, tokenized as tokenize_rinna describes

    The position ids start from 0, as rinna's model card says
    """
    tokenized = tokenize_rinna(tokenizer, data)
    # tokenize_rinna gives every word at least one piece
    list_offsets = [convert_to_position_list(data[idx], tokenized.word_ids(batch_index=idx)) for idx in range(len(data))]
    return features_from_tokenized(model, tokenizer, tokenized, list_offsets, device, keep_endpoints, detach, bert_layer_mix, position_zero=True)

def extract_wangchanberta_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix, word_spacing):
    """
    Extract embeddings from WangchanBERTa, tokenized as tokenize_wangchanberta describes
    """
    tokenized = tokenize_wangchanberta(tokenizer, data, word_spacing)
    # tokenize_wangchanberta gives every word at least one piece
    list_offsets = [convert_to_position_list(data[idx], tokenized.word_ids(batch_index=idx)) for idx in range(len(data))]
    return features_from_tokenized(model, tokenizer, tokenized, list_offsets, device, keep_endpoints, detach, bert_layer_mix)

def extract_base_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix):
    #add add_prefix_space = True for RoBerTa-- error if not
    # using attention masks makes contextual embeddings much more useful for downstream tasks
    tokenized = tokenizer(data, padding="longest", is_split_into_words=True, return_offsets_mapping=False, return_attention_mask=True)
    list_offsets = []
    for idx in range(len(data)):
        converted_offsets = convert_to_position_list(data[idx], tokenized.word_ids(batch_index=idx))
        list_offsets.append(converted_offsets)

        #if list_offsets[idx][-1] > tokenizer.model_max_length - 1:
        #    logger.error("Invalid size, max size: %d, got %d.\nTokens: %s\nTokenized: %s", tokenizer.model_max_length, len(offsets), data[idx][:1000], offsets[:1000])
        #    raise TextTooLongError(len(offsets), tokenizer.model_max_length, idx, " ".join(data[idx]))

    if any(any(x is None for x in converted_offsets) for converted_offsets in list_offsets):
        # at least one of the tokens in the data is composed entirely of characters the tokenizer doesn't know about
        # one possible approach would be to retokenize only those sentences
        # however, in that case the attention mask might be of a different length,
        # as would the token ids, and it would be a pain to fix those
        # easiest to just retokenize the whole thing, hopefully a rare event
        data = fix_blank_tokens(tokenizer, data)

        tokenized = tokenizer(data, padding="longest", is_split_into_words=True, return_offsets_mapping=False, return_attention_mask=True)
        list_offsets = []
        for idx in range(len(data)):
            converted_offsets = convert_to_position_list(data[idx], tokenized.word_ids(batch_index=idx))
            list_offsets.append(converted_offsets)

    if any(any(x is None for x in converted_offsets) for converted_offsets in list_offsets):
        raise ValueError("OOPS, hit None when preparing to use transformer at idx {}\ndata[idx]: {}\nlist_offsets[idx]: {}\ntokenizer output: {}".format(idx, data[idx], list_offsets[idx], tokenized))

    return features_from_tokenized(model, tokenizer, tokenized, list_offsets, device, keep_endpoints, detach, bert_layer_mix)

def extract_bert_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach=True, bert_layer_mix=None, peft_name=None, word_spacing=DEFAULT_BERT_WORD_SPACING):
    """
    Extract transformer embeddings using a generic roberta extraction

    data: list of list of string (the text tokens)
    bert_layer_mix: how to average the final layers.  If None, the average of -2, -3, -4 is returned
    word_spacing: how to represent the boundaries between words.  See BERT_WORD_SPACING
    """
    check_word_spacing(model_name, word_spacing)

    # TODO: can maybe cache this value for a model and save some time
    # TODO: too bad it isn't thread safe, but then again, who does?
    if peft_name is None:
        if model._hf_peft_config_loaded:
            model.disable_adapters()
    else:
        model.enable_adapters()
        model.set_adapter(peft_name)

    if model_name.startswith("vinai/phobert"):
        return extract_phobert_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix)

    if 'bart' in model_name:
        # this should work with "vinai/bartpho-word"
        # not sure this works with any other Bart
        return extract_bart_word_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix)

    if isinstance(data, tuple):
        data = list(data)

    if "xlnet" in model_name:
        return extract_xlnet_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix)

    if "LLaMA" in model_name:
        return extract_llama_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix)

    if word_spacing != "always":
        return extract_wangchanberta_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix, word_spacing)

    if is_rinna_model(model_name):
        return extract_rinna_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix)

    return extract_base_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix)

