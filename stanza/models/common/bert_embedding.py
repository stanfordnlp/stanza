import math
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_packed_sequence, pack_padded_sequence, pack_sequence, PackedSequence

from stanza.models.common.data import get_long_tensor_deferred

logger = logging.getLogger('stanza')

PIECE_POOLING_METHODS = ('last', 'first', 'max', 'attn', 'lstm')

# the attention pooling starts with this much extra score on the last piece,
# so that it starts out close to using the last piece only:
#   e^4 / (1 + e^4) = 0.98 of the weight for a word with two pieces
ATTN_POOLING_LAST_BIAS = 4.0

class PiecePooling(nn.Module):
    """
    Combines the transformer vectors for each word's pieces into one vector

      last:  the last piece, as when no PiecePooling is used
      first: the first piece
      max:   the max of each dimension over the pieces
      attn:  a weighted sum of the pieces.  The weights are a softmax
             of a learned query vector dotted with each piece, plus a
             learned bias for the last piece.  The bias starts high
             enough that this starts out close to "last"
      lstm:  the last piece, plus a learned projection of a small
             BiLSTM run over the pieces.  The projection starts at 0,
             so this starts out exactly the same as "last"

    Single piece words are left unchanged by every method except lstm
    """
    def __init__(self, method, hidden_size):
        super().__init__()
        if method not in PIECE_POOLING_METHODS:
            raise ValueError("Unknown piece pooling method %s" % method)
        self.method = method
        if method == 'attn':
            self.query = nn.Parameter(torch.zeros(hidden_size))
            self.last_bias = nn.Parameter(torch.tensor(ATTN_POOLING_LAST_BIAS))
        elif method == 'lstm':
            lstm_size = max(hidden_size // 2, 1)
            self.lstm = nn.LSTM(hidden_size, lstm_size, batch_first=True, bidirectional=True)
            self.output = nn.Linear(lstm_size * 2, hidden_size)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def forward(self, features, word_pieces):
        """
        features: B x P x H transformer output for a batch of sentences
        word_pieces: for each sentence, a list of the piece positions of each word

        Returns a list of W x H tensors, one per sentence
        """
        batch_size, num_pieces, hidden_size = features.shape
        flat = features.reshape(batch_size * num_pieces, hidden_size)
        lengths = [len(pieces) for sentence in word_pieces for pieces in sentence]
        if len(lengths) == 0:
            return [features.new_zeros((0, hidden_size)) for _ in word_pieces]
        max_len = max(lengths)
        # pad each word by repeating its last piece, so the last column
        # is always the last piece, and padding doesn't change the max
        index = [sentence_idx * num_pieces + piece
                 for sentence_idx, sentence in enumerate(word_pieces)
                 for pieces in sentence
                 for piece in pieces + [pieces[-1]] * (max_len - len(pieces))]
        num_index = len(index)
        all_indices = get_long_tensor_deferred(index + lengths, features.device)
        index = all_indices[:num_index].view(len(lengths), max_len)
        # W x M x H
        gathered = flat[index]

        if self.method == 'last':
            pooled = gathered[:, -1, :]
        elif self.method == 'first':
            pooled = gathered[:, 0, :]
        elif self.method == 'max':
            pooled = gathered.max(dim=1).values
        elif self.method == 'attn':
            length_tensor = all_indices[num_index:]
            positions = torch.arange(max_len, device=features.device).unsqueeze(0)
            # the padding repeats the last piece, so only count the real one
            mask = positions < length_tensor.unsqueeze(1)
            is_last = positions == (length_tensor.unsqueeze(1) - 1)
            scores = torch.matmul(gathered, self.query) + self.last_bias * is_last
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = torch.softmax(scores, dim=1)
            pooled = torch.sum(weights.unsqueeze(2) * gathered, dim=1)
        elif self.method == 'lstm':
            packed = pack_padded_sequence(gathered, lengths, batch_first=True, enforce_sorted=False)
            _, (hx, _) = self.lstm(packed)
            # hx is 2 x W x lstm_size: the final forward & backward states
            lstm_out = torch.cat([hx[0], hx[1]], dim=1)
            pooled = gathered[:, -1, :] + self.output(lstm_out)
        else:
            raise AssertionError("Unhandled piece pooling method %s" % self.method)

        return list(torch.split(pooled, [len(sentence) for sentence in word_pieces]))

PIECE_POOLING_HELP = ('How to combine the transformer pieces of each word.  '
                      'last uses the last piece, first the first piece, max the max over the pieces, '
                      'attn a learned weighted sum which starts close to last, '
                      'and lstm adds a small learned BiLSTM over the pieces to the last piece')

def build_piece_pooling(method, hidden_size):
    """
    Return a PiecePooling for the given method, or None for last

    None makes extract_bert_embeddings use the last piece of each word,
    which is also how models saved without a pooling method work
    """
    if method is None or method == 'last':
        return None
    return PiecePooling(method, hidden_size)

def build_word_pieces(sentence, word_ids, keep_endpoints):
    """
    Return the list of transformer piece positions for each word in the sentence

    If keep_endpoints, the start and end tokens are included as the
    first and last "words", matching convert_to_position_list
    """
    word_pieces = [[] for _ in sentence]
    for pos, word_id in enumerate(word_ids):
        if word_id is not None:
            word_pieces[word_id].append(pos)
    if any(len(pieces) == 0 for pieces in word_pieces):
        raise ValueError("Word with no transformer pieces in sentence: %s" % sentence)
    if keep_endpoints:
        end = word_pieces[-1][-1] + 1 if len(word_pieces) > 0 else 1
        word_pieces = [[0]] + word_pieces + [[end]]
    return word_pieces

BERT_ARGS = {
    "vinai/phobert-base": { "use_fast": True },
    "vinai/phobert-large": { "use_fast": True },
}

# The rinna Japanese transformers.  They were pretrained on Japanese
# text, which has no spaces, so the space marker which the tokenizer's
# is_split_into_words puts before each word is left out.  Their model
# card also says to lowercase the text, start each sentence with [CLS],
# and number the positions from 0.  See tokenize_rinna
RINNA_MODELS = ("rinna/japanese-roberta-base",)

SPACE_MARKER = "\u2581"

def is_rinna_model(model_name):
    return model_name in RINNA_MODELS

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
                      'ibm-research/ia-multilingual-transliterated-roberta'):
        tokenizer.model_max_length = 512


def load_tokenizer(model_name, tokenizer_kwargs=None, local_files_only=False):
    if model_name:
        # note that use_fast is the default
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise ImportError("Please install transformers library for BERT support! Try `pip install transformers`.")
        bert_args = BERT_ARGS.get(model_name, dict())
        if not model_name.startswith("vinai/phobert"):
            bert_args["add_prefix_space"] = True
        if tokenizer_kwargs:
            bert_args.update(tokenizer_kwargs)
        bert_args['local_files_only'] = local_files_only
        try:
            bert_tokenizer = AutoTokenizer.from_pretrained(model_name, **bert_args)
        except ValueError as e:
            # some models on the hub are a BPE / PreTrainedTokenizerFast
            # but are marked as CamembertTokenizer
            # see https://github.com/huggingface/transformers/issues/44488
            if model_name in ("cjvt/sloberta-sleng",
                              "cjvt/sleng-bert",
                              "EMBEDDIA/sloberta"):
                from transformers import TokenizersBackend
                bert_tokenizer = TokenizersBackend.from_pretrained(model_name)
            else:
                raise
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
            from transformers import AutoModel
        except ImportError:
            raise ImportError("Please install transformers library for BERT support! Try `pip install transformers`.")
        bert_model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        bert_tokenizer = load_tokenizer(model_name, tokenizer_kwargs=tokenizer_kwargs, local_files_only=local_files_only)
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

def features_from_tokenized(model, tokenizer, tokenized, data, list_offsets, device, keep_endpoints, detach, bert_layer_mix, position_zero=False, piece_pooling=None):
    """
    Run the transformer over tokenized sentences and pick out one vector per word

    list_offsets has, for each sentence, the position of each word's
    piece, with the start and end tokens at either end

    If piece_pooling is set, it combines all of the pieces of each
    word, found from the tokenizer's word_ids, instead of using the
    position in list_offsets
    """
    if piece_pooling is not None:
        word_pieces = [build_word_pieces(data[idx], tokenized.word_ids(batch_index=idx), keep_endpoints) for idx in range(len(data))]
        processed = []
        for i in range(int(math.ceil(len(data)/128))):
            attention_tensor = torch.tensor(tokenized['attention_mask'][128*i:128*i+128], device=device)
            id_tensor = torch.tensor(tokenized['input_ids'][128*i:128*i+128], device=device)
            features = build_cloned_features(model, tokenizer, attention_tensor, id_tensor, detach, bert_layer_mix, device, position_zero)
            processed += piece_pooling(features, word_pieces[128*i:128*i+128])
        return processed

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

def extract_rinna_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix, piece_pooling=None):
    """
    Extract embeddings from a rinna transformer, tokenized as tokenize_rinna describes

    The position ids start from 0, as rinna's model card says
    """
    tokenized = tokenize_rinna(tokenizer, data)
    # tokenize_rinna gives every word at least one piece
    list_offsets = [convert_to_position_list(data[idx], tokenized.word_ids(batch_index=idx)) for idx in range(len(data))]
    return features_from_tokenized(model, tokenizer, tokenized, data, list_offsets, device, keep_endpoints, detach, bert_layer_mix, position_zero=True, piece_pooling=piece_pooling)

def extract_base_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix, piece_pooling=None):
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

    return features_from_tokenized(model, tokenizer, tokenized, data, list_offsets, device, keep_endpoints, detach, bert_layer_mix, piece_pooling=piece_pooling)

def extract_bert_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach=True, bert_layer_mix=None, peft_name=None, piece_pooling=None):
    """
    Extract transformer embeddings using a generic roberta extraction

    data: list of list of string (the text tokens)
    bert_layer_mix: how to average the final layers.  If None, the average of -2, -3, -4 is returned
    piece_pooling: a PiecePooling which combines the pieces of each word.
      If None, the last piece of each word is used.
      Implemented for the generic extraction and the rinna models, not phobert, bart, xlnet, or llama
    """
    # TODO: can maybe cache this value for a model and save some time
    # TODO: too bad it isn't thread safe, but then again, who does?
    if peft_name is None:
        if model._hf_peft_config_loaded:
            model.disable_adapters()
    else:
        model.enable_adapters()
        model.set_adapter(peft_name)

    if piece_pooling is not None and (model_name.startswith("vinai/phobert") or 'bart' in model_name or "xlnet" in model_name or "LLaMA" in model_name):
        raise ValueError("Piece pooling is not implemented for %s" % model_name)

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

    if is_rinna_model(model_name):
        return extract_rinna_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix, piece_pooling)

    return extract_base_embeddings(model_name, tokenizer, model, data, device, keep_endpoints, detach, bert_layer_mix, piece_pooling)

