"""
Test keeping track of the spaces in the text, and that the data for each annotator has them
"""

import pytest

from stanza.models.common.bert_embedding import WANGCHANBERTA_MODELS
from stanza.models.common.doc import Document, TEXT, UPOS
from stanza.models.common.real_spaces import SpacedWord, add_real_spaces, has_real_spaces
from stanza.models.depparse.data import DataLoader as DepparseDataLoader
from stanza.models.ner.data import DataLoader as NERDataLoader
from stanza.models.pos.data import Dataset as POSDataset
from stanza.utils.conll import CoNLL

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

WANGCHANBERTA = WANGCHANBERTA_MODELS[0]

# the text is "มีคน ที่มี คน"
SPACES_CONLLU = """
1	มี	มี	VERB	_	_	0	root	_	SpaceAfter=No
2	คน	คน	NOUN	_	_	1	obj	_	_
3-4	ที่มี	_	_	_	_	_	_	_	_
3	ที่	ที่	ADP	_	_	4	case	_	_
4	มี	มี	VERB	_	_	1	dep	_	_
5	คน	คน	NOUN	_	_	4	obj	_	SpaceAfter=No
""".strip() + "\n\n"

WORDS = ["มี", "คน", "ที่", "มี", "คน"]

def rebuild_text(words):
    """
    The text of a sentence, with a space only between words
    """
    return "".join(word + (" " if word.space_after else "") for word in words[:-1]) + words[-1]

@pytest.fixture
def doc():
    return CoNLL.conll2doc(input_str=SPACES_CONLLU)

def test_spaced_word_shadowing():
    """
    Adding to SpacedWord should not replace anything which already exists in str, other than the constructor
    """
    word = SpacedWord("คน", True)
    in_str = set(dir(str))
    assert set(vars(SpacedWord)) & in_str == {"__new__", "__doc__"}
    assert vars(word) == {"space_after": True}
    assert not set(vars(word)) & in_str

def test_words(doc):
    """
    The spaces come from the tokens, so there is no space between the words of an MWT
    """
    data = doc.get([TEXT, UPOS], as_sentences=True)
    add_real_spaces(doc, data)
    words = [word[0] for word in data[0]]
    assert words == WORDS
    assert [word.space_after for word in words] == [False, True, False, True, False]

def test_tokens(doc):
    data = [[[token.text] for token in sentence.tokens] for sentence in doc.sentences]
    add_real_spaces(doc, data, from_token=True)
    words = [word[0] for word in data[0]]
    assert words == ["มี", "คน", "ที่มี", "คน"]
    assert [word.space_after for word in words] == [False, True, True, False]

def test_will_reverse(doc):
    """
    After reversing the sentence, the spaces are between the same words
    """
    data = doc.get([TEXT, UPOS], as_sentences=True)
    add_real_spaces(doc, data, will_reverse=True)
    words = [word[0] for word in data[0]][::-1]
    assert words == WORDS[::-1]
    assert rebuild_text(words) == "คน มีที่ คนมี"

def test_unknown_spaces():
    """
    Each word of a pretokenized text looks like it has a space after it, so the spaces are not usable
    """
    doc = CoNLL.conll2doc(input_str=SPACES_CONLLU.replace("SpaceAfter=No", "_"))
    assert not has_real_spaces(doc)
    data = doc.get([TEXT, UPOS], as_sentences=True)
    add_real_spaces(doc, data)
    assert not any(isinstance(word[0], SpacedWord) for word in data[0])

@pytest.mark.parametrize("reverse", [False, True])
def test_depparse_data(doc, reverse):
    args = {'bert_model': WANGCHANBERTA, 'shorthand': 'th_test', 'reversed': reverse}
    words = DepparseDataLoader(doc, 10, args, None)[0][-1][0]
    assert rebuild_text(words) == ("คน มีที่ คนมี" if reverse else "มีคน ที่มี คน")

    # other models do not need the spaces
    args['bert_model'] = None
    words = DepparseDataLoader(doc, 10, args, None)[0][-1][0]
    assert not any(isinstance(word, SpacedWord) for word in words)

def test_pos_data(doc):
    args = {'bert_model': WANGCHANBERTA, 'shorthand': 'th_test', 'augment_nopunct': 0.0}
    batch = next(iter(POSDataset(doc, args, None).to_loader(batch_size=10)))
    assert rebuild_text(batch.text[0]) == "มีคน ที่มี คน"

def test_ner_data():
    """
    The words in an NER batch know their spaces, but the SpacedWord does not go in the vocab
    """
    sentence = [{"text": "มี", "ner": "O", "misc": "SpaceAfter=No"}, {"text": "กรุงเทพ", "ner": "S-LOC"}, {"text": "คน", "ner": "O"}]
    args = {'bert_model': WANGCHANBERTA, 'shorthand': 'th_test', 'charlm': False, 'emb_finetune_known_only': False, 'lowercase': False, 'scheme': 'bioes'}
    batch = NERDataLoader(Document([sentence]), 10, args)
    assert rebuild_text(batch[0][0][0]) == "มีกรุงเทพ คน"
    assert not any(isinstance(unit, SpacedWord) for unit in batch.vocab['delta']._id2unit)
