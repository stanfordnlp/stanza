import json
from types import SimpleNamespace

import torch

from stanza.models.coref.dataset import CorefDataset
from stanza.models.coref.pairwise_encoder import PairwiseEncoder
from stanza.utils.conll import CoNLL
from stanza.utils.datasets.coref.convert_udcoref import process_documents


SPEAKER_CONLLU = """\
# newdoc id = speaker_test
# sent_id = speaker_test-1
# speaker = Alice
# text = Hello
1\tHello\thello\tINTJ\tUH\t_\t0\troot\t0:root\t_
1.1\t_\t_\tPRON\tPRP\t_\t1\tdep\t1:dep\t_

# sent_id = speaker_test-2
# speaker = Bob
# text = Hi
1\tHi\thi\tINTJ\tUH\t_\t0\troot\t0:root\t_
"""


class IdentityTokenizer:
    def tokenize(self, word):
        return [word]


def test_prepare_udcoref_speakers():
    doc = CoNLL.conll2multi_docs(input_str=SPEAKER_CONLLU, ignore_gapping=False)[0]

    prepared = process_documents([(doc, "speaker_test", "en")])[0]
    expected = [sentence.speaker for sentence in doc.sentences
                for word in sentence.all_words if word.text != "_"]

    assert prepared["speaker"] == expected
    assert prepared["speaker"] == ["Alice", "Bob"]


def test_training_data_uses_speaker_features(tmp_path):
    prepared = [{
        "document_id": "speakers",
        "cased_words": ["I", "agree", "I"],
        "speaker": ["Alice", "Alice", "Bob"],
        "span_clusters": [],
        "word_clusters": [],
        "head2span": [],
    }]
    data_path = tmp_path / "coref.json"
    data_path.write_text(json.dumps(prepared), encoding="utf-8")
    dataset = CorefDataset(data_path, SimpleNamespace(bert_model="test"), IdentityTokenizer())

    encoder = PairwiseEncoder(SimpleNamespace(
        embedding_size=1, dropout_rate=0.0, full_pairwise=True,
    ))
    encoder.distance_emb.weight.data.zero_()
    encoder.speaker_emb.weight.data.copy_(torch.tensor([[10.0], [20.0]]))
    pairwise = encoder(torch.tensor([[0], [0], [1]]), dataset[0])

    # The first two pairs have the same speaker; the last pair does not.
    assert pairwise[:, 0, 0].tolist() == [20.0, 20.0, 10.0]


DISCONTINUOUS_NO_CONLLU = """\
# newdoc id = ap~20081210-1411542
# sent_id = 016148
# text = Jeg synes de er ganske nye, alle sammen, tidligst fra 1500-tallet.
1\tJeg\tjeg\tPRON\t_\t_\t2\tnsubj\t_\tEntity=(e44528--1)
2\tsynes\tsynes\tVERB\t_\t_\t0\troot\t_\t_
3\tde\tde\tPRON\t_\t_\t6\tnsubj\t_\tEntity=(e44523[1/2]--1)
4\ter\tvære\tAUX\t_\t_\t6\tcop\t_\t_
5\tganske\tganske\tADV\t_\t_\t6\tadvmod\t_\t_
6\tnye\tny\tADJ\t_\t_\t2\tccomp\t_\tSpaceAfter=No
7\t,\t$,\tPUNCT\t_\t_\t8\tpunct\t_\t_
8\talle\tall\tDET\t_\t_\t3\tdet\t_\tEntity=(e44523[2/2]--1
9\tsammen\tsammen\tADV\t_\t_\t8\tadvmod\t_\tEntity=e44523[2/2])|SpaceAfter=No
10\t,\t$,\tPUNCT\t_\t_\t8\tpunct\t_\t_
11\ttidligst\ttidlig\tADJ\t_\t_\t13\tadvmod\t_\t_
12\tfra\tfra\tADP\t_\t_\t13\tcase\t_\t_
13\t1500-tallet\t1500-tall\tNOUN\t_\t_\t6\tconj\t_\tEntity=(e44532--1)|SpaceAfter=No
14\t.\t$.\tPUNCT\t_\t_\t2\tpunct\t_\t_
"""

DISCONTINUOUS_EN_CONLLU = """\
# newdoc id = parcor_en
# sent_id = 481
# text = Simone Biles , Gabby Douglas and Lauren Hernandez
1\tSimone\tSimone\tPROPN\tNNP\t_\t0\troot\t_\tEntity=(e153[1/2]--1-anacata:anaphoric,mention:np,npmod:none,nptype:np,split:split+reference
2\tBiles\tBiles\tPROPN\tNNP\t_\t1\tflat\t_\tEntity=e153[1/2])
3\t,\t,\tPUNCT\t,\t_\t4\tpunct\t_\t_
4\tGabby\tGabby\tPROPN\tNNP\t_\t1\tconj\t_\tEntity=(e153[2/2]--1-anacata:anaphoric,mention:np,npmod:none,nptype:np,split:split+reference
5\tDouglas\tDouglas\tPROPN\tNNP\t_\t4\tflat\t_\t_
6\tand\tand\tCCONJ\tCC\t_\t7\tcc\t_\t_
7\tLauren\tLauren\tPROPN\tNNP\t_\t1\tconj\t_\t_
8\tHernandez\tHernandez\tPROPN\tNNP\t_\t7\tflat\t_\tEntity=e153[2/2])
"""


def test_discontinuous_single_and_multiword_parts():
    doc = CoNLL.conll2multi_docs(input_str=DISCONTINUOUS_NO_CONLLU, ignore_gapping=False)[0]
    prepared = process_documents([(doc, "ap~20081210-1411542", "no")])[0]
    # e44523[1/2] at index 2 and e44523[2/2] at indices 7..8 combine into (2, 9)
    assert prepared["span_clusters"] == [[(0, 1)], [(2, 9)], [(12, 13)]]


def test_discontinuous_multiword_both_parts():
    doc = CoNLL.conll2multi_docs(input_str=DISCONTINUOUS_EN_CONLLU, ignore_gapping=False)[0]
    prepared = process_documents([(doc, "parcor_en", "en")])[0]
    assert prepared["span_clusters"] == [[(0, 8)]]
    assert prepared["head2span"] == [(5, 0, 8)]
