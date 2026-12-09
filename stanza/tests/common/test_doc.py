import pytest

import stanza
from stanza.tests import *
from stanza.models.common.doc import Document, ID, TEXT, NER, CONSTITUENCY, SENTIMENT

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

@pytest.fixture
def sentences_dict():
    return [[{ID: 1, TEXT: "unban"},
             {ID: 2, TEXT: "mox"},
             {ID: 3, TEXT: "opal"}],
            [{ID: 4, TEXT: "ban"},
             {ID: 5, TEXT: "Lurrus"}]]

@pytest.fixture
def doc(sentences_dict):
    doc = Document(sentences_dict)
    return doc

def test_basic_values(doc, sentences_dict):
    """
    Test that sentences & token text are properly set when constructing a doc
    """
    assert len(doc.sentences) == len(sentences_dict)

    for sentence, raw_sentence in zip(doc.sentences, sentences_dict):
        assert sentence.doc == doc
        assert len(sentence.tokens) == len(raw_sentence)
        for token, raw_token in zip(sentence.tokens, raw_sentence):
            assert token.text == raw_token[TEXT]

def test_set_sentence(doc):
    """
    Test setting a field on the sentences themselves
    """
    doc.set(fields="sentiment",
            contents=["4", "0"],
            to_sentence=True)

    assert doc.sentences[0].sentiment == "4"
    assert doc.sentences[1].sentiment == "0"

def test_set_tokens(doc):
    """
    Test setting values on tokens
    """
    ner_contents = ["O", "ARTIFACT", "ARTIFACT", "O", "CAT"]
    doc.set(fields=NER,
            contents=ner_contents,
            to_token=True)

    result = doc.get(NER, from_token=True)
    assert result == ner_contents


def test_constituency_comment(doc):
    """
    Test that setting the constituency tree on a doc sets the constituency comment
    """
    for sentence in doc.sentences:
        assert len([x for x in sentence.comments if x.startswith("# constituency")]) == 0

    # currently nothing is checking that the items are actually trees
    trees = ["asdf", "zzzz"]
    doc.set(fields=CONSTITUENCY,
            contents=trees,
            to_sentence=True)

    for sentence, expected in zip(doc.sentences, trees):
        constituency_comments = [x for x in sentence.comments if x.startswith("# constituency")]
        assert len(constituency_comments) == 1
        assert constituency_comments[0].endswith(expected)

    # Test that if we replace the trees with an updated tree, the comment is also replaced
    trees = ["zzzz", "asdf"]
    doc.set(fields=CONSTITUENCY,
            contents=trees,
            to_sentence=True)

    for sentence, expected in zip(doc.sentences, trees):
        constituency_comments = [x for x in sentence.comments if x.startswith("# constituency")]
        assert len(constituency_comments) == 1
        assert constituency_comments[0].endswith(expected)

def test_sentiment_comment(doc):
    """
    Test that setting the sentiment on a doc sets the sentiment comment
    """
    for sentence in doc.sentences:
        assert len([x for x in sentence.comments if x.startswith("# sentiment")]) == 0

    # currently nothing is checking that the items are actually trees
    sentiments = ["1", "2"]
    doc.set(fields=SENTIMENT,
            contents=sentiments,
            to_sentence=True)

    for sentence, expected in zip(doc.sentences, sentiments):
        sentiment_comments = [x for x in sentence.comments if x.startswith("# sentiment")]
        assert len(sentiment_comments) == 1
        assert sentiment_comments[0].endswith(expected)

    # Test that if we replace the trees with an updated tree, the comment is also replaced
    sentiments = ["3", "4"]
    doc.set(fields=SENTIMENT,
            contents=sentiments,
            to_sentence=True)

    for sentence, expected in zip(doc.sentences, sentiments):
        sentiment_comments = [x for x in sentence.comments if x.startswith("# sentiment")]
        assert len(sentiment_comments) == 1
        assert sentiment_comments[0].endswith(expected)

def test_sent_id_comment(doc):
    """
    Test that setting the sent_id on a sentence sets the sentiment comment
    """
    for sent_idx, sentence in enumerate(doc.sentences):
        assert len([x for x in sentence.comments if x.startswith("# sent_id")]) == 1
        assert sentence.sent_id == "%d" % sent_idx
    doc.sentences[0].sent_id = "foo"
    assert doc.sentences[0].sent_id == "foo"
    assert len([x for x in doc.sentences[0].comments if x.startswith("# sent_id")]) == 1
    assert "# sent_id = foo" in doc.sentences[0].comments

    doc.reindex_sentences(10)
    for sent_idx, sentence in enumerate(doc.sentences):
        assert sentence.sent_id == "%d" % (sent_idx + 10)
        assert len([x for x in doc.sentences[0].comments if x.startswith("# sent_id")]) == 1
        assert "# sent_id = %d" % (sent_idx + 10) in sentence.comments

    doc.sentences[0].add_comment("# sent_id = bar")
    assert doc.sentences[0].sent_id == "bar"
    assert "# sent_id = bar" in doc.sentences[0].comments
    assert len([x for x in doc.sentences[0].comments if x.startswith("# sent_id")]) == 1

def test_doc_id_comment(doc):
    """
    Test that setting the doc_id on a sentence sets the document comment
    """
    assert doc.sentences[0].doc_id is None
    assert len([x for x in doc.sentences[0].comments if x.startswith("# doc_id")]) == 0

    doc.sentences[0].doc_id = "foo"
    assert len([x for x in doc.sentences[0].comments if x.startswith("# doc_id")]) == 1
    assert "# doc_id = foo" in doc.sentences[0].comments
    assert doc.sentences[0].doc_id == "foo"

    doc.sentences[0].add_comment("# doc_id = bar")
    assert len([x for x in doc.sentences[0].comments if x.startswith("# doc_id")]) == 1
    assert doc.sentences[0].doc_id == "bar"

def test_single_word_mwt_expansion_word_parent():
    """
    A token marked MWT=Yes followed by a single-word expansion with the
    same id replaces the Word in the Token.  The replacement word should
    point back at its token, like every other word in a sentence.
    """
    doc = Document([[
        {ID: 1, TEXT: "cannot", "misc": "MWT=Yes"},
        {ID: 1, TEXT: "cannot", "lemma": "can", "upos": "AUX"},
        {ID: 2, TEXT: "."},
    ]])
    sentence = doc.sentences[0]
    assert len(sentence.words) == 2
    assert sentence.words[0].lemma == "can"
    assert sentence.tokens[0].words[0] is sentence.words[0]
    for word in sentence.words:
        assert word.parent is not None
        assert word in word.parent.words

@pytest.mark.parametrize("expansion", ["dunno", "do not", "do not know"])
def test_manual_mwt_ids_after_automatic_expansion(expansion):
    doc = Document([[
        {ID: 1, TEXT: "dunno", "misc": "MWT=Yes"},
        {ID: 2, TEXT: "cannot", "manual_expansion": True},
        {ID: 3, TEXT: "."},
    ]])
    doc.set_mwt_expansions(["can not"], process_manual_expanded=True)
    doc.set_mwt_expansions([expansion], process_manual_expanded=False)

    sentence = doc.sentences[0]
    num_expanded = len(expansion.split())
    assert [word.id for word in sentence.words] == list(range(1, num_expanded + 4))
    assert [token.id for token in sentence.tokens] == [
        (1, num_expanded) if num_expanded > 1 else (1,),
        (num_expanded + 1, num_expanded + 2), (num_expanded + 3,),
    ]
    assert [(word.id, word.text) for word in sentence.tokens[1].words] == [
        (num_expanded + 1, "can"), (num_expanded + 2, "not"),
    ]

@pytest.mark.parametrize("expansion", ["dunno", "do not", "do not know"])
def test_manual_mwt_ids_in_later_sentence(expansion):
    """
    Word ids restart in each sentence, so MWTs in an earlier sentence
    must not shift the ids of a manually expanded token in a later one.

    The second sentence also has an automatic MWT in front of the
    manual one, so its manual token still needs to be shifted, but
    only by the words inserted in its own sentence.
    """
    doc = Document([
        [
            {ID: 1, TEXT: "dunno", "misc": "MWT=Yes"},
            {ID: 2, TEXT: "."},
        ],
        [
            {ID: 1, TEXT: "don't", "misc": "MWT=Yes"},
            {ID: 2, TEXT: "cannot", "manual_expansion": True},
            {ID: 3, TEXT: "."},
        ],
        [
            {ID: 1, TEXT: "cannot", "manual_expansion": True},
            {ID: 2, TEXT: "."},
        ],
    ])
    doc.set_mwt_expansions(["can not", "can not"], process_manual_expanded=True)
    doc.set_mwt_expansions([expansion, "do n't"], process_manual_expanded=False)

    num_expanded = len(expansion.split())
    first = doc.sentences[0]
    assert [word.id for word in first.words] == list(range(1, num_expanded + 2))

    second = doc.sentences[1]
    assert [token.id for token in second.tokens] == [(1, 2), (3, 4), (5,)]
    assert [(word.id, word.text) for word in second.words] == [
        (1, "do"), (2, "n't"), (3, "can"), (4, "not"), (5, "."),
    ]

    third = doc.sentences[2]
    assert [token.id for token in third.tokens] == [(1, 2), (3,)]
    assert [(word.id, word.text) for word in third.words] == [
        (1, "can"), (2, "not"), (3, "."),
    ]

@pytest.fixture(scope="module")
def pipeline():
    return stanza.Pipeline(dir=TEST_MODELS_DIR, download_method=None)

def test_serialized(pipeline):
    """
    Brief test of the serialized format

    Checks that NER entities are correctly set.
    Also checks that constituency & sentiment are set on the sentences.
    """
    text = "John Bauer works at Stanford"
    doc = pipeline(text)
    assert len(doc.ents) == 2
    serialized = doc.to_serialized()
    doc2 = Document.from_serialized(serialized)
    assert len(doc2.sentences) == 1
    assert len(doc2.ents) == 2
    assert doc.sentences[0].constituency == doc2.sentences[0].constituency
    assert doc.sentences[0].sentiment == doc2.sentences[0].sentiment
