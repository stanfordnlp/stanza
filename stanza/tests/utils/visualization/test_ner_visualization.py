"""
Test the NER visualization, using small documents built by hand so that no models are needed
"""

import re

import pytest

pytest.importorskip("spacy")

from stanza.models.common.doc import Document
from stanza.utils.visualization import ner_visualization
from stanza.utils.visualization.ner_visualization import RTL_OVERRIDE, rtl_label, visualize_ner_doc

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

EN_WORDS = [("Obama", "S-PER"), ("visited", "O"), ("Cairo", "S-LOC"), ("with", "O"), ("Google", "S-ORG")]

# "Barack Obama visited Cairo with Google"
AR_WORDS = [("زار", "O"), ("باراك", "B-PER"), ("أوباما", "E-PER"), ("القاهرة", "S-LOC"), ("مع", "O"), ("جوجل", "S-ORG")]

COLORS = {"PER": "pink", "LOC": "linear-gradient(90deg, #aa9cfc, #fc9ce7)", "ORG": "yellow"}

# the color displacy uses for a label it doesn't know
DEFAULT_COLOR = "#ddd"

ENTITY_RE = re.compile(r'<mark[^>]*background: ([^;]+);.*?<span[^>]*>([^<]*)</span>', re.DOTALL)


def build_doc(words):
    tokens = []
    start_char = 0
    for idx, (text, ner) in enumerate(words):
        end_char = start_char + len(text)
        tokens.append({"id": idx + 1, "text": text, "ner": ner, "start_char": start_char, "end_char": end_char})
        start_char = end_char + 1
    doc = Document([tokens], text=" ".join(text for text, _ in words))
    doc.build_ents()
    return doc


@pytest.fixture
def render(monkeypatch):
    """
    Returns a function which visualizes words and returns the (label, color) pairs in the HTML displacy produces
    """
    pages = []
    displacy_render = ner_visualization.displacy.render

    def capture_render(*args, **kwargs):
        # jupyter=False makes displacy return the HTML, even if the tests are run in a notebook
        pages.append(displacy_render(*args, jupyter=False, **kwargs))

    monkeypatch.setattr(ner_visualization.displacy, "render", capture_render)

    def run(words, language, **kwargs):
        pages.clear()
        visualize_ner_doc(build_doc(words), language, **kwargs)
        assert len(pages) == 1
        return [(label, color) for color, label in ENTITY_RE.findall(pages[0])]

    return run


def test_rtl_label():
    assert rtl_label("PER") == RTL_OVERRIDE + "REP"
    assert rtl_label(rtl_label("PER")) == rtl_label("PER")


def test_ltr(render):
    assert [label for label, _ in render(EN_WORDS, "en")] == ["PER", "LOC", "ORG"]
    assert render(EN_WORDS, "en", colors=COLORS) == list(COLORS.items())
    assert render(EN_WORDS, "en", select=["LOC"], colors=COLORS) == [("LOC", COLORS["LOC"])]


def test_rtl_labels(render):
    assert [label for label, _ in render(AR_WORDS, "ar")] == [rtl_label(x) for x in ("PER", "LOC", "ORG")]


@pytest.mark.parametrize("num_extra", range(10))
def test_rtl_colors(render, num_extra):
    """
    The colors should be used for RTL languages, no matter how many there are

    Several sizes are tested because changing a dict while iterating
    over it can work, raise an error, or skip items, depending on its size.
    """
    colors = {"X%d" % i: "red" for i in range(num_extra)}
    colors.update(COLORS)
    original = dict(colors)
    assert render(AR_WORDS, "ar", colors=colors) == [(rtl_label(x), color) for x, color in COLORS.items()]
    # the caller's colors should not be changed
    assert colors == original


def test_rtl_one_color(render):
    expected = [(rtl_label("PER"), "pink"), (rtl_label("LOC"), DEFAULT_COLOR), (rtl_label("ORG"), DEFAULT_COLOR)]
    assert render(AR_WORDS, "ar", colors={"PER": "pink"}) == expected
    # labels which are already in the RTL format also work
    assert render(AR_WORDS, "ar", colors={rtl_label("PER"): "pink"}) == expected


def test_rtl_select(render):
    select = ["PER", "ORG"]
    assert [label for label, _ in render(AR_WORDS, "ar", select=select)] == [rtl_label("PER"), rtl_label("ORG")]
    assert select == ["PER", "ORG"]
    assert render(AR_WORDS, "ar", select=["LOC"], colors=COLORS) == [(rtl_label("LOC"), COLORS["LOC"])]
