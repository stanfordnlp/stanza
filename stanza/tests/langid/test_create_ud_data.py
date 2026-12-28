"""
Tests for building langid data from UD files
"""

import pytest

from stanza.models.langid import create_ud_data

pytestmark = [pytest.mark.travis]

WORDS = ["river", "stone", "garden", "window", "letter", "orange", "silver", "market", "winter", "candle"]


def test_text_line_without_space(tmp_path):
    conllu_path = tmp_path / "vi_vtb-ud-test.conllu"
    conllu_path.write_text("# text = Tôi đi học\n1\tTôi\n\n# text =Tôi đi làm\n1\tTôi\n", encoding="utf-8")
    assert create_ud_data.sentences_from_file(conllu_path) == ["Tôi đi học", "Tôi đi làm"]
