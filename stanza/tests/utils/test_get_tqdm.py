"""
Test that get_tqdm hides the progress bars along with a logger's output
"""

import logging

import pytest

from stanza.utils.get_tqdm import get_tqdm

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def test_logger_tqdm(caplog):
    logger = logging.getLogger('stanza.test_get_tqdm')
    tqdm = get_tqdm(logger)

    # the logger is checked each time a bar is created, not when get_tqdm is called
    caplog.set_level(logging.WARNING, logger='stanza.test_get_tqdm')
    with tqdm(range(3)) as bar:
        assert bar.disable
    # an explicit disable is left alone
    with tqdm(range(3), disable=False) as bar:
        assert not bar.disable

    caplog.set_level(logging.INFO, logger='stanza.test_get_tqdm')
    with tqdm(range(3), disable=False) as bar:
        assert not bar.disable

    tqdm = get_tqdm(logger, level=logging.DEBUG)
    with tqdm(range(3)) as bar:
        assert bar.disable
