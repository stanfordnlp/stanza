"""
Capture the stanza logs to files, for the tests of the grep_logs scripts

The most likely way for a grep_logs script to break is a change to the
log messages it reads, so its tests train a tiny model, write the logs
of the training and evaluation to files, and read those files
"""

from contextlib import contextmanager
import logging

import stanza

@contextmanager
def capture_log(filename):
    """
    Write the stanza logs to filename instead of stderr, in the format the stanza log handler uses
    """
    handler = logging.FileHandler(filename, encoding="utf-8")
    handler.setFormatter(stanza.log_formatter)
    logger = logging.getLogger('stanza')
    has_stderr_handler = stanza.log_handler in logger.handlers
    if has_stderr_handler:
        logger.removeHandler(stanza.log_handler)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        if has_stderr_handler:
            logger.addHandler(stanza.log_handler)

def concatenate(output_filename, *filenames):
    """
    Write the contents of filenames to output_filename, as if one run logged all of them, and return output_filename
    """
    with open(output_filename, "w", encoding="utf-8") as fout:
        for filename in filenames:
            with open(filename, encoding="utf-8") as fin:
                fout.write(fin.read())
    return output_filename
