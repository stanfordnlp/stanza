import logging
import sys

def choose_tqdm():
    """
    Return a tqdm appropriate for the console, a file, a notebook, etc

    from @tcrimi at https://github.com/tqdm/tqdm/issues/506
    """
    ipy_str = ""
    try:
        from IPython import get_ipython
        ipy_str = str(type(get_ipython()))
    except ImportError:
        pass

    if 'zmqshell' in ipy_str:
        from tqdm import tqdm_notebook as tqdm
        return tqdm
    if 'terminal' in ipy_str:
        from tqdm import tqdm
        return tqdm

    if sys.stderr is not None and hasattr(sys.stderr, "isatty") and sys.stderr.isatty():
        from tqdm import tqdm
        return tqdm

    from tqdm import tqdm
    def hidden_tqdm(*args, **kwargs):
        if "disable" in kwargs:
            return tqdm(*args, **kwargs)
        kwargs["disable"] = True
        return tqdm(*args, **kwargs)

    return hidden_tqdm


def get_tqdm(logger=None, level=logging.INFO):
    """
    Return a tqdm appropriate for the situation

    imports tqdm depending on if we're at a console, redir to a file, notebook, etc

    This replaces `import tqdm`, so for example, you do this:
      from stanza.utils.get_tqdm import get_tqdm
      tqdm = get_tqdm()
    then do this when you want a scroll bar or regular iterator depending on context:
      tqdm(list)

    If there is no tty, the returned tqdm will always be disabled
    unless disable=False is specifically set.

    If a logger is given, the progress bars are also disabled whenever
    that logger would not log a message at the given level, so the
    progress bars are hidden along with the logging.  This is checked
    each time a progress bar is created.
    """
    tqdm = choose_tqdm()
    if logger is None:
        return tqdm

    def logger_tqdm(*args, **kwargs):
        if "disable" not in kwargs and not logger.isEnabledFor(level):
            kwargs["disable"] = True
        return tqdm(*args, **kwargs)

    return logger_tqdm
