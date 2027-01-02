"""Select graph construction independently of the author and its persistent cache."""

import os

# Pydantic builds the ordered author model when the package is imported.
# Keep one wire contract per interpreter, including protocol and cache users.
_AUTHOR = os.getenv('MAKE_MAGIC_AUTHOR_CONTRACT')
if _AUTHOR not in (None, 'canonical'):
    raise ValueError('Leave MAKE_MAGIC_AUTHOR_CONTRACT unset or select canonical')
CANONICAL = _AUTHOR == 'canonical'


def check_author() -> None:
    """Changing the author requires a fresh interpreter, never a partial reload."""
    if os.getenv('MAKE_MAGIC_AUTHOR_CONTRACT') != _AUTHOR:
        raise ValueError('Start a fresh process to change MAKE_MAGIC_AUTHOR_CONTRACT')
    if CANONICAL and os.getenv('MAKE_MAGIC_GRAPH_BUILDER') != 'direct':
        raise ValueError('The canonical author requires MAKE_MAGIC_GRAPH_BUILDER=direct')


check_author()


def direct_enabled() -> bool:
    """Read at use time so one process can replay a declaration through either builder."""
    check_author()
    value = os.environ.get('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    if value not in ('reader', 'direct'):
        raise ValueError("MAKE_MAGIC_GRAPH_BUILDER must be 'reader' or 'direct'")
    return value == 'direct'
