"""Select graph construction independently of the author and its persistent cache."""

import os


def direct_enabled() -> bool:
    """Read at use time so one process can replay a declaration through either builder."""
    value = os.environ.get('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    if value not in ('reader', 'direct'):
        raise ValueError("MAKE_MAGIC_GRAPH_BUILDER must be 'reader' or 'direct'")
    return value == 'direct'
