"""Narrow historical branch assertions to fixtures that exercise that compiler."""

from pipeline.transforms.strategy.card_rules import Extraction
from pipeline.transforms.strategy.direct_abilities import DirectEdges


def branches(result: Extraction | DirectEdges) -> Extraction:
    """Require the expected reader as well as every assertion on its output."""
    assert isinstance(result, Extraction)
    return result
