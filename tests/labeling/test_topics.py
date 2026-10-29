"""Tests for :mod:`beliefwm.labeling.topics`."""

from __future__ import annotations

import pytest

from beliefwm.data.catalog import DATASETS
from beliefwm.labeling.topics import TOPICS, get_topic


@pytest.mark.parametrize("key", sorted(TOPICS))
def test_topic_rubric_covers_the_five_point_scale(key: str) -> None:
    topic = TOPICS[key]
    assert len(topic.rubric) == 5
    assert all(1 <= example.rating <= 5 for example in topic.examples)


def test_every_catalog_dataset_has_its_topic() -> None:
    assert {spec.topic for spec in DATASETS} <= set(TOPICS)


def test_unknown_topic() -> None:
    with pytest.raises(KeyError, match="unknown topic"):
        get_topic("trump_2020")
