"""
Unit tests for UI Module & Generator Integration
"""

import pytest
from ui.studio import GENERATOR_REGISTRY
from generators.base_generator import BaseArtGenerator


def test_generator_registry():
    # 11 generators registered (9 original + Typography + Network)
    assert len(GENERATOR_REGISTRY) == 11
    for name, (gen_class, tags) in GENERATOR_REGISTRY.items():
        assert issubclass(gen_class, BaseArtGenerator)
        instance = gen_class()
        assert len(instance.name) > 0
        assert instance.category in ("abstract", "landscape", "portrait", "typography", "network")
        assert len(instance.description) > 0
        assert isinstance(tags, list) and len(tags) > 0
