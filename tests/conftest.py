"""Shared test fixtures. All tests are CPU-only, tiny tensors, no dataset I/O."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(42)
    yield
