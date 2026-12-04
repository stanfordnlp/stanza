import math

import pytest

import torch

from stanza import Pipeline
from stanza.models.constituency.positional_encoding import SinusoidalEncoding, AddSinusoidalEncoding, ConcatSinusoidalEncoding

from stanza.tests import *

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]


def test_positional_encoding():
    encoding = SinusoidalEncoding(model_dim=10, max_len=6)
    foo = encoding(torch.tensor([5]))
    assert foo.shape == (1, 10)

def test_values():
    """
    Check the table against the formula from Attention Is All You Need
    """
    model_dim = 16
    encoding = SinusoidalEncoding(model_dim=model_dim, max_len=50)
    for pos in (0, 1, 7, 49):
        for i in range(model_dim // 2):
            angle = pos / (10000 ** (2 * i / model_dim))
            assert encoding.pe[pos, 2*i].item() == pytest.approx(math.sin(angle), abs=1e-5)
            assert encoding.pe[pos, 2*i+1].item() == pytest.approx(math.cos(angle), abs=1e-5)

def test_resize():
    encoding = SinusoidalEncoding(model_dim=10, max_len=3)
    foo = encoding(torch.tensor([5]))
    assert foo.shape == (1, 10)


def test_arange():
    encoding = SinusoidalEncoding(model_dim=10, max_len=2)
    foo = encoding(torch.arange(4))
    assert foo.shape == (4, 10)
    assert encoding.max_len() == 4

def test_add():
    encoding = AddSinusoidalEncoding(d_model=10, max_len=4)
    x = torch.zeros(1, 4, 10)
    y = encoding(x)

    r = torch.randn(1, 4, 10)
    r2 = encoding(r)

    assert torch.allclose(r2 - r, y, atol=1e-07)

    r = torch.randn(2, 4, 10)
    r2 = encoding(r)

    assert torch.allclose(r2[0] - r[0], y, atol=1e-07)
    assert torch.allclose(r2[1] - r[1], y, atol=1e-07)


def test_list_input():
    encoding = SinusoidalEncoding(model_dim=10, max_len=3)
    foo = encoding([0, 5])
    assert foo.shape == (2, 10)
    assert encoding.max_len() == 6
    assert torch.equal(foo, encoding(torch.tensor([0, 5])))

def test_positions():
    """
    positions(n) is the same as encoding arange(n), including when the table needs to grow
    """
    encoding = SinusoidalEncoding(model_dim=10, max_len=3)
    foo = encoding.positions(7)
    assert encoding.max_len() == 7
    assert torch.equal(foo, encoding(torch.arange(7)))
    assert torch.equal(encoding.positions(2), encoding(torch.arange(2)))

def test_concat():
    encoding = ConcatSinusoidalEncoding(d_model=6, max_len=2)
    x = torch.randn(3, 5, 4)
    y = encoding(x)
    assert y.shape == (3, 5, 10)
    assert torch.equal(y[:, :, :4], x)
    for batch in range(3):
        assert torch.equal(y[batch, :, 4:], encoding.encoding(torch.arange(5)))
