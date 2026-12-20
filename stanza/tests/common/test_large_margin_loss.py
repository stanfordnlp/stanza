"""
Unit tests for LargeMarginInSoftmaxLoss.
"""

import pytest
import torch

from stanza.models.common.large_margin_loss import LargeMarginInSoftmaxLoss

pytestmark = [pytest.mark.travis]


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("deg_logit", [None, 1.0])
def test_ignore_index_default_minus_100(reduction, deg_logit):
    torch.manual_seed(0)
    logits = torch.randn(5, 4, requires_grad=True)
    targets = torch.tensor([0, -100, 2, -100, 3])
    valid = targets != -100

    loss_fn = LargeMarginInSoftmaxLoss(reg_lambda=0.3, deg_logit=deg_logit, ignore_index=-100, reduction=reduction)
    out = loss_fn(logits, targets)

    ref_logits = logits.detach()[valid].clone().requires_grad_(True)
    ref_out = loss_fn(ref_logits, targets[valid])

    if reduction == "none":
        assert torch.allclose(out[valid], ref_out)
        assert torch.equal(out[~valid], torch.zeros_like(out[~valid]))
        out.sum().backward()
        ref_out.sum().backward()
    else:
        assert torch.allclose(out, ref_out)
        out.backward()
        ref_out.backward()

    assert torch.allclose(logits.grad[valid], ref_logits.grad)
    assert torch.equal(logits.grad[~valid], torch.zeros_like(logits.grad[~valid]))


@pytest.mark.parametrize("ignore_index", [0, -1])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_ignore_index_valid_or_negative_class_excluded_from_reg(ignore_index, reduction):
    torch.manual_seed(1)
    logits = torch.randn(4, 5, requires_grad=True)
    targets = torch.tensor([1, ignore_index, 3, ignore_index])
    valid = targets != ignore_index

    loss_fn = LargeMarginInSoftmaxLoss(reg_lambda=0.3, ignore_index=ignore_index, reduction=reduction)
    out = loss_fn(logits, targets)

    ref_logits = logits.detach()[valid].clone().requires_grad_(True)
    ref_out = loss_fn(ref_logits, targets[valid])

    if reduction == "none":
        assert torch.allclose(out[valid], ref_out)
        assert torch.equal(out[~valid], torch.zeros_like(out[~valid]))
        out.sum().backward()
        ref_out.sum().backward()
    else:
        assert torch.allclose(out, ref_out)
        out.backward()
        ref_out.backward()

    assert torch.allclose(logits.grad[valid], ref_logits.grad)
    assert torch.equal(logits.grad[~valid], torch.zeros_like(logits.grad[~valid]))


@pytest.mark.parametrize("reduction", ["sum", "none"])
def test_all_ignored_targets_returns_zero(reduction):
    torch.manual_seed(2)
    logits = torch.randn(3, 4, requires_grad=True)
    targets = torch.full((3,), -100, dtype=torch.long)

    loss_fn = LargeMarginInSoftmaxLoss(reg_lambda=0.3, ignore_index=-100, reduction=reduction)
    out = loss_fn(logits, targets)

    assert torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))
