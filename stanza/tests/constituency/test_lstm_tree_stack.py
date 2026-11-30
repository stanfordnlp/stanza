"""
Tests for gathering the batched LSTM states in LSTMTreeStack
"""

import pytest
import torch

from stanza.models.constituency.lstm_tree_stack import LSTMTreeStack, Node, gather_rows

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

def build_batch(batch_size, seed):
    torch.manual_seed(seed)
    hx = torch.randn(2, batch_size, 5, requires_grad=True)
    cx = torch.randn(2, batch_size, 5, requires_grad=True)
    output = torch.randn(batch_size, 5, requires_grad=True)
    return [Node(None, hx, cx, output, row) for row in range(batch_size)]

def expected(nodes):
    hx = torch.stack([node.lstm_hx[:, node.row, :] for node in nodes], dim=1)
    cx = torch.stack([node.lstm_cx[:, node.row, :] for node in nodes], dim=1)
    output = torch.stack([node.output[node.row] for node in nodes], dim=0)
    return hx, cx, output

FIELDS = [('lstm_hx', 1), ('lstm_cx', 1), ('output', 0)]

def test_whole_batch():
    """
    The whole batch in order is returned as is
    """
    nodes = build_batch(4, 1000)
    hx, cx, output = gather_rows(nodes, FIELDS)
    assert hx is nodes[0].lstm_hx
    assert cx is nodes[0].lstm_cx
    assert output is nodes[0].output

def test_one_batch_subset():
    nodes = build_batch(5, 1001)
    nodes = [nodes[3], nodes[0], nodes[4]]
    for result, expected_result in zip(gather_rows(nodes, FIELDS), expected(nodes)):
        assert torch.equal(result, expected_result)

def test_several_batches():
    """
    Nodes from different batches come back in the order they were given
    """
    first = build_batch(4, 1002)
    second = build_batch(3, 1003)
    third = build_batch(2, 1004)
    nodes = [second[2], first[0], third[1], first[3], second[0], first[1]]
    results = gather_rows(nodes, FIELDS)
    for result, expected_result in zip(results, expected(nodes)):
        assert torch.equal(result, expected_result)

    # the gradients should go back to the right rows of each batch
    sum(result.sum() for result in results).backward()
    for batch in (first, second, third):
        used = [node.row for node in nodes if node.lstm_hx is batch[0].lstm_hx]
        for row in range(batch[0].output.shape[0]):
            expected_grad = 1.0 if row in used else 0.0
            assert torch.all(batch[0].lstm_hx.grad[:, row, :] == expected_grad)
            assert torch.all(batch[0].output.grad[row] == expected_grad)

def test_push_pop():
    """
    Pushing on to stacks which were popped back to earlier batches
    gives the same results as running the LSTM on each stack separately
    """
    torch.manual_seed(1005)
    stack = LSTMTreeStack(input_size=3, hidden_size=5, num_lstm_layers=2, dropout=0.0,
                          uses_boundary_vector=True, input_dropout=torch.nn.Identity(), forget_bias=None)
    stack.eval()
    initial = stack.initial_state()
    stacks = [initial, initial, initial]
    first = stack.push_states(stacks, ["a", "b", "c"], torch.randn(1, 3, 3))
    second = stack.push_states(first, ["d", "e", "f"], torch.randn(1, 3, 3))
    # the stacks now have tops from three different batches
    mixed = [second[0], first[1], initial]
    inputs = torch.randn(1, 3, 3)
    third = stack.push_states(mixed, ["g", "h", "i"], inputs)
    outputs = stack.outputs(third)

    for idx, base in enumerate(mixed):
        hx = base.value.lstm_hx[:, base.value.row:base.value.row+1, :]
        cx = base.value.lstm_cx[:, base.value.row:base.value.row+1, :]
        output, _ = stack.lstm(inputs[:, idx:idx+1, :], (hx, cx))
        assert torch.allclose(outputs[idx], output[0, 0], atol=1e-6)
        assert torch.equal(outputs[idx], stack.output(third[idx]))
