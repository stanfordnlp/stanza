"""
Keeps an LSTM in TreeStack form.

The TreeStack nodes keep the hx and cx for the LSTM, along with a
"value" which represents whatever the user needs to store.

The TreeStacks can be ppped to get back to the previous LSTM state.

The module itself implements three methods: initial_state, push_states, output
"""

from collections import namedtuple

import torch
import torch.nn as nn

from stanza.models.common.data import get_long_tensor_deferred
from stanza.models.common.utils import initialize_forget_gate_bias
from stanza.models.constituency.tree_stack import TreeStack

# lstm_hx and lstm_cx are the num_layers x B x hidden_size states of the
# whole batch this node was built in, and output is the B x hidden_size
# last layer output of that batch.  row is this node's index in the batch.
# Keeping the batch tensors, rather than slicing out each node's row,
# lets the next step gather the rows it needs with a few index ops
Node = namedtuple("Node", ['value', 'lstm_hx', 'lstm_cx', 'output', 'row'])

def gather_rows(nodes, fields):
    """
    Gather the rows of the given nodes from their batch tensors

    fields is a list of (field name, batch dimension) pairs.  All of
    the fields of a node must come from the same batch.

    Returns one tensor per field, with the rows in the order of nodes
    """
    first = nodes[0]
    first_source = getattr(first, fields[0][0])
    rows = [node.row for node in nodes]
    if all(getattr(node, fields[0][0]) is first_source for node in nodes):
        if rows == list(range(first_source.shape[fields[0][1]])):
            # the entire batch, in order
            return [getattr(first, field) for field, _ in fields]
        index = get_long_tensor_deferred(rows, first_source.device)
        return [getattr(first, field).index_select(dim, index) for field, dim in fields]

    # the nodes come from several batches.  gather from each batch,
    # then put the rows back in the order of nodes
    groups = {}
    for position, node in enumerate(nodes):
        key = id(getattr(node, fields[0][0]))
        if key not in groups:
            groups[key] = (node, [], [])
        groups[key][1].append(node.row)
        groups[key][2].append(position)
    gathered_positions = [position for _, _, positions in groups.values() for position in positions]
    inverse = [0] * len(nodes)
    for gathered_idx, position in enumerate(gathered_positions):
        inverse[position] = gathered_idx
    # copy all of the indices to the device at once
    all_indices = get_long_tensor_deferred([row for _, group_rows, _ in groups.values() for row in group_rows] + inverse, first_source.device)
    group_indices = []
    start = 0
    for _, group_rows, _ in groups.values():
        group_indices.append(all_indices[start:start+len(group_rows)])
        start += len(group_rows)
    inverse = all_indices[start:]

    results = []
    for field, dim in fields:
        pieces = [getattr(node, field).index_select(dim, index) for (node, _, _), index in zip(groups.values(), group_indices)]
        results.append(torch.cat(pieces, dim=dim).index_select(dim, inverse))
    return results

class LSTMTreeStack(nn.Module):
    def __init__(self, input_size, hidden_size, num_lstm_layers, dropout, uses_boundary_vector, input_dropout, forget_bias):
        """
        Prepare LSTM and parameters

        input_size: dimension of the inputs to the LSTM
        hidden_size: LSTM internal & output dimension
        num_lstm_layers: how many layers of LSTM to use
        dropout: value of the LSTM dropout
        uses_boundary_vector: if set, learn a start_embedding parameter.  otherwise, use zeros
        input_dropout: an nn.Module to dropout inputs.  TODO: allow a float parameter as well
        """
        super().__init__()

        self.uses_boundary_vector = uses_boundary_vector

        # The start embedding needs to be input_size as we put it through the LSTM
        if uses_boundary_vector:
            self.register_parameter('start_embedding', torch.nn.Parameter(0.2 * torch.randn(input_size, requires_grad=True)))
        else:
            self.register_buffer('input_zeros',  torch.zeros(num_lstm_layers, input_size))
            self.register_buffer('hidden_zeros', torch.zeros(num_lstm_layers, hidden_size))

        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_lstm_layers, dropout=dropout)
        self.input_dropout = input_dropout

        if forget_bias is not None:
            initialize_forget_gate_bias(self.lstm, forget_bias)

    def initial_state(self, initial_value=None):
        """
        Return an initial state, either based on zeros or based on the initial embedding and LSTM

        Note that LSTM start operation is already batched, in a sense
        The subsequent batch built this way will be used for batch_size trees

        Returns a stack with None value, hx & cx either based on the
        start_embedding or zeros, and no parent.
        """
        if self.uses_boundary_vector:
            start = self.start_embedding.unsqueeze(0).unsqueeze(0)
            output, (hx, cx) = self.lstm(start)
            output = output[0]
        else:
            hx = self.hidden_zeros.unsqueeze(1)
            cx = hx
            # for the initial state, the last layer output is the last layer of hx
            output = hx[-1]

        # the initial state is a batch of size 1
        return TreeStack(value=Node(initial_value, hx, cx, output, 0), parent=None, length=1)

    def push_states(self, stacks, values, inputs):
        """
        Starting from a list of current stacks, put the inputs through the LSTM and build new stack nodes.

        B = stacks.len() = values.len()

        inputs must be of shape 1 x B x input_size
        """
        inputs = self.input_dropout(inputs)

        hx, cx = gather_rows([t.value for t in stacks], [('lstm_hx', 1), ('lstm_cx', 1)])
        output, (hx, cx) = self.lstm(inputs, (hx, cx))

        # output shape: (1, batch, hidden_size) since input is one step
        last_layer = output[0]  # (batch, hidden_size)

        new_stacks = [stack.push(Node(transition, hx, cx, last_layer, i))
                      for i, (stack, transition) in enumerate(zip(stacks, values))]
        return new_stacks

    def output(self, stack):
        """
        Return the last layer of the lstm_hx as the output from a stack

        Refactored so that alternate structures have an easy way of getting the output
        """
        node = stack.value
        return node.output[node.row]

    def outputs(self, stacks):
        """
        Return the outputs of a list of stacks as one B x hidden_size tensor
        """
        return gather_rows([stack.value for stack in stacks], [('output', 0)])[0]
