from collections import Counter, namedtuple
from enum import Enum
import warnings

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from stanza.models.common.data import get_long_tensor_deferred
from stanza.models.common.utils import build_nonlinearity, unsort
from stanza.models.common.vocab import VOCAB_PREFIX_SIZE
from stanza.models.depparse.model import BaseParser, EmbeddingParser
from stanza.models.depparse.transition import dynamic_oracle
from stanza.models.depparse.transition.state import describe_state, state_from_text, states_from_data_batch, BatchEmbeddings, ChosenArcs, TransitionLSTMEmbedding, SubtreeLSTMEmbedding
from stanza.models.depparse.transition.transitions import Shift, Finalize, ProjectiveLeft, ProjectiveRight, NonprojectiveLeft, NonprojectiveRight

# A few notes on some experiments crossvalidating the hyperparameters for this model
#
# On some experiments with the original combination method
#   (no transformer of the word vectors):
# Adam topped out around 87 LAS dev set
# AdaDelta seems to work better
# LAS dev score:
#    LR     WD       LAS
#   1.0   0.02     19.16
#   1.0   0.01     32.27
#   1.0   0.002    73.98
#   1.0   0.001    80.18
#   1.0   0.0005   83.54
#   1.0   0.0002   87.04
#   1.0   0.0001   87.42
#   1.0   0.00005  87.65
#   1.0   0.00002  87.76
#   1.0   0.00001  87.81
#   1.0   0.000005 87.86
#
#   2.0   0.002    74.84
#   2.0   0.0005   84.59
#   2.0   0.0002   86.99
#   2.0   0.00005  87.84
#   2.0   0.00002  87.92
#   2.0   0.00001  88.07
#   2.0   0.000005 88.05
#
#   5.0   0.0002   85.41
#   5.0   0.0001   87.39
#   5.0   0.00005  87.35
#   5.0   0.00002  88.01
#   5.0   0.00001  87.36
#   5.0   0.000005 87.54
#
# Continued training from one of the base models, using Adam with the default beta:
#
#    lr     dev
# 0.00003  0.8884
# 0.00005  0.8881
# 0.00008  0.8895
# 0.0001   0.8893
# 0.0002   0.8895
# 0.0003   0.8892
# 0.0005   0.8865
# 0.001    0.8865
# 0.002    0.8817
# 0.003    0.8760
# 0.005    0.8609
# 0.01     0.7893
# 0.02     0.6428
#
# Using beta=0.999 (like the pytorch default) might be slightly better:
#
#   lr      dev
# 0.00008  88.93
# 0.0001   89.01
# 0.0002   89.05
# 0.0003   88.90
#
# We experimented with a wide variety of subtree combination methods,
# but unfortunately the one that worked the best was simply passing through
# the original embedding of the word for the embedding of the new subtree

class SubtreeCombination(Enum):
    NONE             = 1
    LINEAR           = 2
    HEAD_LINEAR      = 3
    UNTIED_LINEAR    = 4
    BILINEAR         = 5
    MAX              = 6
    LSTM             = 7
    BILSTM           = 8

class BatchStats(namedtuple("BatchStats", ['batch_loss', 'transitions_correct', 'transitions_incorrect', 'repairs_used'])):
    @staticmethod
    def empty():
        return BatchStats(0.0, 0, 0, Counter())

    def __add__(self, other):
        transitions_correct = self.transitions_correct + other.transitions_correct
        transitions_incorrect = self.transitions_incorrect + other.transitions_incorrect
        repairs_used = self.repairs_used + other.repairs_used
        batch_loss = self.batch_loss + other.batch_loss
        return BatchStats(batch_loss, transitions_correct, transitions_incorrect, repairs_used)

    def __str__(self):
        stats = "Loss: %f\nT Correct: %d\nT Incorrect: %d" % (self.batch_loss, self.transitions_correct, self.transitions_incorrect)
        if len(self.repairs_used) > 0:
            repairs = "Oracle repairs:\n  %s" % "\n  ".join("%s (%s): %d" % (x.name, x.value, y) for x, y in self.repairs_used.most_common())
            stats = "%s\n%s" % (stats, repairs)
        return stats

# choose_transitions copies this many of the top scoring transitions to the CPU
# the highest scoring transition is almost always legal
CHOOSE_TOP_K = 4

class TransitionScores(namedtuple("TransitionScores", ['output_hx', 'output_lens', 'left_deprels', 'right_deprels', 'left_offsets', 'right_offsets', 'arc_hx'],
                                  defaults=[None])):
    """
    The scores of the possible transitions for a batch of states

    output_hx: batch x max_len logits, padded with -inf.  Columns for each state are
      0: Shift, 1: Finalize,
      2..word_position+1: left attachments to words 1..word_position
      then a right attachment for each head in current_heads[:-1]
    output_lens: the number of valid columns for each state
    left_deprels: one row of deprel logits for each left attachment of each state, or None
    right_deprels: same for the right attachments
    left_offsets: for each state, the row of left_deprels for its attachment to word 1,
      or None if the state has no possible attachments
    right_offsets: for each state, the row of right_deprels for its attachment to current_heads[0]
    arc_hx: with --transition_arc_attention, for each attention layer, the arcs
      whose keys and values are stored for that layer when an attachment is
      built: one row for each left attachment and then each right attachment
    """

class AttachmentCandidates(namedtuple("AttachmentCandidates", ['left_states', 'left_words', 'left_cols', 'left_tops',
                                                                 'right_states', 'right_words', 'right_cols', 'right_tops',
                                                                 'left_offsets', 'right_offsets', 'output_lens',
                                                                 'top_states', 'top_words'])):
    """
    The possible attachments for a batch of states, as built by attachment_candidates

    For each left attachment candidate, the index of its state, the word
    which would be the head of the top of the stack, its column in the
    output (see TransitionScores), and the index of its state in top_states.
    The right attachment candidates are the same, with the word being the
    head on the stack which would be the dependent of the top of the stack.

    left_offsets, right_offsets, and output_lens are as in TransitionScores.
    top_states are the states with any possible attachments, and top_words
    are the words at the top of their stacks.
    """

def attachment_candidates(states):
    """
    Collect the possible attachments for a batch of states, so that they can be scored in one batch
    """
    #   left attachments: the top of the stack is the dependent of any word 1..word_position
    #   right attachments: any other head on the stack is a dependent of the top of the stack
    # the output columns for each state are
    #   0: Shift, 1: Finalize,
    #   2..word_position+1: left attachments to words 1..word_position
    #   then a right attachment for each head in current_heads[:-1]
    left_states, left_words, left_cols, left_tops = [], [], [], []
    right_states, right_words, right_cols, right_tops = [], [], [], []
    left_offsets, right_offsets = [], []
    output_lens = []
    # the states which have attachments, and the word at the top of each of their stacks
    top_states, top_words = [], []
    for state_idx, state in enumerate(states):
        if len(state.current_heads) <= 1:
            left_offsets.append(None)
            right_offsets.append(None)
            output_lens.append(2)
            continue
        top_idx = len(top_states)
        top_states.append(state_idx)
        top_words.append(state.current_heads[-1])

        left_offsets.append(len(left_words))
        left_states.extend([state_idx] * state.word_position)
        left_words.extend(range(1, state.word_position+1))
        left_cols.extend(range(2, state.word_position+2))
        left_tops.extend([top_idx] * state.word_position)

        right_offsets.append(len(right_words))
        num_right = len(state.current_heads) - 1
        right_states.extend([state_idx] * num_right)
        right_words.extend(state.current_heads[:-1])
        right_cols.extend(range(state.word_position+2, state.word_position+2+num_right))
        right_tops.extend([top_idx] * num_right)
        output_lens.append(state.word_position + 2 + num_right)

    return AttachmentCandidates(left_states, left_words, left_cols, left_tops,
                                right_states, right_words, right_cols, right_tops,
                                left_offsets, right_offsets, output_lens,
                                top_states, top_words)

# distances 1..4 each have their own bucket, then 5-7, 8-15, 16-31, 32-63, 64+
NUM_DISTANCE_BUCKETS = 10

def distance_bucket(distance):
    if distance <= 4:
        return distance
    return min(distance.bit_length() + 2, NUM_DISTANCE_BUCKETS - 1)

# distance_bucket(d) for each distance d, extended as needed for longer sentences
DISTANCE_BUCKETS = [distance_bucket(distance) for distance in range(256)]

def distance_buckets(max_distance):
    """
    Returns a list of the buckets of the distances 0..max_distance
    """
    while max_distance >= len(DISTANCE_BUCKETS):
        DISTANCE_BUCKETS.append(distance_bucket(len(DISTANCE_BUCKETS)))
    return DISTANCE_BUCKETS[:max_distance+1]

# the stack position of an attachment candidate:
#   a word to the left of the top of the stack which already has a head
STACK_ATTACHED_WORD = 0
#   1..MAX_STACK_DEPTH: a head on the stack, at that depth below the top,
#   so depth 1 is a projective attachment.  deeper heads are MAX_STACK_DEPTH
MAX_STACK_DEPTH = 4
#   the top of the stack or a word in its subtree, which the top can't attach to
STACK_TOP_SUBTREE = MAX_STACK_DEPTH + 1
NUM_STACK_POSITIONS = STACK_TOP_SUBTREE + 1

def candidate_slots(states):
    """
    Returns the position of each attachment candidate among its own state's candidates

    The candidates are in the same order as attachment_candidates:
    the left attachments of each state, then the right attachments.
    Within a state, the left attachments come first.
    """
    left_slots, right_slots = [], []
    for state in states:
        num_heads = len(state.current_heads)
        if num_heads <= 1:
            continue
        left_slots.extend(range(state.word_position))
        right_slots.extend(range(state.word_position, state.word_position + num_heads - 1))
    return left_slots + right_slots

def candidate_positions(states):
    """
    Returns the distance buckets and stack positions of the attachment candidates

    The candidates are in the same order as attachment_candidates:
    the left attachments of each state, then the right attachments.
    The distance is between the candidate word and the top of the stack.
    """
    left_distances, left_positions = [], []
    right_distances, right_positions = [], []
    for state in states:
        heads = state.current_heads
        if len(heads) <= 1:
            continue
        top = heads[-1]
        word_position = state.word_position
        buckets = distance_buckets(word_position)

        # left: words 1..word_position, which are top-1..1 to the left of
        # the top, the top itself, then the top's subtree to its right
        left_distances.extend(buckets[top-1:0:-1])
        left_distances.extend(buckets[:word_position-top+1])
        positions = [STACK_ATTACHED_WORD] * (top - 1)
        for depth, head in enumerate(reversed(heads[:-1]), start=1):
            positions[head - 1] = min(depth, MAX_STACK_DEPTH)
        left_positions.extend(positions)
        left_positions.extend([STACK_TOP_SUBTREE] * (word_position - top + 1))

        # right: each other head on the stack, all to the left of the top
        right_distances.extend(buckets[top - head] for head in heads[:-1])
        right_positions.extend(min(depth, MAX_STACK_DEPTH) for depth in range(len(heads) - 1, 0, -1))
    return left_distances + right_distances, left_positions + right_positions

class ArcAttentionLayer(nn.Module):
    """
    One layer of attention from the attachment candidates to the arcs already built

    Each arc is stored as this layer's keys and values when it is built.
    The output is scaled by gate, which starts small, so the attention
    starts as a small part of each candidate's output

    With mlp_dim > 0, the attention is followed by a feed forward layer,
    also added to each candidate's output, scaled by mlp_gate
    """
    def __init__(self, arc_dim, attention_dim, mlp_dim=0):
        super().__init__()
        self.key_value = nn.Linear(arc_dim, attention_dim * 2)
        self.query = nn.Linear(arc_dim, attention_dim)
        self.output = nn.Linear(attention_dim, arc_dim)
        self.gate = nn.Parameter(torch.tensor(0.1))
        self.mlp_dim = mlp_dim
        if mlp_dim > 0:
            self.mlp_input = nn.Linear(arc_dim, mlp_dim)
            self.mlp_output = nn.Linear(mlp_dim, arc_dim)
            self.mlp_gate = nn.Parameter(torch.tensor(0.1))

    def feed_forward(self, arc_hx):
        """
        Returns the feed forward layer's output, scaled by mlp_gate, to be added to arc_hx

        Scaling the weights rather than the output means the backward pass
        doesn't need to keep the full size output for every candidate
        """
        hidden = torch.relu(self.mlp_input(arc_hx))
        return nn.functional.linear(hidden, self.mlp_output.weight * self.mlp_gate, self.mlp_output.bias * self.mlp_gate)

# The slot bias of each earlier state in SoftSkip starts here, and the
# previous state starts at 0.  With 8 slots, the previous state starts
# with about 89% of the weight
SKIP_BIAS_INIT = -4.0

class SoftSkip(nn.Module):
    """
    Soft skip connections for an LSTM run one step at a time

    Rather than always starting a step from the previous step's h & c,
    the step starts from a weighted average of the last num_slots
    states.  The weights come from attention, with the step's input and
    the previous state as the query and each earlier state as a key.
    The same weights are used for every layer of the LSTM, so a step
    continues from a mixture of whole earlier states.

    This is a soft version of the dynamic skip connections in
      Gui et al. (2019), Long Short-Term Memory with Dynamic Skip Connections
      https://arxiv.org/abs/1811.03873
    which choose one earlier state with a policy trained by REINFORCE.
    Averaging over earlier states is similar to the attention over
    earlier states in the LSTMN of
      Cheng, Dong, and Lapata (2016), Long Short-Term Memory-Networks for Machine Reading
      https://arxiv.org/abs/1601.06733

    Slot 0 is the previous state, and slot k is k steps before that.
    Each slot has a learned bias, which starts at 0 for the previous
    state and SKIP_BIAS_INIT for the rest.  The query starts at 0, so at
    the start of training most of the weight is on the previous state
    and the LSTM behaves much like an LSTM without the skips.
    """
    def __init__(self, input_dim, hidden_dim, num_slots, attention_dim):
        super().__init__()
        self.num_slots = num_slots
        self.attention_dim = attention_dim
        self.query = nn.Linear(input_dim + hidden_dim, attention_dim)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        self.key = nn.Linear(hidden_dim, attention_dim)
        slot_bias = torch.full((num_slots,), SKIP_BIAS_INIT)
        slot_bias[0] = 0.0
        self.slot_bias = nn.Parameter(slot_bias)

    def forward(self, inputs, h, c, valid_slots):
        """
        inputs:      batch x input_dim, the input for this step
        h, c:        layers x batch x num_slots x hidden_dim, the earlier states
        valid_slots: batch, the number of slots which hold a state.
                     slots past that are masked out

        Returns h & c of shape layers x batch x hidden_dim to start the step from,
        and the weights of the slots, batch x num_slots
        """
        top = h[-1]
        query = self.query(torch.cat([inputs, top[:, 0, :]], dim=1))
        keys = self.key(top)
        scores = torch.einsum('ba,bka->bk', query, keys) / (self.attention_dim ** 0.5) + self.slot_bias
        slots = torch.arange(self.num_slots, device=scores.device)
        scores = scores.masked_fill(slots.unsqueeze(0) >= valid_slots.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=1)
        h0 = torch.einsum('bk,lbkh->lbh', weights, h)
        c0 = torch.einsum('bk,lbkh->lbh', weights, c)
        return h0, c0, weights

class TransitionParser(EmbeddingParser):
    def __init__(self, args, vocab, emb_matrix=None, foundation_cache=None, bert_model=None, bert_tokenizer=None, force_bert_saved=False, peft_name=None):
        super().__init__(args, vocab, emb_matrix=emb_matrix, foundation_cache=foundation_cache, bert_model=bert_model, bert_tokenizer=bert_tokenizer, force_bert_saved=force_bert_saved, peft_name=peft_name)

        # recurrent layers
        # the parserlstm is already defined in the BaseParser
        relations = list(self.vocab['deprel'])
        self.relations = [x for x in relations[VOCAB_PREFIX_SIZE:] if x != 'root']
        self.relation_to_id = {x: idx for idx, x in enumerate(self.relations)}

        # transition_index() relies on this order
        self.transitions = [Shift(), Finalize()] + [ProjectiveLeft(deprel) for deprel in self.relations] + [ProjectiveRight(deprel) for deprel in self.relations]
        self.transition_embedding_dim = self.args['transition_embedding_dim']
        self.transition_hidden_dim = self.args['transition_hidden_dim']
        self.transition_embedding = nn.Embedding(num_embeddings = len(self.transitions),
                                                 embedding_dim = self.transition_embedding_dim)
        self.transition_lstm = nn.LSTM(input_size=self.transition_embedding_dim, hidden_size=self.transition_hidden_dim, num_layers=self.args['num_layers'], dropout=self.args['dropout'])
        # random note: this does properly train when built from a .zeros()
        # this is the transition LSTM input before any transitions,
        # so it is the size of a transition embedding
        self.transition_start = nn.Parameter(torch.zeros(self.transition_embedding_dim))
        self.transition_h0 = nn.Parameter(torch.zeros(self.args['num_layers'], self.args['transition_hidden_dim']))
        self.transition_c0 = nn.Parameter(torch.zeros(self.args['num_layers'], self.args['transition_hidden_dim']))

        self.partial_tree_lstm = nn.LSTM(input_size=self.args['hidden_dim'] * 2, hidden_size=self.args['hidden_dim'], num_layers=self.args['num_layers'], dropout=self.args['dropout'])
        self.partial_tree_start = nn.Parameter(torch.zeros(self.args['hidden_dim'] * 2))
        self.partial_tree_h0 = nn.Parameter(torch.zeros(self.args['num_layers'], self.args['hidden_dim']))
        self.partial_tree_c0 = nn.Parameter(torch.zeros(self.args['num_layers'], self.args['hidden_dim']))

        # with soft skips, each step of the transition LSTM or the stack
        # LSTM starts from a weighted average of its last few states
        # rather than only the previous state.  For the stack LSTM, the
        # earlier states are those after reading shorter prefixes of the
        # stack, so the top of the stack can be read as if some of the
        # heads below it were not there
        self.transition_skip = None
        transition_slots = self.args.get('transition_lstm_skip', 0)
        if transition_slots > 1:
            self.transition_skip = SoftSkip(self.transition_embedding_dim, self.transition_hidden_dim,
                                            transition_slots, self.args.get('transition_skip_dim', 32))
        self.partial_tree_skip = None
        stack_slots = self.args.get('transition_stack_skip', 0)
        if stack_slots > 1:
            self.partial_tree_skip = SoftSkip(self.args['hidden_dim'] * 2, self.args['hidden_dim'],
                                              stack_slots, self.args.get('transition_skip_dim', 32))

        # with lookahead, the scores also use the next word in the buffer,
        # or buffer_end once every word has been shifted
        self.lookahead = self.args.get('transition_lookahead', False)
        lookahead_dim = 0
        if self.lookahead:
            # this goes straight into a ReLU, which has no gradient at 0,
            # so unlike the LSTM start vectors it can't be initialized to zeros
            self.buffer_end = nn.Parameter(torch.randn(self.args['hidden_dim'] * 2) * 0.1)
            lookahead_dim = self.args['hidden_dim'] * 2

        self.nonlinearity = nn.ReLU()
        self.transition_subtree_nonlinearity = build_nonlinearity(self.args.get('transition_subtree_nonlinearity'))
        self.drop = nn.Dropout(self.args['dropout'])

        # the bidirectional LSTM is x2, adding in the partial trees is another x1
        self.word_hidden_dim = self.transition_hidden_dim + self.args['hidden_dim'] * 3 + lookahead_dim
        self.word_output_layers = nn.Sequential(self.nonlinearity,
                                                self.drop,
                                                nn.Linear(self.word_hidden_dim, self.word_hidden_dim),
                                                self.nonlinearity,
                                                self.drop,
                                                nn.Linear(self.word_hidden_dim, self.word_hidden_dim))
        self.merge_words_output_dim = self.args['transition_merge_words_output_dim']
        # attachment candidates can also use embeddings of their distance
        # from the top of the stack and of their position on the stack
        self.use_distance = self.args.get('transition_distance', False)
        self.use_stack_position = self.args.get('transition_stack_position', False)
        position_dim = 0
        if self.use_distance:
            self.distance_embedding = nn.Embedding(NUM_DISTANCE_BUCKETS, self.args['transition_position_dim'])
            position_dim += self.args['transition_position_dim']
        if self.use_stack_position:
            self.stack_position_embedding = nn.Embedding(NUM_STACK_POSITIONS, self.args['transition_position_dim'])
            position_dim += self.args['transition_position_dim']
        self.merge_hidden_dim = self.transition_hidden_dim + self.args['hidden_dim'] + lookahead_dim + self.merge_words_output_dim + position_dim
        # Splitting this into a left and right version is close,
        # but seems to be somewhat more accurate than one layer
        #  5 model dev avg LAS  baseline  merge-two-sides
        # de_gsd                 88.75     88.93
        # en_ewt                 93.40     93.41
        # fi_tdt                 92.65     92.75
        # it_vit                 89.99     90.03
        # ta_ttb                 72.21     72.05
        # zh-hans_gsdsimp        85.17     85.20
        #
        #  5 model test avg LAS baseline  merge-two-sides
        # de_gsd                 86.31     86.60
        # en_ewt                 93.30     93.29
        # fi_tdt                 92.76     92.86
        # it_vit                 90.15     90.29
        # ta_ttb                 68.77     68.90
        # zh-hans_gsdsimp        85.27     85.48
        # the scores of the attachment candidates can attend to the arcs already
        # built, with a residual connection, after merge_output
        self.use_arc_attention = self.args.get('transition_arc_attention', False)
        if self.use_arc_attention:
            attention_dim = self.args['transition_arc_attention_dim']
            if attention_dim % self.args['transition_arc_attention_heads'] != 0:
                raise ValueError("--transition_arc_attention_dim %d must be divisible by --transition_arc_attention_heads %d" %
                                 (attention_dim, self.args['transition_arc_attention_heads']))
            # each layer's queries are the previous layer's output
            # the feed forward layer's hidden size is the size of the arcs,
            # unless --transition_arc_attention_mlp_dim gives another size
            mlp_dim = 0
            if self.args.get('transition_arc_attention_mlp', False):
                mlp_dim = self.args.get('transition_arc_attention_mlp_dim', None) or self.merge_hidden_dim
            self.arc_attention_layers = nn.ModuleList([ArcAttentionLayer(self.merge_hidden_dim, attention_dim, mlp_dim)
                                                       for _ in range(self.args.get('transition_arc_attention_layers', 1))])
            # input: each layer's keys and values for an arc come from the
            #   arc's input to that layer, as in a transformer decoder
            # output: every layer's keys and values for an arc come from the
            #   arc's output from the last layer, so a stored arc includes
            #   what it took from the arcs built before it
            self.arc_attention_store = self.args.get('transition_arc_attention_store', 'input')
            # every state attends to this before its first arc, so the first
            # attachments have something to attend to, and it can act as a sink
            self.arc_start = nn.Parameter(torch.zeros(self.merge_hidden_dim))

        self.merge_output_left = nn.Sequential(self.nonlinearity,
                                               self.drop,
                                               nn.Linear(self.merge_hidden_dim, self.merge_hidden_dim),
                                               self.nonlinearity,
                                               self.drop,
                                               nn.Linear(self.merge_hidden_dim, self.merge_hidden_dim))
        self.merge_output_right = nn.Sequential(self.nonlinearity,
                                                self.drop,
                                                nn.Linear(self.merge_hidden_dim, self.merge_hidden_dim),
                                                self.nonlinearity,
                                                self.drop,
                                                nn.Linear(self.merge_hidden_dim, self.merge_hidden_dim))

        self.output_basic = nn.Linear(self.word_hidden_dim, 2)
        self.output_left_transition = nn.Linear(self.merge_hidden_dim, 1)
        self.output_right_transition = nn.Linear(self.merge_hidden_dim, 1)
        # this will be used to predict the relation if a transition is chosen
        self.output_left_deprel = nn.Linear(self.merge_hidden_dim, len(self.relations))
        self.output_right_deprel = nn.Linear(self.merge_hidden_dim, len(self.relations))

        # Previously we used one merge_words layer for both the right and left
        # Splitting it into two pieces makes a noticeable difference in accuracy
        # Splitting output_deprel into output_left_reprel and output_right_deprel
        #   also made a slight difference
        # On an experiment using transformers, on UD 2.17, repeated 5x
        # for averaging, using the adadelta optimizer but not the
        # second pass, we had
        #         combined   split_merge   split_relations
        #  de_gsd  88.09         88.33         88.41
        #  en_ewt  92.55         93.06         93.08
        #  it_vit  89.38         89.53         89.68
        # The first experiment with using a Bilinear layer instead of a Linear
        # greatly hurt scores and was much slower.  Perhaps it can be redone better
        #
        # Another experiment we tried was to greatly expand the width
        # of the merge_words layers, then use an attention-like softmax
        # to select which part of the wider output to use.
        # The first experiment with this wound up also being slower
        # and less effective.
        self.merge_words_right = nn.Linear(self.args['hidden_dim'] * 4, self.merge_words_output_dim)
        self.merge_words_left = nn.Linear(self.args['hidden_dim'] * 4, self.merge_words_output_dim)

        # TODO: again, left/right or include a relation embedding
        if self.args['transition_subtree_combination'] in (SubtreeCombination.LINEAR, SubtreeCombination.HEAD_LINEAR):
            self.merge_subtrees = nn.Linear(self.args['hidden_dim'] * 4, self.args['hidden_dim'] * 2)
        elif self.args['transition_subtree_combination'] is SubtreeCombination.UNTIED_LINEAR:
            self.merge_subtrees = nn.ModuleDict()
            for relation in self.relations:
                self.merge_subtrees[relation] = nn.Linear(self.args['hidden_dim'] * 4, self.args['hidden_dim'] * 2)
        elif self.args['transition_subtree_combination'] is SubtreeCombination.BILINEAR:
            self.merge_subtrees = nn.Bilinear(self.args['hidden_dim'] * 2, self.args['hidden_dim'] * 2, self.args['hidden_dim'] * 2)
        elif self.args['transition_subtree_combination'] is SubtreeCombination.MAX:
            self.reduce_linear = nn.Linear(self.args['hidden_dim'] * 2, self.args['hidden_dim'] * 2)
        elif self.args['transition_subtree_combination'] is SubtreeCombination.NONE:
            pass
        elif self.args['transition_subtree_combination'] is SubtreeCombination.LSTM:
            self.reduce_lstm = nn.LSTM(input_size=self.args['hidden_dim'] * 2, hidden_size=self.args['hidden_dim'] * 2, num_layers=self.args['num_layers'], dropout=self.args['dropout'])
            self.reduce_relation_embedding = nn.Embedding(num_embeddings = len(self.relations),
                                                          embedding_dim = self.args['hidden_dim'] * 2)
        elif self.args['transition_subtree_combination'] is SubtreeCombination.BILSTM:
            self.reduce_lstm = nn.LSTM(input_size=self.args['hidden_dim'] * 2, hidden_size=self.args['hidden_dim'] * 2, num_layers=self.args['num_layers'], dropout=self.args['dropout'], bidirectional=True)
            self.reduce_relation_embedding = nn.Embedding(num_embeddings = len(self.relations),
                                                          embedding_dim = self.args['hidden_dim'] * 2)
        else:
            raise ValueError("Unknown transition_subtree_combination %s" % self.args['transition_subtree_combination'])

        self.transition_loss_function = nn.CrossEntropyLoss(reduction='sum')
        self.deprel_loss_function = nn.CrossEntropyLoss(reduction='sum')

    def empty_stats(self):
        return BatchStats.empty()

    def transition_index(self, transition):
        """
        Index of the transition embedding for this transition

        Nonprojective transitions use the same embedding as the projective
        transition with the same relation
        """
        if isinstance(transition, Shift):
            return 0
        if isinstance(transition, Finalize):
            return 1
        if isinstance(transition, (ProjectiveLeft, NonprojectiveLeft)):
            return 2 + self.relation_to_id[transition.deprel]
        return 2 + len(self.relations) + self.relation_to_id[transition.deprel]

    @staticmethod
    def shared_batch_embeddings(states):
        """
        Returns the BatchEmbeddings shared by all of the states, or None if they don't share one
        """
        batch_embeddings = states[0].batch_embeddings
        if batch_embeddings is None or any(state.batch_embeddings is not batch_embeddings for state in states):
            return None
        return batch_embeddings

    def gather_word_embeddings(self, states, state_idxs, word_idxs):
        """
        Returns a tensor of the word embeddings of word_idxs[i] in states[state_idxs[i]]

        All of the states from one batch share one flattened table of word embeddings,
        so the rows can be gathered with a single index
        """
        batch_embeddings = self.shared_batch_embeddings(states)
        if batch_embeddings is None:
            return torch.stack([states[state_idx].word_embeddings[word_idx] for state_idx, word_idx in zip(state_idxs, word_idxs)], dim=0)
        table = batch_embeddings.words
        index = [states[state_idx].sentence_offset + word_idx for state_idx, word_idx in zip(state_idxs, word_idxs)]
        return table[get_long_tensor_deferred(index, table.device)]

    def gather_subtree_embeddings(self, states, state_idxs, word_idxs):
        """
        Returns a tensor of the subtree embeddings of word_idxs[i] in states[state_idxs[i]]
        """
        if self.args['transition_subtree_combination'] is SubtreeCombination.NONE:
            # the subtree embeddings are always the word embeddings
            return self.gather_word_embeddings(states, state_idxs, word_idxs)
        return torch.stack([states[state_idx].subtree_embeddings[word_idx] for state_idx, word_idx in zip(state_idxs, word_idxs)], dim=0)

    def dependent_projections(self, states, state_idxs, word_idxs, num_left):
        """
        Returns the dependent half of merge_words applied to the subtree embeddings of word_idxs[i] in states[state_idxs[i]]

        The first num_left rows use merge_words_left, and the rest use merge_words_right.

        With NONE, the subtree embeddings are the word embeddings, so
        build_initial_states computes both projections once for every
        word in the batch
        """
        batch_embeddings = self.shared_batch_embeddings(states)
        if batch_embeddings is not None and batch_embeddings.dependents is not None:
            # the right projections come after the left projections in the table
            right_offset = batch_embeddings.words.shape[0]
            index = [states[state_idx].sentence_offset + word_idx for state_idx, word_idx in zip(state_idxs, word_idxs)]
            for idx in range(num_left, len(index)):
                index[idx] += right_offset
            return batch_embeddings.dependents[get_long_tensor_deferred(index, batch_embeddings.dependents.device)]
        hidden_dim = self.args['hidden_dim'] * 2
        dependents = self.gather_subtree_embeddings(states, state_idxs, word_idxs)
        return torch.cat([nn.functional.linear(dependents[:num_left], self.merge_words_left.weight[:, :hidden_dim]),
                          nn.functional.linear(dependents[num_left:], self.merge_words_right.weight[:, :hidden_dim])], dim=0)

    def gather_chosen_arcs(self, states, device):
        """
        Returns the stored keys and values of the arcs each state has built, and the attention mask

        The keys and values are num_states x max_arcs x layers x 2 * attention_dim,
        or None if no state has built an arc.  The mask is num_states x (max_arcs + 1),
        True for arc_start and each arc the state has built
        """
        buffer = states[0].chosen_arcs.buffer
        if any(state.chosen_arcs.buffer is not buffer for state in states):
            raise ValueError("The states attending to their arcs must come from the same batch")
        max_arcs = max(state.chosen_arcs.count for state in states)
        if max_arcs == 0:
            return None, torch.ones(len(states), 1, dtype=torch.bool, device=device)
        index = get_long_tensor_deferred([[state.chosen_arcs.row for state in states],
                                          [state.chosen_arcs.count for state in states]], device)
        mask = torch.arange(max_arcs + 1, device=device).unsqueeze(0) <= index[1].unsqueeze(1)
        return buffer[index[0], :max_arcs], mask

    def attend_to_arcs(self, layer_idx, chosen_arcs, mask, arc_hx, candidate_states, candidate_slots, max_candidates):
        """
        Returns one layer of attention of each attachment candidate over the arcs its state has built,
        scaled by the layer's gate, to be added to arc_hx

        arc_hx is the input to this layer for each candidate, left
        candidates then right candidates, which become the queries.  The
        keys and values are arc_start, then the arcs of the state in the
        order they were built, as returned by gather_chosen_arcs.  The
        queries and arcs are padded by state, so each step is one batch of
        attention.
        """
        layer = self.arc_attention_layers[layer_idx]
        num_states = mask.shape[0]
        attention_dim = self.args['transition_arc_attention_dim']
        num_heads = self.args['transition_arc_attention_heads']
        head_dim = attention_dim // num_heads

        keys_values = layer.key_value(self.arc_start).view(1, 1, -1).expand(num_states, 1, attention_dim * 2)
        if chosen_arcs is not None:
            keys_values = torch.cat([keys_values, chosen_arcs[:, :, layer_idx]], dim=1)
        num_keys = keys_values.shape[1]
        keys = keys_values[:, :, :attention_dim].reshape(num_states, num_keys, num_heads, head_dim).transpose(1, 2)
        values = keys_values[:, :, attention_dim:].reshape(num_states, num_keys, num_heads, head_dim).transpose(1, 2)

        queries = arc_hx.new_zeros(num_states, max_candidates, attention_dim)
        queries = torch.index_put(queries, (candidate_states, candidate_slots), layer.query(arc_hx))
        queries = queries.reshape(num_states, max_candidates, num_heads, head_dim).transpose(1, 2)

        context = nn.functional.scaled_dot_product_attention(queries, keys, values, attn_mask=mask.view(num_states, 1, 1, num_keys))
        context = context.transpose(1, 2).reshape(num_states, max_candidates, attention_dim)
        # scaling the weights rather than the output means the backward pass
        # doesn't need to keep the full size output for every candidate
        return nn.functional.linear(context[candidate_states, candidate_slots],
                                    layer.output.weight * layer.gate, layer.output.bias * layer.gate)

    def store_chosen_arcs(self, states, transitions, scores):
        """
        Adds the arc of each attachment in transitions to its state's ChosenArcs

        For each layer, the arc in scores.arc_hx for that attachment is
        stored as that layer's keys and values.  All of the states get the
        updated buffer, whether or not they built an arc.
        """
        buffer = states[0].chosen_arcs.buffer
        rows, slots, arc_rows = [], [], []
        built = []
        num_left = scores.left_deprels.shape[0] if scores.left_deprels is not None else 0
        for state_idx, (state, transition) in enumerate(zip(states, transitions)):
            # see calculate_iteration_loss for the rows of each attachment
            if isinstance(transition, ProjectiveLeft):
                arc_row = scores.left_offsets[state_idx] + state.current_heads[-2] - 1
            elif isinstance(transition, NonprojectiveLeft):
                arc_row = scores.left_offsets[state_idx] + transition.word_idx - 1
            elif isinstance(transition, ProjectiveRight):
                arc_row = num_left + scores.right_offsets[state_idx] + len(state.current_heads) - 2
            elif isinstance(transition, NonprojectiveRight):
                arc_row = num_left + scores.right_offsets[state_idx] + state.current_heads.index(transition.word_idx)
            else:
                built.append(0)
                continue
            rows.append(state.chosen_arcs.row)
            slots.append(state.chosen_arcs.count)
            arc_rows.append(arc_row)
            built.append(1)
        if len(rows) > 0:
            index = get_long_tensor_deferred([rows, slots, arc_rows], buffer.device)
            keys_values = torch.stack([layer.key_value(arcs[index[2]])
                                       for layer, arcs in zip(self.arc_attention_layers, scores.arc_hx)], dim=1)
            buffer = torch.index_put(buffer, (index[0], index[1]), keys_values)
        return [state._replace(chosen_arcs=ChosenArcs(buffer, state.chosen_arcs.row, state.chosen_arcs.count + new_arcs))
                for state, new_arcs in zip(states, built)]

    @staticmethod
    def fill_rows(num_states, present_states, embeddings, default):
        """
        Returns num_states rows: the states in present_states use the
        corresponding row of embeddings, and the rest use default
        """
        if len(present_states) == num_states:
            return embeddings
        if len(present_states) == 0:
            return default.unsqueeze(0).expand(num_states, -1)
        rows = [default] * num_states
        for embedding, state_idx in zip(embeddings, present_states):
            rows[state_idx] = embedding
        return torch.stack(rows, dim=0)

    def add_partial_tree_start(self, num_states, stack_states, stack_embeddings):
        """
        Returns the stack LSTM inputs for num_states states

        The states in stack_states use the corresponding row of stack_embeddings,
        and the rest of the states, which have nothing on the stack, use partial_tree_start
        """
        return self.fill_rows(num_states, stack_states, stack_embeddings, self.partial_tree_start)

    def partial_tree_inputs(self, states, words):
        """
        The stack LSTM input for each state: the subtree embedding of words[i], or partial_tree_start if words[i] is None
        """
        stack_states = [state_idx for state_idx, word in enumerate(words) if word is not None]
        stack_embeddings = None
        if len(stack_states) > 0:
            stack_embeddings = self.gather_subtree_embeddings(states, stack_states, [words[state_idx] for state_idx in stack_states])
        return self.add_partial_tree_start(len(states), stack_states, stack_embeddings)

    @staticmethod
    def gather_lstm_states(entries, start_h, start_c):
        """
        Stacks the LSTM states in entries into num_layers x len(entries) x hidden h & c

        Each entry is a TransitionLSTMEmbedding or SubtreeLSTMEmbedding,
        or None to use start_h & start_c.  The entries come from a small
        number of batched LSTM steps, so the rows are gathered from each of
        those steps at once
        """
        groups = {}
        start_positions = []
        for position, entry in enumerate(entries):
            if entry is None:
                start_positions.append(position)
                continue
            group = groups.get(id(entry.h0))
            if group is None:
                group = (entry.h0, entry.c0, [], [])
                groups[id(entry.h0)] = group
            group[2].append(position)
            group[3].append(entry.row)

        if len(start_positions) == len(entries):
            return (start_h.unsqueeze(1).expand(-1, len(entries), -1).contiguous(),
                    start_c.unsqueeze(1).expand(-1, len(entries), -1).contiguous())

        if len(groups) == 1 and len(start_positions) == 0:
            h0, c0, positions, rows = next(iter(groups.values()))
            if rows == list(range(h0.shape[1])):
                # every row of the previous step, in order
                return h0, c0

        rows = [row for group in groups.values() for row in group[3]]
        rows = get_long_tensor_deferred(rows, start_h.device)
        pieces_h = []
        pieces_c = []
        order = []
        offset = 0
        for h0, c0, positions, group_rows in groups.values():
            group_index = rows[offset:offset+len(group_rows)]
            offset += len(group_rows)
            pieces_h.append(h0.index_select(1, group_index))
            pieces_c.append(c0.index_select(1, group_index))
            order.extend(positions)
        if len(start_positions) > 0:
            pieces_h.append(start_h.unsqueeze(1).expand(-1, len(start_positions), -1))
            pieces_c.append(start_c.unsqueeze(1).expand(-1, len(start_positions), -1))
            order.extend(start_positions)
        if len(pieces_h) == 1:
            h, c = pieces_h[0], pieces_c[0]
        else:
            h = torch.cat(pieces_h, dim=1)
            c = torch.cat(pieces_c, dim=1)
        if order != list(range(len(entries))):
            inverse = [0] * len(order)
            for idx, position in enumerate(order):
                inverse[position] = idx
            inverse = get_long_tensor_deferred(inverse, h.device)
            h = h.index_select(1, inverse)
            c = c.index_select(1, inverse)
        return h, c

    def start_lstm_states(self, skip, histories, inputs, start_h, start_c):
        """
        The h & c to start one step of an LSTM from, num_layers x len(histories) x hidden

        histories has one list per state: the TransitionLSTMEmbedding or
        SubtreeLSTMEmbedding entries so far, oldest first.  An empty list
        means the step starts from start_h & start_c.

        Without a skip, the step starts from the last entry.  With a
        SoftSkip, it starts from the skip's weighted average of the last
        num_slots entries, where start_h & start_c are one more slot for
        a history shorter than num_slots.  inputs are the inputs of the
        step, batch x input_dim, used in the skip's query
        """
        if skip is None:
            return self.gather_lstm_states([history[-1] if len(history) > 0 else None for history in histories],
                                           start_h, start_c)

        num_slots = skip.num_slots
        entries = []
        valid_slots = []
        for history in histories:
            slots = list(reversed(history[-num_slots:]))
            if len(slots) < num_slots:
                slots.append(None)
            valid_slots.append(len(slots))
            # the masked slots are filled with the start state, which is cheap to gather
            entries.extend(slots + [None] * (num_slots - len(slots)))
        h, c = self.gather_lstm_states(entries, start_h, start_c)
        h = h.reshape(h.shape[0], len(histories), num_slots, h.shape[2])
        c = c.reshape(c.shape[0], len(histories), num_slots, c.shape[2])
        valid_slots = get_long_tensor_deferred(valid_slots, h.device)
        h0, c0, _ = skip(inputs, h, c, valid_slots)
        return h0, c0

    def forward(self, states):
        """
        Scores all of the possible transitions for each state in one batch

        Returns a TransitionScores (see its docstring for the layout)
        and the h & c of the transition LSTM and partial tree LSTM
        """
        device = next(self.parameters()).device
        num_states = len(states)
        hidden_dim = self.args['hidden_dim'] * 2

        candidates = attachment_candidates(states)
        left_states, left_words, left_cols, left_tops = candidates.left_states, candidates.left_words, candidates.left_cols, candidates.left_tops
        right_states, right_words, right_cols, right_tops = candidates.right_states, candidates.right_words, candidates.right_cols, candidates.right_tops
        top_states, top_words = candidates.top_states, candidates.top_words
        output_lens = candidates.output_lens

        # the words read by the stack LSTM, the word embeddings at the
        # current word position, and the top of each stack with attachments
        stack_words = [state.current_heads[-1] if len(state.subtree_lstm_embeddings) > 0 else None for state in states]
        stack_states = [state_idx for state_idx, word in enumerate(stack_words) if word is not None]
        stack_words = [stack_words[state_idx] for state_idx in stack_states]
        position_words = [state.word_position for state in states]
        # with lookahead, the next word in the buffer of each state which still has one
        lookahead_states = []
        if self.lookahead:
            lookahead_states = [state_idx for state_idx, state in enumerate(states) if state.word_position < state.num_words]
        lookahead_words = [states[state_idx].word_position + 1 for state_idx in lookahead_states]
        if self.args['transition_subtree_combination'] is SubtreeCombination.NONE:
            # these are all word embeddings, so they are gathered at once
            rows = self.gather_word_embeddings(states,
                                               stack_states + list(range(num_states)) + lookahead_states + top_states,
                                               stack_words + position_words + lookahead_words + top_words)
            stack_embeddings = rows[:len(stack_states)]
            rows = rows[len(stack_states):]
            word_embeddings = rows[:num_states]
            rows = rows[num_states:]
            lookahead_embeddings = rows[:len(lookahead_states)]
            top_embeddings = rows[len(lookahead_states):]
        else:
            stack_embeddings = self.gather_subtree_embeddings(states, stack_states, stack_words) if len(stack_states) > 0 else None
            word_embeddings = self.gather_word_embeddings(states, range(num_states), position_words)
            lookahead_embeddings = self.gather_word_embeddings(states, lookahead_states, lookahead_words) if len(lookahead_states) > 0 else None
            top_embeddings = self.gather_subtree_embeddings(states, top_states, top_words) if len(top_states) > 0 else None
        if self.lookahead:
            lookahead_embeddings = self.fill_rows(num_states, lookahead_states, lookahead_embeddings, self.buffer_end)

        # first, we build the transition embeddings LSTM input
        # the states each keep track of the embeddings and most recent
        # output from the transition LSTM
        # in this way, when concatenating a new transition, we just need
        # to run one LSTM cell, rather than rerunning the whole LSTM
        has_transitions = [len(state.transitions) > 0 for state in states]
        transition_ids = [self.transition_index(state.transitions[-1]) if has_transition else 0
                          for state, has_transition in zip(states, has_transitions)]
        transition_embeddings = self.transition_embedding(get_long_tensor_deferred(transition_ids, device))
        if not all(has_transitions):
            transition_embeddings = torch.stack([emb if has_transition else self.transition_start
                                                 for emb, has_transition in zip(transition_embeddings, has_transitions)], dim=0)
        transition_h0, transition_c0 = self.start_lstm_states(self.transition_skip,
                                                              [state.transition_lstm_embeddings for state in states],
                                                              transition_embeddings,
                                                              self.transition_h0, self.transition_c0)
        transition_embeddings, (transition_h0, transition_c0) = self.transition_lstm(transition_embeddings.unsqueeze(0), (transition_h0, transition_c0))
        transition_embeddings = transition_embeddings.squeeze(0)

        # the stack LSTM reads the top of the stack, starting from the
        # LSTM state after reading the rest of the stack
        partial_tree_embeddings = self.add_partial_tree_start(num_states, stack_states, stack_embeddings)
        partial_tree_h0, partial_tree_c0 = self.start_lstm_states(self.partial_tree_skip,
                                                                  [state.subtree_lstm_embeddings for state in states],
                                                                  partial_tree_embeddings,
                                                                  self.partial_tree_h0, self.partial_tree_c0)
        partial_tree_embeddings, (partial_tree_h0, partial_tree_c0) = self.partial_tree_lstm(partial_tree_embeddings.unsqueeze(0), (partial_tree_h0, partial_tree_c0))
        partial_tree_embeddings = partial_tree_embeddings.squeeze(0)

        if self.lookahead:
            output_hx = torch.cat([transition_embeddings, partial_tree_embeddings, word_embeddings, lookahead_embeddings], dim=1)
        else:
            output_hx = torch.cat([transition_embeddings, partial_tree_embeddings, word_embeddings], dim=1)
        output_hx = self.word_output_layers(output_hx)
        # batch size x 2 - Shift or Finalize
        basic_output = self.output_basic(self.drop(self.nonlinearity(output_hx)))

        output = torch.cat([basic_output, basic_output.new_full((num_states, max(output_lens) - 2), float("-inf"))], dim=1)
        left_deprels = None
        right_deprels = None
        if len(left_words) > 0:
            num_left = len(left_words)
            index_rows = [left_states + right_states, left_cols + right_cols, left_tops + right_tops]
            if self.use_distance or self.use_stack_position:
                index_rows.extend(candidate_positions(states))
            if self.use_arc_attention:
                index_rows.append(candidate_slots(states))
            candidate_index = get_long_tensor_deferred(index_rows, device)
            candidate_states, candidate_cols, candidate_tops = candidate_index[:3]

            # merge_words is a Linear over [dependent, top of stack]
            # it is computed as the sum of the two halves of the Linear,
            # so that the top of the stack half is only computed once per state,
            # and with NONE the dependent half is only computed once per batch
            dependents = self.dependent_projections(states, left_states + right_states, left_words + right_words, num_left)
            left_merged = (dependents[:num_left] +
                           nn.functional.linear(top_embeddings, self.merge_words_left.weight[:, hidden_dim:], self.merge_words_left.bias)[candidate_tops[:num_left]])
            right_merged = (dependents[num_left:] +
                            nn.functional.linear(top_embeddings, self.merge_words_right.weight[:, hidden_dim:], self.merge_words_right.bias)[candidate_tops[num_left:]])

            # in addition to the current words, we also use the current transition and partial tree
            # LSTM outputs to determine the scores of each attachment (and possible dependency)
            if self.lookahead:
                attachment_input = torch.cat([transition_embeddings, partial_tree_embeddings, lookahead_embeddings], dim=1)
            else:
                attachment_input = torch.cat([transition_embeddings, partial_tree_embeddings], dim=1)
            attachment_input = attachment_input[candidate_states]

            # the distance and stack position of each candidate go with its merged words
            position_embeddings = []
            if self.use_distance:
                position_embeddings.append(self.distance_embedding(candidate_index[3]))
            if self.use_stack_position:
                position_embeddings.append(self.stack_position_embedding(candidate_index[4]))
            if len(position_embeddings) > 0:
                position_embeddings = torch.cat(position_embeddings, dim=1)
                left_merged = torch.cat([left_merged, position_embeddings[:num_left]], dim=1)
                right_merged = torch.cat([right_merged, position_embeddings[num_left:]], dim=1)

            left_arc_hx = torch.cat([attachment_input[:num_left], left_merged], dim=1)
            left_arc_hx = self.merge_output_left(left_arc_hx)
            right_arc_hx = torch.cat([attachment_input[num_left:], right_merged], dim=1)
            right_arc_hx = self.merge_output_right(right_arc_hx)

            if self.use_arc_attention:
                arc_hx = torch.cat([left_arc_hx, right_arc_hx], dim=0)
                chosen_arcs, mask = self.gather_chosen_arcs(states, device)
                max_candidates = max(len(state.current_heads) - 1 + state.word_position for state in states)
                layer_inputs = []
                for layer_idx in range(len(self.arc_attention_layers)):
                    layer_inputs.append(arc_hx)
                    arc_hx = arc_hx + self.attend_to_arcs(layer_idx, chosen_arcs, mask, arc_hx, candidate_states, candidate_index[-1], max_candidates)
                    layer = self.arc_attention_layers[layer_idx]
                    if layer.mlp_dim > 0:
                        arc_hx = arc_hx + layer.feed_forward(arc_hx)
                left_arc_hx, right_arc_hx = arc_hx[:num_left], arc_hx[num_left:]
                # what is stored for each layer when an arc is built
                if self.arc_attention_store == 'output':
                    stored_arcs = [arc_hx] * len(self.arc_attention_layers)
                else:
                    stored_arcs = layer_inputs

            left_output = self.output_left_transition(self.drop(self.nonlinearity(left_arc_hx))).squeeze(1)
            left_deprels = self.output_left_deprel(self.drop(self.nonlinearity(left_arc_hx)))
            right_output = self.output_right_transition(self.drop(self.nonlinearity(right_arc_hx))).squeeze(1)
            right_deprels = self.output_right_deprel(self.drop(self.nonlinearity(right_arc_hx)))

            output = output.index_put((candidate_states, candidate_cols), torch.cat([left_output, right_output]))

        scores = TransitionScores(output, output_lens, left_deprels, right_deprels, candidates.left_offsets, candidates.right_offsets,
                                  stored_arcs if self.use_arc_attention and len(left_words) > 0 else None)
        return scores, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0

    def update_subtree_embeddings(self, states, transitions):
        embeddings = []
        if self.args['transition_subtree_combination'] == SubtreeCombination.NONE:
            # the subtree embedding is the embedding of its head word,
            # so there is nothing to update
            return states
        elif self.args['transition_subtree_combination'] in (SubtreeCombination.HEAD_LINEAR, SubtreeCombination.LINEAR, SubtreeCombination.UNTIED_LINEAR):
            head_first = self.args['transition_subtree_combination'] is not SubtreeCombination.LINEAR
            relations = []
            for state, transition in zip(states, transitions):
                if isinstance(transition, (ProjectiveRight, ProjectiveLeft)):
                    relations.append(transition.deprel)
                    left = state.subtree_embeddings[state.current_heads[-2]]
                    right = state.subtree_embeddings[state.current_heads[-1]]
                    if head_first and isinstance(transition, ProjectiveRight):
                        embeddings.append(torch.cat([right, left]))
                    else:
                        embeddings.append(torch.cat([left, right]))
                elif isinstance(transition, (NonprojectiveRight, NonprojectiveLeft)):
                    relations.append(transition.deprel)
                    left = state.subtree_embeddings[transition.word_idx]
                    right = state.subtree_embeddings[state.current_heads[-1]]
                    if head_first and isinstance(transition, NonprojectiveRight):
                        embeddings.append(torch.cat([right, left]))
                    else:
                        embeddings.append(torch.cat([left, right]))
                else:
                    continue
            if len(embeddings) == 0:
                return states
            stacked_embeddings = torch.stack(embeddings, dim=0)
            # the initial attempt was a single merge matrix
            # without the /2, effectively doubling the magnitude of the inputs led to the embeddings blowing up
            if self.args['transition_subtree_combination'] is SubtreeCombination.LINEAR:
                stacked_embeddings = self.transition_subtree_nonlinearity(stacked_embeddings)
                embeddings = self.merge_subtrees(stacked_embeddings) / 2
            elif self.args['transition_subtree_combination'] is SubtreeCombination.HEAD_LINEAR:
                heads = stacked_embeddings[:, :self.args['hidden_dim'] * 2]
                stacked_embeddings = self.transition_subtree_nonlinearity(stacked_embeddings)
                embeddings = self.merge_subtrees(stacked_embeddings) / 10 + heads * 0.8
            elif self.args['transition_subtree_combination'] is SubtreeCombination.UNTIED_LINEAR:
                heads = stacked_embeddings[:, :self.args['hidden_dim'] * 2]
                stacked_embeddings = self.transition_subtree_nonlinearity(stacked_embeddings)
                embeddings = [self.merge_subtrees[deprel](emb) / 10 + head * 0.8 for deprel, emb, head in zip(relations, stacked_embeddings, heads)]
        elif self.args['transition_subtree_combination'] == SubtreeCombination.BILINEAR:
            # TODO: this one explodes almost immediately
            left = []
            right = []
            for state, transition in zip(states, transitions):
                if isinstance(transition, (ProjectiveRight, ProjectiveLeft)):
                    left.append(state.subtree_embeddings[state.current_heads[-2]])
                    right.append(state.subtree_embeddings[state.current_heads[-1]])
                elif isinstance(transition, (NonprojectiveRight, NonprojectiveLeft)):
                    left.append(state.subtree_embeddings[transition.word_idx])
                    right.append(state.subtree_embeddings[state.current_heads[-1]])
                else:
                    continue
            if len(left) == 0:
                return states
            left = torch.stack(left, dim=0)
            right = torch.stack(right, dim=0)
            embeddings = self.merge_subtrees(left, right) / 2
        elif self.args['transition_subtree_combination'] == SubtreeCombination.MAX:
            for state, transition in zip(states, transitions):
                if isinstance(transition, (ProjectiveRight, ProjectiveLeft)):
                    left = state.subtree_embeddings[state.current_heads[-2]]
                    right = state.subtree_embeddings[state.current_heads[-1]]
                elif isinstance(transition, (NonprojectiveRight, NonprojectiveLeft)):
                    left = state.subtree_embeddings[transition.word_idx]
                    right = state.subtree_embeddings[state.current_heads[-1]]
                else:
                    continue
                stacked = torch.stack([left, right], dim=1)
                embeddings.append(torch.max(stacked, 1).values)
            if len(embeddings) == 0:
                return states
            stacked_embeddings = torch.stack(embeddings, dim=0)
            embeddings = self.reduce_linear(stacked_embeddings)
        elif self.args['transition_subtree_combination'] in (SubtreeCombination.LSTM, SubtreeCombination.BILSTM):
            device = next(self.parameters()).device
            pieces = []
            heads = []
            for state, transition in zip(states, transitions):
                if isinstance(transition, ProjectiveLeft):
                    head = state.current_heads[-2]
                    child = state.current_heads[-1]
                elif isinstance(transition, ProjectiveRight):
                    head = state.current_heads[-1]
                    child = state.current_heads[-2]
                elif isinstance(transition, NonprojectiveLeft):
                    head = transition.word_idx
                    child = state.current_heads[-1]
                elif isinstance(transition, NonprojectiveRight):
                    head = state.current_heads[-1]
                    child = transition.word_idx
                else:
                    continue
                children = [child]
                if head in state.parsed_graph:
                    children.extend([x for x in state.parsed_graph.predecessors(head)])
                children.sort()
                children = [state.word_embeddings[child] for child in children]
                # TODO: in some way incorporate the relation used for the children?
                head_emb = state.word_embeddings[head]
                heads.append(head_emb)
                pieces.append([head_emb] + children + [head_emb])
            if len(pieces) == 0:
                return states
            piece_lens = [len(x) for x in pieces]
            max_len = max(piece_lens)
            pieces = [torch.stack(piece, dim=0) for piece in pieces]
            lstm_input = torch.zeros((max_len, len(pieces), pieces[0].shape[1]), dtype=pieces[0].dtype, device=device)
            for piece_idx, piece in enumerate(pieces):
                lstm_input[:len(piece), piece_idx, :] = piece
            lstm_input = pack_padded_sequence(lstm_input, piece_lens, enforce_sorted=False)
            lstm_output, _ = self.reduce_lstm(lstm_input)
            lstm_output, _ = pad_packed_sequence(lstm_output)

            if self.args['transition_subtree_combination'] is SubtreeCombination.LSTM:
                embeddings = [lstm_output[piece_len-1, piece_idx, :] for piece_idx, piece_len in enumerate(piece_lens)]
                embeddings = torch.stack(embeddings, dim=0)
            else:
                emb_forward = [lstm_output[piece_len-1, piece_idx, :2*self.args['hidden_dim']] for piece_idx, piece_len in enumerate(piece_lens)]
                emb_forward = torch.stack(emb_forward, dim=0)
                emb_reverse = lstm_output[0, :, 2*self.args['hidden_dim']:]
                embeddings = emb_forward + emb_reverse
            heads = torch.stack(heads, dim=0)
            embeddings = embeddings * 0.2 + heads * 0.8
        else:
            raise ValueError("Unknown transition_subtree_combination %s" % self.args['transition_subtree_combination'])
        embedding_idx = 0
        # TODO: when NonprojectiveLeft is below the top head of the subtree
        # it is in, we should propagate the changes up the subtree
        for state, transition in zip(states, transitions):
            if isinstance(transition, (ProjectiveRight, NonprojectiveRight)):
                state.subtree_embeddings[state.current_heads[-1]] = embeddings[embedding_idx]
                embedding_idx += 1
            elif isinstance(transition, ProjectiveLeft):
                state.subtree_embeddings[state.current_heads[-2]] = embeddings[embedding_idx]
                embedding_idx += 1
            elif isinstance(transition, NonprojectiveLeft):
                state.subtree_embeddings[transition.word_idx] = embeddings[embedding_idx]
                embedding_idx += 1
        return states

    def update_partial_tree_lstm(self, states, state_idxs, partial_tree_h0, partial_tree_c0):
        rebuild_states = []
        for state_idx, state in zip(state_idxs, states):
            # TODO: if we switch to a partial tree representation, this may not be true any more
            # (eg, if creating a partial tree updates the word embedding to a tree embedding)
            # in which case we would need to update the h0/c0 and convert the word embedding when doing the Shift
            if isinstance(state.transitions[-1], Shift):
                state.subtree_lstm_embeddings.append(SubtreeLSTMEmbedding(partial_tree_h0, partial_tree_c0, state_idx))
                if self.args['transition_subtree_combination'] is not SubtreeCombination.NONE:
                    # with NONE, the subtree embeddings are read directly from the word embeddings
                    state.subtree_embeddings[state.current_heads[-1]] = state.word_embeddings[state.current_heads[-1]]
            elif isinstance(state.transitions[-1], Finalize):
                continue
            elif len(state.subtree_lstm_embeddings) < len(state.current_heads):
                # a nonprojective transition removed a head from the
                # middle of the stack, so the stack LSTM needs to be
                # rerun from that point
                rebuild_states.append(state)
        states = rebuild_states
        while len(states) > 0:
            # each state reads the next head on the stack after the ones
            # it already has LSTM states for
            partial_tree_embeddings = self.partial_tree_inputs(states, [state.current_heads[len(state.subtree_lstm_embeddings) - 1] if len(state.subtree_lstm_embeddings) > 0 else None
                                                                        for state in states])
            partial_tree_h0, partial_tree_c0 = self.start_lstm_states(self.partial_tree_skip,
                                                                      [state.subtree_lstm_embeddings for state in states],
                                                                      partial_tree_embeddings,
                                                                      self.partial_tree_h0, self.partial_tree_c0)
            _, (partial_tree_h0, partial_tree_c0) = self.partial_tree_lstm(partial_tree_embeddings.unsqueeze(0), (partial_tree_h0, partial_tree_c0))
            for state_idx, state in enumerate(states):
                state.subtree_lstm_embeddings.append(SubtreeLSTMEmbedding(partial_tree_h0, partial_tree_c0, state_idx))
            states = [state for state in states if len(state.subtree_lstm_embeddings) < len(state.current_heads)]

    def calculate_iteration_loss(self, states, gold_transitions, scores):
        """
        Cross entropy loss for the gold transitions, plus the loss for the deprel of any attachment
        """
        device = next(self.parameters()).device
        targets = []
        left_rows = []
        left_targets = []
        right_rows = []
        right_targets = []
        for state_idx, (state, gold_transition) in enumerate(zip(states, gold_transitions)):
            # see TransitionScores for the order of the outputs
            if isinstance(gold_transition, Shift):
                targets.append(0)
            elif isinstance(gold_transition, Finalize):
                targets.append(1)
            elif isinstance(gold_transition, (ProjectiveLeft, NonprojectiveLeft)):
                if isinstance(gold_transition, ProjectiveLeft):
                    head = state.current_heads[-2]
                else:
                    head = gold_transition.word_idx
                # words are indexed at 1, and there is never a left attachment to word 0,
                # so the first word is at column 2
                targets.append(head + 1)
                left_rows.append(scores.left_offsets[state_idx] + head - 1)
                left_targets.append(self.relation_to_id[gold_transition.deprel])
            elif isinstance(gold_transition, (ProjectiveRight, NonprojectiveRight)):
                if isinstance(gold_transition, ProjectiveRight):
                    head = len(state.current_heads) - 2
                else:
                    head = state.current_heads.index(gold_transition.word_idx)
                targets.append(2 + state.word_position + head)
                right_rows.append(scores.right_offsets[state_idx] + head)
                right_targets.append(self.relation_to_id[gold_transition.deprel])
            else:
                raise AssertionError("Unknown transition %s" % gold_transition)
        # all of the indices are copied to the device at once
        num_states = len(targets)
        num_left = len(left_rows)
        num_right = len(right_rows)
        indices = get_long_tensor_deferred(targets + left_rows + right_rows + left_targets + right_targets, device)
        targets = indices[:num_states]
        left_rows = indices[num_states:num_states+num_left]
        right_rows = indices[num_states+num_left:num_states+num_left+num_right]
        deprel_targets = indices[num_states+num_left+num_right:]
        total_loss = self.transition_loss_function(scores.output_hx, targets)

        deprel_hx = []
        if num_left > 0:
            deprel_hx.append(scores.left_deprels[left_rows])
        if num_right > 0:
            deprel_hx.append(scores.right_deprels[right_rows])
        if len(deprel_hx) > 0:
            deprel_hx = torch.cat(deprel_hx, dim=0)
            total_loss += self.deprel_loss_function(deprel_hx, deprel_targets) * self.args['transition_relation_learning_factor']
        return total_loss

    def loss(self, word, word_mask, wordchars, wordchars_mask, upos, xpos, ufeats, pretrained, lemma, head, deprel, word_orig_idx, sentlens, wordlens, text):
        # lstm_outputs will be a list of tensors for each sentence
        #   max(len) x args['hidden_dim']*2
        lstm_outputs = self.embed(word, word_mask, wordchars, wordchars_mask, upos, xpos, ufeats, pretrained, lemma, head, deprel, word_orig_idx, sentlens, wordlens, text)
        states = self.build_initial_states(head, deprel, text, lstm_outputs, sentlens)

        transitions_correct = 0
        transitions_incorrect = 0
        repairs_used = Counter()

        total_loss = 0
        iteration = 0
        while len(states) > 0:
            iteration += 1
            scores, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0 = self.forward(states)
            gold_transitions = [state.gold_sequence[len(state.transitions)] for state in states]

            chosen_transitions = self.choose_transitions(self.relations, states, scores)
            transitions_correct += sum(x == y for x, y in zip(gold_transitions, chosen_transitions))
            transitions_incorrect += sum(x != y for x, y in zip(gold_transitions, chosen_transitions))

            iteration_loss = self.calculate_iteration_loss(states, gold_transitions, scores)
            total_loss += iteration_loss

            transitions = []
            new_states = []
            for state, gold_transition, chosen_transition in zip(states, gold_transitions, chosen_transitions):
                # the learning uses the output states for training
                # the chosen transition should always be legal, though
                if not chosen_transition.is_legal(state):
                    raise AssertionError("Model chose illegal transition %s\n  %s" % (chosen_transition, describe_state(state)))

                repair, new_sequence = dynamic_oracle.repair(state, gold_transition, chosen_transition)
                repairs_used[repair] += 1
                if new_sequence is not None:
                    state = state._replace(gold_sequence=new_sequence)
                    transitions.append(chosen_transition)
                else:
                    # the gold sequence may have been changed by earlier repairs,
                    # so this checks that those repairs left it legal
                    if not gold_transition.is_legal(state):
                        raise AssertionError("Gold sequence has illegal transition %s\n  %s" % (gold_transition, describe_state(state)))
                    transitions.append(gold_transition)
                new_states.append(state)

            states = new_states
            states = self.update_states(states, transitions, scores, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0)
            states = [state for state in states if not isinstance(state.transitions[-1], Finalize)]

        return total_loss, BatchStats(batch_loss=total_loss.item(),
                                      transitions_correct=transitions_correct,
                                      transitions_incorrect=transitions_incorrect,
                                      repairs_used=repairs_used)

    @staticmethod
    def idx_to_action(relations, state, idx, best_left_deprels, best_right_deprels, left_offset, right_offset):
        """
        Turn column idx of the output (see TransitionScores) into a transition

        best_left_deprels and best_right_deprels are the highest scoring
        relation for each row of the left & right deprels
        """
        if idx == 0:
            return Shift()
        if idx == 1:
            return Finalize()
        if idx < state.word_position + 2:
            # again, head of 0 is not possible for a left transition
            # so we start counting as if the first left index (idx==2) represents 1
            head = idx - 1
            # ... but the rows of the deprels start from word 1
            deprel = relations[int(best_left_deprels[left_offset + head - 1])]
            if head == state.current_heads[-2]:
                return ProjectiveLeft(deprel=deprel)
            return NonprojectiveLeft(deprel=deprel, word_idx=head)
        if idx < state.word_position + len(state.current_heads) + 1:
            head = idx - 2 - state.word_position
            deprel = relations[int(best_right_deprels[right_offset + head])]
            if head == len(state.current_heads) - 2:
                return ProjectiveRight(deprel=deprel)
            return NonprojectiveRight(deprel=deprel, word_idx=state.current_heads[head])
        raise AssertionError("Prediction idx was outside the expected number of transitions")

    @staticmethod
    def choose_transitions(relations, states, scores):
        """
        Choose the highest scoring legal transition for each state

        Only the top CHOOSE_TOP_K transitions of each state are copied to
        the CPU, along with the best deprel of each attachment, all at
        once.  A state with none of those legal is sorted in full
        """
        output_hx = scores.output_hx.detach()
        top_k = min(CHOOSE_TOP_K, output_hx.shape[1])
        _, order = torch.topk(output_hx, top_k, dim=1)
        best_left_deprels = None
        best_right_deprels = None
        if scores.left_deprels is not None:
            best_left_deprels = torch.argmax(scores.left_deprels.detach(), dim=1)
            best_right_deprels = torch.argmax(scores.right_deprels.detach(), dim=1)
        order = order.cpu().numpy()
        if best_left_deprels is not None:
            best_left_deprels = best_left_deprels.cpu().numpy()
            best_right_deprels = best_right_deprels.cpu().numpy()

        def first_legal(state_idx, state, candidates):
            output_len = scores.output_lens[state_idx]
            for idx in candidates:
                idx = int(idx)
                if idx >= output_len:
                    # the padding has -inf scores, so there are no actions left
                    return None
                action = TransitionParser.idx_to_action(relations, state, idx, best_left_deprels, best_right_deprels,
                                                        scores.left_offsets[state_idx], scores.right_offsets[state_idx])
                if action.is_legal(state):
                    return action
            return None

        transitions = []
        for state_idx, state in enumerate(states):
            action = first_legal(state_idx, state, order[state_idx])
            if action is None and top_k < scores.output_lens[state_idx]:
                full_order = torch.argsort(output_hx[state_idx], descending=True).cpu().numpy()
                action = first_legal(state_idx, state, full_order)
            if action is None:
                # no actions were legal?  this is a serious problem
                raise AssertionError("Found a state with no legal actions!")
            transitions.append(action)
        return transitions

    def update_states(self, states, transitions, scores, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0):
        if self.use_arc_attention:
            states = self.store_chosen_arcs(states, transitions, scores)
        states = self.update_subtree_embeddings(states, transitions)
        states = [transition.apply(state) for state, transition in zip(states, transitions)]
        for state_idx, state in enumerate(states):
            # TODO: can this be moved into .apply()
            state.transition_lstm_embeddings.append(TransitionLSTMEmbedding(transition_h0, transition_c0, state_idx))
        self.update_partial_tree_lstm(states, range(len(states)), partial_tree_h0, partial_tree_c0)
        return states

    def predict(self, word, word_mask, wordchars, wordchars_mask, upos, xpos, ufeats, pretrained, lemma, head, deprel, word_orig_idx, sentlens, wordlens, text, resolve_head_constraints=False):
        # NOTE: the transition parser's greedy choose_transitions step only
        # checks LOCAL legality (is_legal on the current parser state) --
        # it has no equivalent to the graph parser's global rescoring, so
        # head-constraint violations (more than one nsubj/csubj or obj on a
        # single head) are NOT actually prevented here. Unlike the graph
        # parser, there's no arc-score matrix to rerun Chu-Liu-Edmonds
        # against, so the head_constraints repair mechanism doesn't carry
        # over directly; a transition-parser-specific repair would need its
        # own design (eg patching the finished parsed_graph post-hoc). Since
        # this parser is currently only used to build silver datasets rather
        # than for user-facing parsing, that gap matters less here than in
        # the graph parser, but the parameter is accepted for interface
        # parity with GraphParser/EnsembleGraphParser.predict.
        if resolve_head_constraints:
            warnings.warn("resolve_head_constraints=True was requested, but this is not yet implemented for the transition parser; predictions may still contain head-constraint violations.", stacklevel=2)
        lstm_outputs = self.embed(word, word_mask, wordchars, wordchars_mask, upos, xpos, ufeats, pretrained, lemma, head, deprel, word_orig_idx, sentlens, wordlens, text)
        states = self.build_initial_states(head, deprel, text, lstm_outputs, sentlens)
        device = next(self.parameters()).device

        finished_states = []
        orig_state_idx = list(range(len(states)))

        iteration = 0
        while len(states) > 0:
            iteration += 1
            #print("ITERATION %d" % iteration)
            scores, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0 = self.forward(states)
            transitions = self.choose_transitions(self.relations, states, scores)

            states = self.update_states(states, transitions, scores, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0)

            new_states = []
            new_state_idx = []
            for state_idx, (state, transition, orig_idx) in enumerate(zip(states, transitions, orig_state_idx)):
                if isinstance(transition, Finalize):
                    finished_states.append((state, orig_idx))
                else:
                    new_states.append(state)
                    new_state_idx.append(orig_idx)
            states = new_states
            orig_state_idx = new_state_idx
        states = [x[0] for x in finished_states]
        orig_idx = [x[1] for x in finished_states]
        states = unsort(states, orig_idx)
        predictions = []
        for state in states:
            state_predictions = []
            for word_idx in range(1, state.num_words+1):
                head = next(state.parsed_graph.successors(word_idx))
                deprel = state.parsed_graph.get_edge_data(word_idx, head)['deprel']
                state_predictions.append((head, deprel))
            predictions.append(state_predictions)
        return predictions

    def build_initial_states(self, head, deprel, text, lstm_outputs, sentlens):
        if self.training:
            states = states_from_data_batch(self.vocab['deprel'], head, deprel, text, sentlens)
        else:
            states = [state_from_text(sentence) for sentence in text]
        updated_states = []
        # the states look up words in one flattened table for the whole batch
        max_len = lstm_outputs.shape[1]
        words = lstm_outputs.reshape(-1, lstm_outputs.shape[2])
        dependents = None
        if self.args['transition_subtree_combination'] is SubtreeCombination.NONE:
            # the dependent half of merge_words only depends on the word,
            # so it is calculated once here for every word in the batch
            hidden_dim = self.args['hidden_dim'] * 2
            dependents = torch.cat([nn.functional.linear(words, self.merge_words_left.weight[:, :hidden_dim]),
                                    nn.functional.linear(words, self.merge_words_right.weight[:, :hidden_dim])], dim=0)
        batch_embeddings = BatchEmbeddings(words, dependents)
        chosen_arcs = None
        if self.use_arc_attention:
            # each sentence builds at most one arc per word
            chosen_arcs = lstm_outputs.new_zeros(len(states), max_len, len(self.arc_attention_layers), self.args['transition_arc_attention_dim'] * 2)
        for state_idx, (state, lstm_output, sentlen) in enumerate(zip(states, lstm_outputs, sentlens)):
            # the sentences are all prepended with root
            # which is fine, since we need an embedding for word 0
            state = state._replace(word_embeddings=lstm_output,
                                   subtree_embeddings={},
                                   batch_embeddings=batch_embeddings,
                                   sentence_offset=state_idx * max_len)
            if chosen_arcs is not None:
                state = state._replace(chosen_arcs=ChosenArcs(chosen_arcs, state_idx, 0))
            updated_states.append(state)
        return updated_states

class EnsembleTransitionParser(BaseParser):
    def __init__(self, args, vocab, models):
        super().__init__(args, vocab)
        self.models = nn.ModuleList(models)

    # TODO: refactor with EnsembleGraphParser
    def get_params(self, skip_modules):
        params = []
        args = []
        for model in self.models:
            params.append(model.get_params(skip_modules))
            config = dict(model.args)
            # sanitize enums for torch.load(weights_only=True)
            if 'transition_subtree_combination' in config:
                config['transition_subtree_combination'] = config['transition_subtree_combination'].name
            args.append(config)
        checkpoint = {
            "num_models": len(self.models),
            "params": params,
            "args": args,
        }
        return checkpoint

    def load_params(self, checkpoint):
        for model, params in zip(self.models, checkpoint["params"]):
            model.load_params(params)

    def loss(self, *args, **kwargs):
        raise NotImplementedError("Cannot train ensemble parser")


    def get_device(self):
        return self.models[0].get_device()

    def forward(self, model_states):
        """
        Sums the scores of each of the models

        The states for each model are the same transitions with that model's embeddings,
        so the layout of the scores is the same for each model.  The scores of each
        model are also returned, as each model updates its own states with them
        """
        model_forwards = [model.forward(states) for model, states in zip(self.models, model_states)]
        model_scores = [x[0] for x in model_forwards]

        output_hx = torch.stack([x.output_hx for x in model_scores], dim=0).sum(dim=0)
        left_deprels = None
        right_deprels = None
        if model_scores[0].left_deprels is not None:
            left_deprels = torch.stack([x.left_deprels for x in model_scores], dim=0).sum(dim=0)
            right_deprels = torch.stack([x.right_deprels for x in model_scores], dim=0).sum(dim=0)
        scores = model_scores[0]._replace(output_hx=output_hx, left_deprels=left_deprels, right_deprels=right_deprels)

        model_transition_h0 = [x[1] for x in model_forwards]
        model_transition_c0 = [x[2] for x in model_forwards]
        model_partial_tree_h0 = [x[3] for x in model_forwards]
        model_partial_tree_c0 = [x[4] for x in model_forwards]
        return scores, model_scores, model_transition_h0, model_transition_c0, model_partial_tree_h0, model_partial_tree_c0

    def predict(self, word, word_mask, wordchars, wordchars_mask, upos, xpos, ufeats, pretrained, lemma, head, deprel, word_orig_idx, sentlens, wordlens, text, resolve_head_constraints=False):
        # see TransitionParser.predict -- not yet implemented for the
        # transition-based parser, accepted here only for interface parity
        if resolve_head_constraints:
            warnings.warn("resolve_head_constraints=True was requested, but this is not yet implemented for the transition parser; predictions may still contain head-constraint violations.", stacklevel=2)
        device = self.get_device()

        model_states = []
        for model in self.models:
            lstm_outputs = model.embed(word, word_mask, wordchars, wordchars_mask, upos, xpos, ufeats, pretrained, lemma, head, deprel, word_orig_idx, sentlens, wordlens, text)
            states = model.build_initial_states(head, deprel, text, lstm_outputs, sentlens)
            model_states.append(states)

        finished_states = []
        orig_state_idx = list(range(len(sentlens)))

        iteration = 0
        while len(model_states[0]) > 0:
            iteration += 1

            # the scores are already collapsed into one summed value
            # the transition and partial_tree vectors are a list of M items long (M=#models)
            scores, model_scores, model_transition_h0, model_transition_c0, model_partial_tree_h0, model_partial_tree_c0 = self.forward(model_states)

            transitions = TransitionParser.choose_transitions(self.models[0].relations, model_states[0], scores)

            model_states = [model.update_states(states, transitions, model_score, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0)
                            for model, states, model_score, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0
                            in zip(self.models, model_states, model_scores, model_transition_h0, model_transition_c0, model_partial_tree_h0, model_partial_tree_c0)]

            # currently we only keep the results from one state - we
            # don't pay attention to the outputs further downstream,
            # after all
            new_state_idx = []
            for state_idx, (state, transition, orig_idx) in enumerate(zip(model_states[0], transitions, orig_state_idx)):
                if isinstance(transition, Finalize):
                    finished_states.append((state, orig_idx))
                else:
                    new_state_idx.append(orig_idx)
            orig_state_idx = new_state_idx

            new_model_states = []
            for model, states in zip(self.models, model_states):
                new_states = []
                for state_idx, (state, transition) in enumerate(zip(states, transitions)):
                    if not isinstance(transition, Finalize):
                        new_states.append(state)
                new_model_states.append(new_states)
            model_states = new_model_states

        states = [x[0] for x in finished_states]
        orig_idx = [x[1] for x in finished_states]
        states = unsort(states, orig_idx)
        predictions = []
        for state in states:
            state_predictions = []
            for word_idx in range(1, state.num_words+1):
                head = next(state.parsed_graph.successors(word_idx))
                deprel = state.parsed_graph.get_edge_data(word_idx, head)['deprel']
                state_predictions.append((head, deprel))
            predictions.append(state_predictions)
        return predictions

