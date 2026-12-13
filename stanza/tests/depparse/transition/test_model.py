import pytest
import torch

from stanza.models.depparse.transition.model import attachment_candidates, candidate_positions, candidate_slots, distance_bucket, TransitionParser
from stanza.models.depparse.transition.state import ChosenArcs, TransitionLSTMEmbedding
from stanza.models.depparse.transition.transitions import ProjectiveLeft, ProjectiveRight, NonprojectiveLeft, NonprojectiveRight, Shift
from stanza.models.depparse.transition.model import MAX_STACK_DEPTH, STACK_ATTACHED_WORD, STACK_TOP_SUBTREE
from stanza.models.depparse.transition.state import state_from_text
from stanza.models.depparse.transition.transitions import ProjectiveLeft, NonprojectiveLeft, ProjectiveRight, NonprojectiveRight

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def build_state(current_heads, word_position, num_words=8):
    """
    A state partway through parsing num_words words: word_position words
    have been shifted, and current_heads are the heads left on the stack
    """
    state = state_from_text(["w%d" % idx for idx in range(num_words)])
    return state._replace(current_heads=list(current_heads), word_position=word_position)

# the stacks have gaps between the heads, so that word h+1 is never on the
# stack, and an off-by-one in the right attachments would use the wrong word
STATES = [([1, 3, 6], 6),
          ([1], 1),
          ([2, 5], 7)]

def test_attachment_candidates():
    states = [build_state(heads, word_position) for heads, word_position in STATES]
    candidates = attachment_candidates(states)

    # left attachments: the top of the stack attaches to any word shifted so far
    # they are in columns 2..word_position+1
    assert candidates.left_states == [0] * 6 + [2] * 7
    assert candidates.left_words == list(range(1, 7)) + list(range(1, 8))
    assert candidates.left_cols == list(range(2, 8)) + list(range(2, 9))
    assert candidates.left_tops == [0] * 6 + [1] * 7

    # right attachments: each other head on the stack is a dependent of the top of the stack
    # they come after the left attachments
    assert candidates.right_states == [0, 0, 2]
    assert candidates.right_words == [1, 3, 2]
    assert candidates.right_cols == [8, 9, 9]
    assert candidates.right_tops == [0, 0, 1]

    # the second state has only one head on the stack, so it has no attachments
    assert candidates.left_offsets == [0, None, 6]
    assert candidates.right_offsets == [0, None, 2]
    assert candidates.output_lens == [10, 2, 10]
    assert candidates.top_states == [0, 2]
    assert candidates.top_words == [6, 5]

def test_candidates_match_actions():
    """
    The word of each candidate is the word which idx_to_action uses for that candidate's column
    """
    relations = ["dep"]
    states = [build_state(heads, word_position) for heads, word_position in STATES]
    candidates = attachment_candidates(states)
    best_left = [0] * len(candidates.left_words)
    best_right = [0] * len(candidates.right_words)

    def action(state_idx, col):
        return TransitionParser.idx_to_action(relations, states[state_idx], col, best_left, best_right,
                                              candidates.left_offsets[state_idx], candidates.right_offsets[state_idx])

    for state_idx, word, col in zip(candidates.left_states, candidates.left_words, candidates.left_cols):
        transition = action(state_idx, col)
        # the top of the stack becomes a dependent of word
        if isinstance(transition, ProjectiveLeft):
            assert states[state_idx].current_heads[-2] == word
        else:
            assert isinstance(transition, NonprojectiveLeft)
            assert transition.word_idx == word

    for state_idx, word, col in zip(candidates.right_states, candidates.right_words, candidates.right_cols):
        transition = action(state_idx, col)
        # word becomes a dependent of the top of the stack
        if isinstance(transition, ProjectiveRight):
            assert states[state_idx].current_heads[-2] == word
        else:
            assert isinstance(transition, NonprojectiveRight)
            assert transition.word_idx == word

def build_transition_model(tmp_path, extra_args=()):
    """
    A small, untrained transition parser, in eval mode
    """
    from stanza.models import parser
    from stanza.models.common.doc import Document
    from stanza.models.depparse.data import DataLoader
    from stanza.models.depparse.trainer import TransitionTrainer
    from stanza.tests import TEST_WORKING_DIR
    from stanza.tests.depparse.test_parser import TRAIN_DATA
    from stanza.utils.conll import CoNLL

    train_file = str(tmp_path / "train.conllu")
    with open(train_file, "w", encoding="utf-8") as fout:
        fout.write(TRAIN_DATA)
    args = parser.parse_args(["--wordvec_pretrain_file", f'{TEST_WORKING_DIR}/in/tiny_emb.pt',
                              "--train_file", train_file, "--eval_file", train_file,
                              "--shorthand", "en_test", "--lang", "en", "--model_type", "transition",
                              "--save_dir", str(tmp_path), "--hidden_dim", "16"] + list(extra_args))
    pt = parser.load_pretrain(args)
    train_data, _, _ = CoNLL.conll2dict(input_file=train_file)
    data = DataLoader(Document(train_data), 1000, args, pt, evaluation=False)
    model = TransitionTrainer(args=args, vocab=data.vocab, pretrain=pt, device='cpu').model
    model.eval()
    return model

@pytest.fixture(scope="module")
def transition_model(tmp_path_factory):
    return build_transition_model(tmp_path_factory.mktemp("transition_model"))

@pytest.fixture(scope="module")
def position_model(tmp_path_factory):
    return build_transition_model(tmp_path_factory.mktemp("position_model"), ["--transition_distance", "--transition_stack_position"])

@pytest.fixture(scope="module")
def arc_model(tmp_path_factory):
    return build_transition_model(tmp_path_factory.mktemp("arc_model"), ["--transition_arc_attention", "--transition_arc_attention_dim", "16", "--transition_arc_attention_heads", "2"])

ARC_ARGS = ["--transition_arc_attention", "--transition_arc_attention_dim", "16", "--transition_arc_attention_heads", "2"]

@pytest.fixture(scope="module")
def two_layer_model(tmp_path_factory):
    return build_transition_model(tmp_path_factory.mktemp("two_layer_model"), ARC_ARGS + ["--transition_arc_attention_layers", "2"])

@pytest.fixture(scope="module")
def two_layer_output_model(tmp_path_factory):
    return build_transition_model(tmp_path_factory.mktemp("two_layer_output_model"),
                                  ARC_ARGS + ["--transition_arc_attention_layers", "2", "--transition_arc_attention_store", "output"])

@pytest.fixture(scope="module")
def mlp_output_model(tmp_path_factory):
    return build_transition_model(tmp_path_factory.mktemp("mlp_output_model"),
                                  ARC_ARGS + ["--transition_arc_attention_mlp", "--transition_arc_attention_store", "output"])

@pytest.fixture(scope="module")
def lookahead_model(tmp_path_factory):
    return build_transition_model(tmp_path_factory.mktemp("lookahead_model"), ["--transition_lookahead"])

def state_with_embeddings(model, heads, word_position, num_words=8):
    """
    A state partway through num_words words, with random word embeddings which require grad
    """
    word_embeddings = torch.randn(1, num_words + 1, model.args['hidden_dim'] * 2, requires_grad=True)
    states = model.build_initial_states(None, None, [["w%d" % idx for idx in range(num_words)]], word_embeddings, [num_words + 1])
    state = states[0]._replace(current_heads=list(heads), word_position=word_position)
    return state, word_embeddings

def used_words(score, word_embeddings):
    """
    The words whose embeddings score depends on
    """
    grad = torch.autograd.grad(score, word_embeddings, retain_graph=True)[0][0]
    return set(torch.nonzero(grad.norm(dim=1)).squeeze(1).tolist())

def test_forward_attachment_words(transition_model):
    """
    Each attachment score from forward() depends on exactly the word embeddings of its two words

    The gradient of each score with respect to the word embeddings is
    nonzero only for the candidate's word and the top of the stack
    """
    torch.manual_seed(1234)
    model = transition_model
    heads, word_position = STATES[0]
    state, word_embeddings = state_with_embeddings(model, heads, word_position)
    candidates = attachment_candidates([state])
    top = heads[-1]

    scores = model.forward([state])[0]

    for row, (word, col) in enumerate(zip(candidates.left_words, candidates.left_cols)):
        assert used_words(scores.output_hx[0, col], word_embeddings) == {word, top}
        assert used_words(scores.left_deprels[scores.left_offsets[0] + row].sum(), word_embeddings) == {word, top}

    for row, (word, col) in enumerate(zip(candidates.right_words, candidates.right_cols)):
        assert word in heads[:-1]
        assert used_words(scores.output_hx[0, col], word_embeddings) == {word, top}
        assert used_words(scores.right_deprels[scores.right_offsets[0] + row].sum(), word_embeddings) == {word, top}

def test_forward_lookahead(transition_model, lookahead_model):
    """
    With --transition_lookahead, the scores also depend on the next word in the buffer
    """
    torch.manual_seed(1234)
    heads, word_position = [1, 3], 3
    next_word = word_position + 1
    candidates = attachment_candidates([build_state(heads, word_position)])

    # without lookahead, the next word isn't used at all
    state, word_embeddings = state_with_embeddings(transition_model, heads, word_position)
    scores = transition_model.forward([state])[0]
    for col in [0, 1] + candidates.left_cols + candidates.right_cols:
        assert next_word not in used_words(scores.output_hx[0, col], word_embeddings)

    # with lookahead, Shift / Finalize and every attachment use it
    state, word_embeddings = state_with_embeddings(lookahead_model, heads, word_position)
    scores = lookahead_model.forward([state])[0]
    assert next_word in used_words(scores.output_hx[0, 0], word_embeddings)
    assert next_word in used_words(scores.output_hx[0, 1], word_embeddings)
    for word, col in zip(candidates.left_words, candidates.left_cols):
        assert used_words(scores.output_hx[0, col], word_embeddings) == {word, heads[-1], next_word}
    for word, col in zip(candidates.right_words, candidates.right_cols):
        assert used_words(scores.output_hx[0, col], word_embeddings) == {word, heads[-1], next_word}

def test_forward_lookahead_buffer_end(lookahead_model):
    """
    Once every word is shifted, the lookahead is buffer_end
    """
    torch.manual_seed(1234)
    model = lookahead_model
    num_words = 8
    state, word_embeddings = state_with_embeddings(model, [2, num_words], num_words, num_words=num_words)
    scores = model.forward([state])[0]
    shift_score = scores.output_hx[0, 0]
    # nothing past the last word, which is also the top of the stack and the word position
    assert max(used_words(shift_score, word_embeddings)) == num_words
    grad = torch.autograd.grad(shift_score, model.buffer_end)[0]
    assert grad.norm() > 0.0

def test_distance_bucket():
    assert [distance_bucket(distance) for distance in range(1, 5)] == [1, 2, 3, 4]
    assert [distance_bucket(distance) for distance in (5, 7)] == [5, 5]
    assert [distance_bucket(distance) for distance in (8, 15)] == [6, 6]
    assert [distance_bucket(distance) for distance in (16, 31)] == [7, 7]
    assert [distance_bucket(distance) for distance in (32, 63)] == [8, 8]
    assert [distance_bucket(distance) for distance in (64, 1000)] == [9, 9]

def test_candidate_positions():
    """
    The distances and stack positions match the candidate words of attachment_candidates
    """
    states = [build_state(heads, word_position) for heads, word_position in STATES]
    candidates = attachment_candidates(states)
    distances, positions = candidate_positions(states)

    A, T = STACK_ATTACHED_WORD, STACK_TOP_SUBTREE
    # first state: heads 1, 3, 6 with word 6 shifted, so word 3 is the projective attachment
    # third state: heads 2, 5 with word 7 shifted, so words 6 and 7 are in the top's subtree
    assert distances[:13] == [5, 4, 3, 2, 1, 0] + [4, 3, 2, 1, 0, 1, 2]
    assert positions[:13] == [2, A, 1, A, A, T] + [A, 1, A, A, T, T, T]
    # right attachments are the other heads on the stack
    assert distances[13:] == [5, 3] + [3]
    assert positions[13:] == [2, 1] + [1]

    # the distances follow the candidate words
    tops = [states[state_idx].current_heads[-1] for state_idx in candidates.left_states + candidates.right_states]
    words = candidates.left_words + candidates.right_words
    assert distances == [distance_bucket(abs(word - top)) for word, top in zip(words, tops)]

def test_candidate_positions_deep_stack():
    """
    Heads deeper than MAX_STACK_DEPTH share a position, and long distances use the larger buckets
    """
    heads = [1, 2, 3, 4, 5, 6, 40]
    state = build_state(heads, 40, num_words=40)
    distances, positions = candidate_positions([state])
    right_positions = positions[40:]
    assert right_positions == [MAX_STACK_DEPTH, MAX_STACK_DEPTH, MAX_STACK_DEPTH, 3, 2, 1]
    assert distances[40:] == [distance_bucket(40 - head) for head in heads[:-1]]
    assert distances[0] == distance_bucket(39)

def test_forward_positions(position_model):
    """
    Each attachment score uses the embeddings of exactly its candidate's distance and stack position
    """
    torch.manual_seed(1234)
    model = position_model
    heads, word_position = STATES[0]
    state, word_embeddings = state_with_embeddings(model, heads, word_position)
    candidates = attachment_candidates([state])
    distances, positions = candidate_positions([state])
    scores = model.forward([state])[0]

    cols = candidates.left_cols + candidates.right_cols
    for col, distance, position in zip(cols, distances, positions):
        score = scores.output_hx[0, col]
        distance_grad, position_grad = torch.autograd.grad(score, [model.distance_embedding.weight, model.stack_position_embedding.weight], retain_graph=True)
        assert torch.nonzero(distance_grad.norm(dim=1)).squeeze(1).tolist() == [distance]
        assert torch.nonzero(position_grad.norm(dim=1)).squeeze(1).tolist() == [position]
        # the candidate still uses exactly its own words
        assert used_words(score, word_embeddings) == {candidates_word(candidates, col), heads[-1]}

def candidates_word(candidates, col):
    """
    The candidate word for an output column of a single state
    """
    cols = candidates.left_cols + candidates.right_cols
    words = candidates.left_words + candidates.right_words
    return words[cols.index(col)]

def test_candidate_slots():
    """
    Each candidate's position among its own state's candidates, left attachments first
    """
    states = [build_state(heads, word_position) for heads, word_position in STATES]
    slots = candidate_slots(states)
    candidates = attachment_candidates(states)
    assert len(slots) == len(candidates.left_words) + len(candidates.right_words)
    # left: words 1..6 of the first state, then words 1..7 of the third
    # right: heads 1 and 3 of the first state, then head 2 of the third
    assert slots == list(range(6)) + list(range(7)) + [6, 7] + [7]

@pytest.mark.parametrize("transition, col", [(ProjectiveLeft("dep"), 4),            # attach 6 to 3
                                             (NonprojectiveLeft("dep", 1), 2),      # attach 6 to 1
                                             (ProjectiveRight("dep"), 9),           # attach 3 to 6
                                             (NonprojectiveRight("dep", 1), 8)])    # attach 1 to 6
def test_store_chosen_arcs(arc_model, transition, col):
    """
    Applying an attachment stores the keys and values of that candidate's arc
    """
    torch.manual_seed(1234)
    model = arc_model
    heads, word_position = STATES[0]
    state, _ = state_with_embeddings(model, heads, word_position)
    candidates = attachment_candidates([state])
    scores = model.forward([state])[0]
    # the row of scores.arc_hx for the column of this transition
    row = (candidates.left_cols + candidates.right_cols).index(col)

    stored = model.store_chosen_arcs([state], [transition], scores)[0]
    assert stored.chosen_arcs.count == 1
    assert stored.chosen_arcs.row == 0
    expected = model.arc_attention_layers[0].key_value(scores.arc_hx[0][row])
    assert torch.allclose(stored.chosen_arcs.buffer[0, 0, 0], expected)
    assert stored.chosen_arcs.buffer[0, 1:].abs().sum() == 0

    # a Shift doesn't build an arc, but still gets the updated buffer
    shifted = model.store_chosen_arcs([stored], [Shift()], scores)[0]
    assert shifted.chosen_arcs.count == 1
    assert shifted.chosen_arcs.buffer is stored.chosen_arcs.buffer

def test_attend_to_chosen_arcs(arc_model):
    """
    Each candidate attends to exactly the arcs its own state has built
    """
    torch.manual_seed(1234)
    model = arc_model
    num_words = 8
    word_embeddings = torch.randn(2, num_words + 1, model.args['hidden_dim'] * 2)
    text = [["w%d" % idx for idx in range(num_words)]] * 2
    states = model.build_initial_states(None, None, text, word_embeddings, [num_words + 1] * 2)
    buffer = torch.randn(2, num_words + 1, 1, model.args['transition_arc_attention_dim'] * 2, requires_grad=True)
    states = [states[0]._replace(current_heads=[1, 3], word_position=4, chosen_arcs=ChosenArcs(buffer, 0, 2)),
              states[1]._replace(current_heads=[5, 7], word_position=7, chosen_arcs=ChosenArcs(buffer, 1, 3))]
    candidates = attachment_candidates(states)
    scores = model.forward(states)[0]

    counts = [2, 3]
    for state_idx, col in zip(candidates.left_states + candidates.right_states, candidates.left_cols + candidates.right_cols):
        score = scores.output_hx[state_idx, col]
        grad = torch.autograd.grad(score, buffer, retain_graph=True)[0]
        used = grad.flatten(2).norm(dim=2)
        # only this state's arcs, and only the ones it has built
        assert torch.all(used[state_idx, :counts[state_idx]] > 0)
        assert torch.all(used[state_idx, counts[state_idx]:] == 0)
        assert torch.all(used[1 - state_idx] == 0)

def test_attend_to_arc_start(arc_model):
    """
    Before any arcs are built, the candidates attend to arc_start
    """
    torch.manual_seed(1234)
    model = arc_model
    state, word_embeddings = state_with_embeddings(model, [1, 2], 2)
    assert state.chosen_arcs.count == 0
    candidates = attachment_candidates([state])
    scores = model.forward([state])[0]
    for col in candidates.left_cols + candidates.right_cols:
        score = scores.output_hx[0, col]
        assert torch.isfinite(score)
        start_grad, gate_grad = torch.autograd.grad(score, [model.arc_start, model.arc_attention_layers[0].gate], retain_graph=True)
        assert start_grad.norm() > 0
        assert gate_grad.abs() > 0

def test_two_layers(two_layer_model):
    """
    With two layers, the scores use both layers, and each layer stores the arc's input to it
    """
    torch.manual_seed(1234)
    model = two_layer_model
    heads, word_position = STATES[0]
    state, _ = state_with_embeddings(model, heads, word_position)
    candidates = attachment_candidates([state])
    scores = model.forward([state])[0]
    gates = [layer.gate for layer in model.arc_attention_layers]
    for col in candidates.left_cols + candidates.right_cols:
        grads = torch.autograd.grad(scores.output_hx[0, col], gates, retain_graph=True)
        assert all(grad.abs() > 0 for grad in grads)

    # the input to the first layer is merge_output, which doesn't use the attention,
    # and the input to the second layer is the output of the first
    assert len(scores.arc_hx) == 2
    first_grads = torch.autograd.grad(scores.arc_hx[0].sum(), gates, retain_graph=True, allow_unused=True)
    assert all(grad is None for grad in first_grads)
    second_grads = torch.autograd.grad(scores.arc_hx[1].sum(), gates, retain_graph=True, allow_unused=True)
    assert second_grads[0].abs() > 0
    assert second_grads[1] is None

    # PL attaches 6 to 3, which is column 4
    row = (candidates.left_cols + candidates.right_cols).index(4)
    stored = model.store_chosen_arcs([state], [ProjectiveLeft("dep")], scores)[0]
    for layer_idx, layer in enumerate(model.arc_attention_layers):
        expected = layer.key_value(scores.arc_hx[layer_idx][row])
        assert torch.allclose(stored.chosen_arcs.buffer[0, 0, layer_idx], expected)

def test_two_layers_store_output(two_layer_output_model):
    """
    With --transition_arc_attention_store output, every layer stores the output of the last layer
    """
    torch.manual_seed(1234)
    model = two_layer_output_model
    heads, word_position = STATES[0]
    state, _ = state_with_embeddings(model, heads, word_position)
    candidates = attachment_candidates([state])
    scores = model.forward([state])[0]
    assert len(scores.arc_hx) == 2
    assert scores.arc_hx[0] is scores.arc_hx[1]
    # the output of the last layer has been through both layers of attention
    gates = [layer.gate for layer in model.arc_attention_layers]
    grads = torch.autograd.grad(scores.arc_hx[0].sum(), gates, retain_graph=True)
    assert all(grad.abs() > 0 for grad in grads)

    row = (candidates.left_cols + candidates.right_cols).index(4)
    stored = model.store_chosen_arcs([state], [ProjectiveLeft("dep")], scores)[0]
    for layer_idx, layer in enumerate(model.arc_attention_layers):
        expected = layer.key_value(scores.arc_hx[-1][row])
        assert torch.allclose(stored.chosen_arcs.buffer[0, 0, layer_idx], expected)

def test_no_mlp(arc_model):
    """
    Without --transition_arc_attention_mlp, the layers have no feed forward parameters
    """
    for layer in arc_model.arc_attention_layers:
        assert layer.mlp_dim == 0
        assert not hasattr(layer, "mlp_input")
        assert not hasattr(layer, "mlp_gate")

def test_mlp(mlp_output_model):
    """
    With the feed forward layer, the scores and the stored output both go through it
    """
    torch.manual_seed(1234)
    model = mlp_output_model
    layer = model.arc_attention_layers[0]
    assert layer.mlp_dim == model.merge_hidden_dim
    assert layer.mlp_input.weight.shape == (model.merge_hidden_dim, model.merge_hidden_dim)
    heads, word_position = STATES[0]
    state, _ = state_with_embeddings(model, heads, word_position)
    candidates = attachment_candidates([state])
    scores = model.forward([state])[0]
    for col in candidates.left_cols + candidates.right_cols:
        gate_grad, mlp_gate_grad = torch.autograd.grad(scores.output_hx[0, col], [layer.gate, layer.mlp_gate], retain_graph=True)
        assert gate_grad.abs() > 0
        assert mlp_gate_grad.abs() > 0
    # with --transition_arc_attention_store output, the stored arcs include the feed forward layer
    mlp_gate_grad = torch.autograd.grad(scores.arc_hx[0].sum(), layer.mlp_gate, retain_graph=True)[0]
    assert mlp_gate_grad.abs() > 0

SKIP_ARGS = ["--transition_lstm_skip", "3", "--transition_stack_skip", "3", "--transition_skip_dim", "8"]

@pytest.fixture(scope="module")
def skip_model(tmp_path_factory):
    return build_transition_model(tmp_path_factory.mktemp("skip_model"), SKIP_ARGS)

def test_no_skip(transition_model):
    """
    Without the soft skip flags, there are no skip parameters
    """
    assert transition_model.transition_skip is None
    assert transition_model.partial_tree_skip is None
    assert not any("skip" in name for name, _ in transition_model.named_parameters())

def test_skip_starts_on_previous_state(skip_model):
    """
    At the start of training, the query is 0, so the weights come from the slot biases,
    which put most of the weight on the previous state
    """
    skip = skip_model.partial_tree_skip
    assert skip.num_slots == 3
    num_layers = skip_model.args['num_layers']
    hidden_dim = skip_model.args['hidden_dim']
    h = torch.randn(num_layers, 2, 3, hidden_dim)
    c = torch.randn(num_layers, 2, 3, hidden_dim)
    inputs = torch.randn(2, hidden_dim * 2)
    h0, c0, weights = skip(inputs, h, c, torch.tensor([3, 1]))
    assert weights[0, 0] > 0.9
    assert torch.allclose(weights[0], torch.softmax(skip.slot_bias.detach(), dim=0))
    # with one valid slot, it gets all of the weight
    assert torch.allclose(weights[1], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(h0[:, 1], h[:, 1, 0])
    assert torch.allclose(c0[:, 1], c[:, 1, 0])

def lstm_history(num_layers, hidden_dim, length, offset):
    """
    A history of length entries, each from its own batched step, where every value of entry i is offset + i
    """
    history = []
    for idx in range(length):
        value = torch.full((num_layers, 2, hidden_dim), float(offset + idx))
        # the state is in row 1 of each batched step
        history.append(TransitionLSTMEmbedding(value, -value, 1))
    return history

def test_start_lstm_states_slots(skip_model):
    """
    Forcing the weight onto one slot gives the state that many steps before the previous state,
    or the start state if the history is too short, and never a masked slot
    """
    model = skip_model
    skip = model.partial_tree_skip
    num_layers = model.args['num_layers']
    hidden_dim = model.args['hidden_dim']
    start_h = torch.full((num_layers, hidden_dim), -100.0)
    start_c = torch.full((num_layers, hidden_dim), 100.0)
    # one state with a long history, values 10..14, one with values 20..21, one with nothing
    histories = [lstm_history(num_layers, hidden_dim, 5, 10),
                 lstm_history(num_layers, hidden_dim, 2, 20),
                 []]
    inputs = torch.zeros(3, hidden_dim * 2)

    with torch.no_grad():
        original_bias = skip.slot_bias.clone()
        try:
            for slot in range(3):
                skip.slot_bias.fill_(-1e4)
                skip.slot_bias[slot] = 0.0
                h0, c0 = model.start_lstm_states(skip, histories, inputs, start_h, start_c)
                assert h0.shape == (num_layers, 3, hidden_dim)
                # slot k of the long history is k steps before the last entry
                assert torch.allclose(h0[:, 0], torch.full((num_layers, hidden_dim), 14.0 - slot))
                assert torch.allclose(c0[:, 0], torch.full((num_layers, hidden_dim), slot - 14.0))
                # the short history has 21, 20, then the start state
                expected = [21.0, 20.0, -100.0][slot]
                assert torch.allclose(h0[:, 1], torch.full((num_layers, hidden_dim), expected))
                # the empty history only has the start state
                assert torch.allclose(h0[:, 2], start_h)
                assert torch.allclose(c0[:, 2], start_c)
        finally:
            skip.slot_bias.copy_(original_bias)

def test_start_lstm_states_without_skip(transition_model):
    """
    Without a skip, the step starts from the last entry of each history, or the start state
    """
    model = transition_model
    num_layers = model.args['num_layers']
    hidden_dim = model.args['hidden_dim']
    start_h = torch.full((num_layers, hidden_dim), -100.0)
    start_c = torch.full((num_layers, hidden_dim), 100.0)
    histories = [lstm_history(num_layers, hidden_dim, 5, 10), []]
    h0, c0 = model.start_lstm_states(None, histories, None, start_h, start_c)
    assert torch.allclose(h0[:, 0], torch.full((num_layers, hidden_dim), 14.0))
    assert torch.allclose(h0[:, 1], start_h)

def parse_steps(model, state, transitions):
    """
    Apply transitions to state with update_states, running forward() before each one
    """
    states = [state]
    for transition in transitions:
        scores, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0 = model.forward(states)
        states = model.update_states(states, [transition], scores, transition_h0, transition_c0, partial_tree_h0, partial_tree_c0)
    return states[0]

def test_forward_skip_uses_earlier_states(skip_model):
    """
    With the soft skips, the transition and stack LSTMs take part of their
    start from states before the previous one, so the skip parameters get gradients
    """
    torch.manual_seed(1234)
    model = skip_model
    state, word_embeddings = state_with_embeddings(model, [], 0)
    state = parse_steps(model, state, [Shift(), Shift(), Shift(), Shift()])
    assert len(state.current_heads) == 4
    assert len(state.subtree_lstm_embeddings) == 4

    scores = model.forward([state])[0]
    shift_score = scores.output_hx[0, 0]
    # the query starts at 0, so the keys don't get a gradient until the query moves
    skip_params = [model.transition_skip.slot_bias, model.transition_skip.query.weight,
                   model.partial_tree_skip.slot_bias, model.partial_tree_skip.query.weight]
    grads = torch.autograd.grad(shift_score, skip_params, retain_graph=True)
    assert all(grad.abs().sum() > 0 for grad in grads)
    # the stack LSTM reads the top of the stack, and through the skip, the
    # states before it, so every word on the stack contributes
    assert used_words(shift_score, word_embeddings) >= {1, 2, 3, 4}

def test_skip_nonprojective_rebuild(skip_model):
    """
    A nonprojective attachment from the middle of the stack rebuilds the stack LSTM states with the skips
    """
    torch.manual_seed(1234)
    model = skip_model
    state, _ = state_with_embeddings(model, [], 0)
    state = parse_steps(model, state, [Shift(), Shift(), Shift(), Shift()])
    state = parse_steps(model, state, [NonprojectiveRight("dep", 2)])
    assert state.current_heads == [1, 3, 4]
    assert len(state.subtree_lstm_embeddings) == len(state.current_heads)
