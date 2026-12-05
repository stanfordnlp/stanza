import pytest
import torch

from stanza.models.depparse.transition.model import attachment_candidates, candidate_positions, candidate_slots, distance_bucket, TransitionParser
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

def add_arcs(state, arcs):
    """
    Add (dependent, head, relation) arcs to the state's parsed graph
    """
    for dependent, head, relation in arcs:
        state.parsed_graph.add_edge(dependent, head, deprel=relation)
    return state

def test_forward_arc_attention(arc_model):
    """
    Each attachment score uses the words and relations of the arcs already in the parse
    """
    torch.manual_seed(1234)
    model = arc_model
    first, second = model.relations[0], model.relations[1]
    heads, word_position = STATES[0]
    state, word_embeddings = state_with_embeddings(model, heads, word_position)
    # words 2, 4, 5 are already attached to the heads on the stack
    state = add_arcs(state, [(2, 3, first), (4, 6, second), (5, 6, first)])
    candidates = attachment_candidates([state])
    scores = model.forward([state])[0]

    arc_words = {2, 3, 4, 5, 6}
    relation_rows = sorted({model.relation_to_id[first], model.relation_to_id[second]})
    for word, col in zip(candidates.left_words + candidates.right_words, candidates.left_cols + candidates.right_cols):
        score = scores.output_hx[0, col]
        assert used_words(score, word_embeddings) == {word, heads[-1]} | arc_words
        relation_grad, null_grad = torch.autograd.grad(score, [model.arc_relation_embedding.weight, model.arc_null], retain_graph=True)
        assert torch.nonzero(relation_grad.norm(dim=1)).squeeze(1).tolist() == relation_rows
        assert null_grad.norm() > 0

def test_forward_arc_attention_no_arcs(arc_model):
    """
    With no arcs yet, the candidates attend to arc_null alone
    """
    torch.manual_seed(1234)
    model = arc_model
    state, word_embeddings = state_with_embeddings(model, [1, 2], 2)
    candidates = attachment_candidates([state])
    scores = model.forward([state])[0]
    for word, col in zip(candidates.left_words + candidates.right_words, candidates.left_cols + candidates.right_cols):
        score = scores.output_hx[0, col]
        assert torch.isfinite(score)
        assert used_words(score, word_embeddings) == {word, 2}
        # the relation embeddings aren't used at all
        relation_grad, null_grad = torch.autograd.grad(score, [model.arc_relation_embedding.weight, model.arc_null], retain_graph=True, allow_unused=True)
        assert relation_grad is None
        assert null_grad.norm() > 0

def test_forward_arc_attention_separate_states(arc_model):
    """
    In a batch, each state's candidates only attend to that state's own arcs
    """
    torch.manual_seed(1234)
    model = arc_model
    num_words = 8
    word_embeddings = torch.randn(2, num_words + 1, model.args['hidden_dim'] * 2, requires_grad=True)
    text = [["w%d" % idx for idx in range(num_words)]] * 2
    states = model.build_initial_states(None, None, text, word_embeddings, [num_words + 1] * 2)
    relation = model.relations[0]
    first = add_arcs(states[0]._replace(current_heads=[1, 3], word_position=4), [(2, 3, relation), (4, 3, relation)])
    second = add_arcs(states[1]._replace(current_heads=[5, 7], word_position=7), [(6, 7, relation), (1, 5, relation)])
    states = [first, second]
    candidates = attachment_candidates(states)
    scores = model.forward(states)[0]

    expected_arc_words = [{2, 3, 4}, {1, 5, 6, 7}]
    cols = candidates.left_cols + candidates.right_cols
    words = candidates.left_words + candidates.right_words
    for state_idx, col, word in zip(candidates.left_states + candidates.right_states, cols, words):
        score = scores.output_hx[state_idx, col]
        grad = torch.autograd.grad(score, word_embeddings, retain_graph=True)[0]
        other = 1 - state_idx
        # nothing from the other sentence
        assert grad[other].norm() == 0
        used = set(torch.nonzero(grad[state_idx].norm(dim=1)).squeeze(1).tolist())
        assert used == {word, states[state_idx].current_heads[-1]} | expected_arc_words[state_idx]
