import pytest
import torch

from stanza.models.depparse.transition.model import attachment_candidates, TransitionParser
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
