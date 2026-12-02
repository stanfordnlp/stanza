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

@pytest.fixture(scope="module")
def transition_model(tmp_path_factory):
    """
    A small, untrained transition parser
    """
    from stanza.models import parser
    from stanza.models.common.doc import Document
    from stanza.models.depparse.data import DataLoader
    from stanza.models.depparse.trainer import TransitionTrainer
    from stanza.tests import TEST_WORKING_DIR
    from stanza.tests.depparse.test_parser import TRAIN_DATA
    from stanza.utils.conll import CoNLL

    tmp_path = tmp_path_factory.mktemp("transition_model")
    train_file = str(tmp_path / "train.conllu")
    with open(train_file, "w", encoding="utf-8") as fout:
        fout.write(TRAIN_DATA)
    args = parser.parse_args(["--wordvec_pretrain_file", f'{TEST_WORKING_DIR}/in/tiny_emb.pt',
                              "--train_file", train_file, "--eval_file", train_file,
                              "--shorthand", "en_test", "--lang", "en", "--model_type", "transition",
                              "--save_dir", str(tmp_path), "--hidden_dim", "16"])
    pt = parser.load_pretrain(args)
    train_data, _, _ = CoNLL.conll2dict(input_file=train_file)
    data = DataLoader(Document(train_data), 1000, args, pt, evaluation=False)
    model = TransitionTrainer(args=args, vocab=data.vocab, pretrain=pt, device='cpu').model
    model.eval()
    return model

def test_forward_attachment_words(transition_model):
    """
    Each attachment score from forward() depends on exactly the word embeddings of its two words

    The gradient of each score with respect to the word embeddings is
    nonzero only for the candidate's word and the top of the stack
    """
    torch.manual_seed(1234)
    model = transition_model
    heads, word_position = STATES[0]
    num_words = 8
    word_embeddings = torch.randn(1, num_words + 1, model.args['hidden_dim'] * 2, requires_grad=True)
    states = model.build_initial_states(None, None, [["w%d" % idx for idx in range(num_words)]], word_embeddings, [num_words + 1])
    state = states[0]._replace(current_heads=list(heads), word_position=word_position)
    candidates = attachment_candidates([state])
    top = heads[-1]

    scores = model.forward([state])[0]

    def used_words(score):
        grad = torch.autograd.grad(score, word_embeddings, retain_graph=True)[0][0]
        return set(torch.nonzero(grad.norm(dim=1)).squeeze(1).tolist())

    for row, (word, col) in enumerate(zip(candidates.left_words, candidates.left_cols)):
        assert used_words(scores.output_hx[0, col]) == {word, top}
        assert used_words(scores.left_deprels[scores.left_offsets[0] + row].sum()) == {word, top}

    for row, (word, col) in enumerate(zip(candidates.right_words, candidates.right_cols)):
        assert word in heads[:-1]
        assert used_words(scores.output_hx[0, col]) == {word, top}
        assert used_words(scores.right_deprels[scores.right_offsets[0] + row].sum()) == {word, top}

def test_apply_merge_output(transition_model):
    """
    Without dropout, apply_merge_output is the same as merge_output on the concatenated input
    """
    torch.manual_seed(1234)
    model = transition_model
    num_states = 3
    attachment_dim = model.merge_hidden_dim - model.merge_words_output_dim
    attachment_input = torch.randn(num_states, attachment_dim)
    candidate_states = torch.tensor([0, 0, 1, 2, 2, 2])
    merged = torch.randn(len(candidate_states), model.merge_words_output_dim)
    for merge_output in (model.merge_output_left, model.merge_output_right):
        expected = merge_output(torch.cat([attachment_input[candidate_states], merged], dim=1))
        result = model.apply_merge_output(merge_output, attachment_input, candidate_states, merged)
        assert torch.allclose(expected, result, atol=1e-6)
