import os

import pytest
import torch
import torch.nn as nn

from stanza.models.common import pretrain
from stanza.models.common.maxout_linear import MaxoutLinear
from stanza.models.common.utils import set_random_seed
from stanza.models.constituency import lstm_model
from stanza.models.constituency import parse_transitions
from stanza.models.constituency import tree_reader
from stanza.tests import *
from stanza.tests.constituency import test_parse_transitions
from stanza.models.constituency.trainer import Trainer
from stanza.tests.constituency.test_trainer import build_trainer, TREEBANK

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

@pytest.fixture(scope="module")
def pretrain_file():
    return f'{TEST_WORKING_DIR}/in/tiny_emb.pt'

def build_model(pretrain_file, *args):
    # By default, we turn off multistage, since that can turn off various other structures in the initial training
    args = ['--no_multistage', '--pattn_num_layers', '4', '--pattn_d_model', '256', '--hidden_size', '128', '--use_lattn'] + list(args)
    trainer = build_trainer(pretrain_file, *args)
    return trainer.model

@pytest.fixture(scope="module")
def unary_model(pretrain_file):
    return build_model(pretrain_file, "--transition_scheme", "TOP_DOWN_UNARY")

def test_initial_state(unary_model):
    test_parse_transitions.test_initial_state(unary_model)

def test_shift(pretrain_file):
    # TODO: might be good to include some tests specifically for shift
    # in the context of a model with unaries
    model = build_model(pretrain_file)
    test_parse_transitions.test_shift(model)

def test_unary(unary_model):
    test_parse_transitions.test_unary(unary_model)

def test_unary_requires_root(unary_model):
    test_parse_transitions.test_unary_requires_root(unary_model)

def test_open(unary_model):
    test_parse_transitions.test_open(unary_model)

def test_compound_open(pretrain_file):
    model = build_model(pretrain_file, '--transition_scheme', "TOP_DOWN_COMPOUND")
    test_parse_transitions.test_compound_open(model)

def test_in_order_open(pretrain_file):
    model = build_model(pretrain_file, '--transition_scheme', "IN_ORDER")
    test_parse_transitions.test_in_order_open(model)

def test_close(unary_model):
    test_parse_transitions.test_close(unary_model)

def run_forward_checks(model, num_states=1):
    """
    Run a couple small transitions and a forward pass on the given model

    Results are not checked in any way.  This function allows for
    testing that building models with various options results in a
    functional model.
    """
    states = test_parse_transitions.build_initial_state(model, num_states)
    model(states)

    shift = parse_transitions.Shift()
    shifts = [shift for _ in range(num_states)]
    states = model.bulk_apply(states, shifts)
    model(states)

    open_transition = parse_transitions.OpenConstituent("NP")
    open_transitions = [open_transition for _ in range(num_states)]
    assert open_transition.is_legal(states[0], model)
    states = model.bulk_apply(states, open_transitions)
    assert states[0].num_opens == 1
    model(states)

    states = model.bulk_apply(states, shifts)
    model(states)
    states = model.bulk_apply(states, shifts)
    model(states)
    assert states[0].num_opens == 1
    # now should have "mox", "opal" on the constituents

    close_transition = parse_transitions.CloseConstituent()
    close_transitions = [close_transition for _ in range(num_states)]
    assert close_transition.is_legal(states[0], model)
    states = model.bulk_apply(states, close_transitions)
    assert states[0].num_opens == 0

    model(states)

def test_unary_forward(unary_model):
    """
    Checks that the forward pass doesn't crash when run after various operations

    Doesn't check the forward pass for making reasonable answers
    """
    run_forward_checks(unary_model)

def test_lstm_forward(pretrain_file):
    model = build_model(pretrain_file)
    run_forward_checks(model, num_states=1)
    run_forward_checks(model, num_states=2)

def test_lstm_layers(pretrain_file):
    model = build_model(pretrain_file, '--num_lstm_layers', '1')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--num_lstm_layers', '2')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--num_lstm_layers', '3')
    run_forward_checks(model)

def test_multiple_output_forward(pretrain_file):
    """
    Test a couple different sizes of output layers
    """
    model = build_model(pretrain_file, '--num_output_layers', '1', '--num_lstm_layers', '2')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--num_output_layers', '2', '--num_lstm_layers', '2')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--num_output_layers', '3', '--num_lstm_layers', '2')
    run_forward_checks(model)

def test_no_tag_embedding_forward(pretrain_file):
    """
    Test that the model continues to work if the tag embedding is turned on or off
    """
    model = build_model(pretrain_file, '--tag_embedding_dim', '20')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--tag_embedding_dim', '0')
    run_forward_checks(model)

def test_forward_combined_dummy(pretrain_file):
    """
    Tests combined dummy and open node embeddings
    """
    model = build_model(pretrain_file, '--combined_dummy_embedding')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--no_combined_dummy_embedding')
    run_forward_checks(model)

def test_nonlinearity_init(pretrain_file):
    """
    Tests that different initialization methods of the nonlinearities result in valid tensors
    """
    model = build_model(pretrain_file, '--nonlinearity', 'relu')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--nonlinearity', 'tanh')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--nonlinearity', 'silu')
    run_forward_checks(model)

def test_forward_charlm(pretrain_file):
    """
    Tests loading and running a charlm

    Note that this doesn't test the results of the charlm itself,
    just that the model is shaped correctly
    """
    forward_charlm_path = os.path.join(TEST_MODELS_DIR, "en", "forward_charlm", "1billion.pt")
    backward_charlm_path = os.path.join(TEST_MODELS_DIR, "en", "backward_charlm", "1billion.pt")
    assert os.path.exists(forward_charlm_path), "Need to download en test models (or update path to the forward charlm)"
    assert os.path.exists(backward_charlm_path), "Need to download en test models (or update path to the backward charlm)"

    model = build_model(pretrain_file, '--charlm_forward_file', forward_charlm_path, '--charlm_backward_file', backward_charlm_path, '--sentence_boundary_vectors', 'none')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--charlm_forward_file', forward_charlm_path, '--charlm_backward_file', backward_charlm_path, '--sentence_boundary_vectors', 'words')
    run_forward_checks(model)

def test_forward_bert(pretrain_file):
    """
    Test on a tiny Bert, which hopefully does not take up too much disk space or memory
    """
    bert_model = "hf-internal-testing/tiny-bert"

    model = build_model(pretrain_file, '--bert_model', bert_model)
    run_forward_checks(model)


def test_forward_xlnet(pretrain_file):
    """
    Test on a tiny xlnet, which hopefully does not take up too much disk space or memory
    """
    bert_model = "hf-internal-testing/tiny-random-xlnet"

    model = build_model(pretrain_file, '--bert_model', bert_model)
    run_forward_checks(model)


def test_forward_sentence_boundaries(pretrain_file):
    """
    Test start & stop boundary vectors
    """
    model = build_model(pretrain_file, '--sentence_boundary_vectors', 'everything')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--sentence_boundary_vectors', 'words')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--sentence_boundary_vectors', 'none')
    run_forward_checks(model)

def test_forward_constituency_composition(pretrain_file):
    """
    Test different constituency composition functions
    """
    model = build_model(pretrain_file, '--constituency_composition', 'bilstm')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'max')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'key')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'untied_key')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'untied_max')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'bilstm_max')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'tree_lstm')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'tree_lstm_cx')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'bigram')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'attn')
    run_forward_checks(model, num_states=2)

@pytest.mark.parametrize("scheme", ["TOP_DOWN_UNARY", "IN_ORDER_UNARY"])
@pytest.mark.parametrize("composition", ["bilstm", "bilstm_max", "untied_max", "key", "untied_key", "attn", "bigram", "tree_lstm", "tree_lstm_cx"])
def test_unary_scheme_compositions(pretrain_file, scheme, composition):
    """
    The CompoundUnary transitions work with compositions which embed the label
    """
    from stanza.models.constituency import transition_sequence
    from stanza.models.constituency import tree_reader
    from stanza.tests.constituency.test_trainer import TREEBANK

    model = build_model(pretrain_file, '--transition_scheme', scheme, '--constituency_composition', composition)
    model.eval()
    trees = tree_reader.read_trees(TREEBANK)
    sequences = [transition_sequence.build_sequence(tree, model.transition_scheme) for tree in trees]
    states = model.initial_state_from_gold_trees(trees, sequences)
    with torch.no_grad():
        while any(state.num_transitions < len(state.gold_sequence) for state in states):
            finished = [state for state in states if state.num_transitions == len(state.gold_sequence)]
            unfinished = [state for state in states if state.num_transitions < len(state.gold_sequence)]
            states = finished + model.bulk_apply(unfinished, [state.gold_sequence[state.num_transitions] for state in unfinished])
    built = sorted(str(state.get_tree(model)) for state in states)
    assert built == sorted(str(tree) for tree in trees)

def compose_two_labels(model, labels):
    """
    Compose the same two children under each of the labels, returning the hx of each new constituent
    """
    from collections import namedtuple
    from stanza.models.constituency.lstm_model import Constituent
    from stanza.models.constituency.parse_tree import Tree
    StackNode = namedtuple("StackNode", ['value'])
    hx = torch.randn(2, 1, model.hidden_size, device=next(model.parameters()).device)
    children = [StackNode(Constituent(Tree("NN", Tree("word%d" % idx)), hx[idx], None)) for idx in range(2)]
    constituents = model.build_constituents(labels, [children for _ in labels])
    return [x.tree_hx for x in constituents], children

@pytest.mark.parametrize("label_composition", ["bias", "film"])
def test_max_label_composition(pretrain_file, label_composition):
    """
    The label vectors start at 0, so the model starts the same as MAX, then the label changes the result
    """
    model = build_model(pretrain_file, '--constituency_composition', 'MAX', '--max_label_composition', label_composition)
    model.eval()
    assert model.max_label_shift.weight.abs().sum() == 0
    if label_composition == 'film':
        assert model.max_label_scale.weight.abs().sum() == 0
    else:
        assert not hasattr(model, 'max_label_scale')

    labels = [('NP',), ('VP',)]
    with torch.no_grad():
        (np_hx, vp_hx), children = compose_two_labels(model, labels)
        expected = model.nonlinearity(model.reduce_linear(torch.max(children[0].value.tree_hx, children[1].value.tree_hx)))
    assert torch.allclose(np_hx, expected.squeeze(0), atol=1e-6)
    assert torch.allclose(np_hx, vp_hx)

    with torch.no_grad():
        nn.init.normal_(model.max_label_shift.weight)
        if label_composition == 'film':
            nn.init.normal_(model.max_label_scale.weight)
        (np_hx, vp_hx), _ = compose_two_labels(model, labels)
    assert not torch.allclose(np_hx, vp_hx)

def test_max_label_composition_backward(pretrain_file):
    """
    The label vectors get gradients for the labels which were used
    """
    model = build_model(pretrain_file, '--constituency_composition', 'MAX', '--max_label_composition', 'film')
    model.train()
    hxs, _ = compose_two_labels(model, [('NP',), ('NP',)])
    sum(x.sum() for x in hxs).backward()
    np_idx = model.constituent_open_map[('NP',)]
    vp_idx = model.constituent_open_map[('VP',)]
    assert model.max_label_shift.weight.grad[np_idx].abs().sum() > 0
    assert model.max_label_shift.weight.grad[vp_idx].abs().sum() == 0
    # the scale multiplies reduce_linear's output, which is not 0
    assert model.max_label_scale.weight.grad[np_idx].abs().sum() > 0

def test_max_label_composition_other_composition(pretrain_file):
    with pytest.raises(ValueError):
        build_model(pretrain_file, '--constituency_composition', 'BILSTM', '--max_label_composition', 'bias')

def test_max_label_composition_none(pretrain_file):
    """
    Plain MAX has no label vectors
    """
    model = build_model(pretrain_file, '--constituency_composition', 'MAX')
    assert model.max_label_composition == 'none'
    assert not hasattr(model, 'max_label_shift')
    assert not hasattr(model, 'max_label_scale')

def test_max_label_composition_save_load(pretrain_file, tmp_path):
    """
    The label vectors are saved, and the loaded model keeps its own setting
    """
    trainer = build_trainer(pretrain_file, '--no_multistage', '--constituency_composition', 'MAX', '--max_label_composition', 'film')
    with torch.no_grad():
        nn.init.normal_(trainer.model.max_label_shift.weight)
        nn.init.normal_(trainer.model.max_label_scale.weight)
    save_name = str(tmp_path / "film.pt")
    trainer.save(save_name)
    loaded = Trainer.load(save_name, args={'device': trainer.device, 'max_label_composition': 'none'})
    assert loaded.model.max_label_composition == 'film'
    assert torch.allclose(loaded.model.max_label_shift.weight, trainer.model.max_label_shift.weight)
    assert torch.allclose(loaded.model.max_label_scale.weight, trainer.model.max_label_scale.weight)

def test_forward_key_position(pretrain_file):
    """
    Test KEY and UNTIED_KEY either with or without reduce_position
    """
    model = build_model(pretrain_file, '--constituency_composition', 'untied_key', '--reduce_position', '0')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'untied_key', '--reduce_position', '32')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'key', '--reduce_position', '0')
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'key', '--reduce_position', '32')
    run_forward_checks(model, num_states=2)


def test_forward_attn_hidden_size(pretrain_file):
    """
    Test that when attn is used with hidden sizes not evenly divisible by reduce_heads, the model reconfigures the hidden_size
    """
    model = build_model(pretrain_file, '--constituency_composition', 'attn', '--hidden_size', '129')
    assert model.hidden_size >= 129
    assert model.hidden_size % model.reduce_heads == 0
    run_forward_checks(model, num_states=2)

    model = build_model(pretrain_file, '--constituency_composition', 'attn', '--hidden_size', '129', '--reduce_heads', '10')
    assert model.hidden_size == 130
    assert model.reduce_heads == 10

def test_forward_partitioned_attention(pretrain_file):
    """
    Test with & without partitioned attention layers
    """
    model = build_model(pretrain_file, '--pattn_num_heads', '8', '--pattn_num_layers', '8')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--pattn_num_heads', '0', '--pattn_num_layers', '0')
    run_forward_checks(model)

def test_forward_labeled_attention(pretrain_file):
    """
    Test with & without labeled attention layers
    """
    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--lattn_d_proj', '0', '--lattn_d_l', '0')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_combined_input')
    run_forward_checks(model)

def test_lattn_partitioned(pretrain_file):
    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_partitioned')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16', '--no_lattn_partitioned')
    run_forward_checks(model)


def test_lattn_combine_as_self(pretrain_file):
    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_combine_as_self')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_combine_as_self', '--no_lattn_partitioned')
    run_forward_checks(model)

def test_lattn_without_pattn(pretrain_file):
    """
    Without pattn, the lattn reads the base word inputs, with or without positions
    """
    model = build_model(pretrain_file, '--pattn_num_layers', '0', '--lattn_d_proj', '64', '--lattn_d_l', '16')
    assert model.partitioned_transformer_module is None
    assert model.label_attention_module is not None
    assert model.lattn_position is None
    assert not model.label_attention_module.label_attention.partitioned
    run_forward_checks(model)

    model = build_model(pretrain_file, '--pattn_num_layers', '0', '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_d_positional', '32')
    assert model.lattn_position is not None
    assert model.label_attention_module.label_attention.partitioned
    assert model.label_attention_module.label_attention.d_positional == 32
    run_forward_checks(model)

    model = build_model(pretrain_file, '--pattn_num_layers', '0', '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_d_positional', '32', '--lattn_combine_as_self')
    run_forward_checks(model)

def test_lattn_without_pattn_save_load(pretrain_file, tmp_path):
    """
    The position encoding is not saved, and is rebuilt when the model is loaded
    """
    trainer = build_trainer(pretrain_file, '--no_multistage', '--pattn_num_layers', '0', '--hidden_size', '128', '--use_lattn',
                            '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_d_positional', '32')
    save_name = str(tmp_path / "lattn.pt")
    trainer.save(save_name)
    # Trainer.load leaves the model on the cpu unless told otherwise,
    # and the gpu & cpu results differ by more than allclose allows
    loaded = Trainer.load(save_name, args={'device': trainer.device})
    assert loaded.device == trainer.device
    assert loaded.model.partitioned_transformer_module is None
    assert loaded.model.lattn_position is not None
    trainer.model.eval()
    loaded.model.eval()
    words = list(zip(["Unban", "Mox", "Opal"], ["VB", "NNP", "NNP"]))
    with torch.no_grad():
        original = torch.stack([node.hx for node in trainer.model.initial_state_from_words([words])[0].word_queue])
        reloaded = torch.stack([node.hx for node in loaded.model.initial_state_from_words([words])[0].word_queue])
    assert torch.allclose(original, reloaded)

def test_lattn_follows_saved_weights(pretrain_file, tmp_path):
    """
    A model saved without label attention weights loads without label attention, whatever the args say
    """
    trainer = build_trainer(pretrain_file, '--no_multistage', '--pattn_num_layers', '0', '--hidden_size', '128', '--no_use_lattn')
    assert trainer.model.label_attention_module is None
    save_name = str(tmp_path / "no_lattn.pt")
    trainer.save(save_name)
    loaded = Trainer.load(save_name, args={'use_lattn': True, 'lattn_d_proj': 64, 'lattn_d_l': 16})
    assert loaded.model.label_attention_module is None

@pytest.mark.parametrize("extra_args", [[], ['--no_lattn_combined_input'], ['--lattn_combine_as_self'], ['--lattn_q_as_matrix'],
                                        ['--pattn_num_layers', '0'], ['--pattn_num_layers', '0', '--lattn_d_positional', '32']])
def test_lattn_batch_invariant(pretrain_file, extra_args):
    """
    In eval mode, a sentence's word queue should not depend on the other sentences in its batch
    """
    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16', *extra_args)
    assert model.label_attention_module is not None
    model.eval()
    short = list(zip(["Unban", "Mox", "Opal"], ["VB", "NNP", "NNP"]))
    long = list(zip(["I", "want", "to", "unban", "Mox", "Opal", "now"], ["PRP", "VBP", "TO", "VB", "NNP", "NNP", "RB"]))
    with torch.no_grad():
        alone = model.initial_state_from_words([short])[0]
        batched = model.initial_state_from_words([long, short, long])[1]
    alone = torch.stack([node.hx for node in alone.word_queue])
    batched = torch.stack([node.hx for node in batched.word_queue])
    assert torch.allclose(alone, batched, atol=1e-5)

def test_lattn_projection(pretrain_file):
    """
    Test with & without labeled attention layers
    """
    with pytest.raises(ValueError):
        # this is too small
        model = build_model(pretrain_file, '--pattn_d_model', '1024', '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_d_input_proj', '256', '--lattn_partitioned')
        run_forward_checks(model)

    model = build_model(pretrain_file, '--pattn_d_model', '1024', '--lattn_d_proj', '64', '--lattn_d_l', '16', '--no_lattn_partitioned', '--lattn_d_input_proj', '256')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_d_input_proj', '768')
    run_forward_checks(model)

    # check that it works if we turn off the projection,
    # in case having it on beccomes the default
    model = build_model(pretrain_file, '--lattn_d_proj', '64', '--lattn_d_l', '16', '--lattn_d_input_proj', '0')
    run_forward_checks(model)

def test_forward_timing_choices(pretrain_file):
    """
    Test different timing / position encodings
    """
    model = build_model(pretrain_file, '--pattn_num_heads', '4', '--pattn_num_layers', '4', '--pattn_timing', 'sin')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--pattn_num_heads', '4', '--pattn_num_layers', '4', '--pattn_timing', 'learned')
    run_forward_checks(model)

def test_transition_stack(pretrain_file):
    """
    Test different transition stack types: lstm & attention
    """
    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_stack', 'attn', '--transition_heads', '1')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_stack', 'attn', '--transition_heads', '4')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_stack', 'lstm')
    run_forward_checks(model)

    # the transition_hidden_size is not divisible by the number of heads,
    # so the model should increase the transition_hidden_size to fit
    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_stack', 'attn', '--transition_heads', '3', '--transition_hidden_size', '20')
    assert model.transition_hidden_size == 21
    run_forward_checks(model)

def test_constituent_stack(pretrain_file):
    """
    Test different constituent stack types: lstm & attention
    """
    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--constituent_stack', 'attn', '--constituent_heads', '1')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--constituent_stack', 'attn', '--constituent_heads', '4')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--constituent_stack', 'lstm')
    run_forward_checks(model)

    # the hidden_size is not divisible by the number of heads,
    # so the model should increase the hidden_size to fit
    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--constituent_stack', 'attn', '--constituent_heads', '6')
    assert model.hidden_size == 132
    run_forward_checks(model)

def test_different_transition_sizes(pretrain_file):
    """
    If the transition hidden size and embedding size are different, the model should still work
    """
    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_embedding_dim', '10', '--transition_hidden_size', '10',
                        '--sentence_boundary_vectors', 'everything')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_embedding_dim', '20', '--transition_hidden_size', '10',
                        '--sentence_boundary_vectors', 'everything')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_embedding_dim', '10', '--transition_hidden_size', '20',
                        '--sentence_boundary_vectors', 'everything')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_embedding_dim', '10', '--transition_hidden_size', '10',
                        '--sentence_boundary_vectors', 'none')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_embedding_dim', '20', '--transition_hidden_size', '10',
                        '--sentence_boundary_vectors', 'none')
    run_forward_checks(model)

    model = build_model(pretrain_file,
                        '--pattn_num_layers', '0', '--lattn_d_proj', '0',
                        '--transition_embedding_dim', '10', '--transition_hidden_size', '20',
                        '--sentence_boundary_vectors', 'none')
    run_forward_checks(model)

def test_relative_attention(pretrain_file):
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--no_rattn_cat')
    run_forward_checks(model)

def test_relative_attention_cat(pretrain_file):
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_cat')
    run_forward_checks(model)
    cat_size = model.word_input_size

    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--no_rattn_cat')
    run_forward_checks(model)
    no_cat_size = model.word_input_size
    assert cat_size > no_cat_size

def test_relative_attention_directional(pretrain_file):
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--no_rattn_forward', '--no_rattn_cat')
    run_forward_checks(model)

    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--no_rattn_reverse', '--no_rattn_cat')
    run_forward_checks(model)

def test_relative_attention_sinks(pretrain_file):
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--no_rattn_cat', '--rattn_window', '2', '--rattn_sinks', '1')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--no_rattn_cat', '--rattn_sinks', '1')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--no_rattn_cat', '--rattn_window', '2', '--rattn_sinks', '2')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--no_rattn_cat', '--rattn_sinks', '2')
    run_forward_checks(model)

def test_relative_attention_cat_sinks(pretrain_file):
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_cat', '--rattn_window', '2', '--rattn_sinks', '1')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_cat', '--rattn_sinks', '1')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_cat', '--rattn_window', '2', '--rattn_sinks', '2')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_cat', '--rattn_sinks', '2')
    run_forward_checks(model)

def test_relative_attention_endpoint_sinks(pretrain_file):
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_use_endpoint_sinks', '--rattn_window', '2', '--rattn_sinks', '1')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_use_endpoint_sinks', '--rattn_sinks', '1')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_use_endpoint_sinks', '--rattn_window', '2', '--rattn_sinks', '2')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--no_use_lattn', '--use_rattn', '--rattn_heads', '10', '--rattn_use_endpoint_sinks', '--rattn_sinks', '2')
    run_forward_checks(model)

def test_lstm_tree_forward(pretrain_file):
    """
    Test the LSTM_TREE forward pass
    """
    model = build_model(pretrain_file, '--num_tree_lstm_layers', '1', '--constituency_composition', 'tree_lstm')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--num_tree_lstm_layers', '2', '--constituency_composition', 'tree_lstm')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--num_tree_lstm_layers', '3', '--constituency_composition', 'tree_lstm')
    run_forward_checks(model)

def test_lstm_tree_cx_forward(pretrain_file):
    """
    Test the LSTM_TREE_CX forward pass
    """
    model = build_model(pretrain_file, '--num_tree_lstm_layers', '1', '--constituency_composition', 'tree_lstm_cx')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--num_tree_lstm_layers', '2', '--constituency_composition', 'tree_lstm_cx')
    run_forward_checks(model)
    model = build_model(pretrain_file, '--num_tree_lstm_layers', '3', '--constituency_composition', 'tree_lstm_cx')
    run_forward_checks(model)

def test_maxout(pretrain_file):
    """
    Test with and without maxout layers for output
    """
    hidden_size = 128

    model = build_model(pretrain_file, '--maxout_k', '0')
    run_forward_checks(model)
    # check the output size & type to check for a particularly silly bug reoccuring
    assert isinstance(model.output_layers[-1], nn.Linear)
    assert model.output_layers[-1].weight.shape[0] == len(model.transitions)

    model = build_model(pretrain_file, '--maxout_k', '2', '--hidden_size', str(hidden_size))
    run_forward_checks(model)
    assert isinstance(model.output_layers[0], MaxoutLinear)
    assert isinstance(model.output_layers[-1], nn.Linear)
    assert model.output_layers[0].linear.weight.shape[0] == hidden_size * 2
    assert model.output_layers[-1].weight.shape[0] == len(model.transitions)
    assert model.output_layers[-1].weight.shape[1] == hidden_size

    model = build_model(pretrain_file, '--maxout_k', '3', '--hidden_size', str(hidden_size))
    run_forward_checks(model)
    assert len(model.output_layers) == 2
    assert isinstance(model.output_layers[0], MaxoutLinear)
    assert isinstance(model.output_layers[-1], nn.Linear)
    assert model.output_layers[0].linear.weight.shape[0] == hidden_size * 3
    assert model.output_layers[-1].weight.shape[0] == len(model.transitions)
    assert model.output_layers[-1].weight.shape[1] == hidden_size

def check_structure_test(pretrain_file, args1, args2):
    """
    Test that the "copy" method copies the parameters from one model to another

    Also check that the copied models produce the same results
    """
    set_random_seed(1000)
    other = build_model(pretrain_file, *args1)
    other.eval()

    set_random_seed(1001)
    model = build_model(pretrain_file, *args2)
    model.eval()

    assert not torch.allclose(model.delta_embedding.weight, other.delta_embedding.weight)
    assert not torch.allclose(model.output_layers[0].weight, other.output_layers[0].weight)

    model.copy_with_new_structure(other)

    assert torch.allclose(model.delta_embedding.weight, other.delta_embedding.weight)
    assert torch.allclose(model.output_layers[0].weight, other.output_layers[0].weight)
    # the norms will be the same, as the non-zero values are all the same
    assert torch.allclose(torch.linalg.norm(model.word_lstm.weight_ih_l0), torch.linalg.norm(other.word_lstm.weight_ih_l0))

    # now, check that applying one transition to an initial state
    # results in the same values in the output states for both models
    # as the pattn layer inputs are 0, the output values should be equal
    shift = [parse_transitions.Shift()]
    model_states = test_parse_transitions.build_initial_state(model, 1)
    model_states = model.bulk_apply(model_states, shift)

    other_states = test_parse_transitions.build_initial_state(other, 1)
    other_states = other.bulk_apply(other_states, shift)

    for i, j in zip(other_states[0].word_queue, model_states[0].word_queue):
        assert torch.allclose(i.hx, j.hx, atol=1e-07)
    for i, j in zip(other_states[0].transitions, model_states[0].transitions):
        assert torch.allclose(i.lstm_hx, j.lstm_hx)
        assert torch.allclose(i.lstm_cx, j.lstm_cx)
    for i, j in zip(other_states[0].constituents, model_states[0].constituents):
        assert (i.value is None) == (j.value is None)
        if i.value is not None:
            assert torch.allclose(i.value.tree_hx, j.value.tree_hx, atol=1e-07)
        assert torch.allclose(i.lstm_hx, j.lstm_hx)
        assert torch.allclose(i.lstm_cx, j.lstm_cx)

def test_copy_with_new_structure_same(pretrain_file):
    """
    Test that copying the structure with no changes works as expected
    """
    check_structure_test(pretrain_file,
                         ['--pattn_num_layers', '0', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10'],
                         ['--pattn_num_layers', '0', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10'])

def test_copy_with_new_structure_untied(pretrain_file):
    """
    Test that copying the structure with no changes works as expected
    """
    check_structure_test(pretrain_file,
                         ['--pattn_num_layers', '0', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10', '--constituency_composition', 'MAX'],
                         ['--pattn_num_layers', '0', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10', '--constituency_composition', 'UNTIED_MAX'])

def test_copy_with_new_structure_pattn(pretrain_file):
    check_structure_test(pretrain_file,
                         ['--pattn_num_layers', '0', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10'],
                         ['--pattn_num_layers', '1', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10', '--pattn_d_model', '20', '--pattn_num_heads', '2'])

def test_copy_with_new_structure_both(pretrain_file):
    check_structure_test(pretrain_file,
                         ['--pattn_num_layers', '0', '--lattn_d_proj',  '0', '--hidden_size', '20', '--delta_embedding_dim', '10'],
                         ['--pattn_num_layers', '1', '--lattn_d_proj', '32', '--hidden_size', '20', '--delta_embedding_dim', '10', '--pattn_d_model', '20', '--pattn_num_heads', '2'])

def test_copy_with_new_structure_lattn(pretrain_file):
    check_structure_test(pretrain_file,
                         ['--pattn_num_layers', '1', '--lattn_d_proj',  '0', '--hidden_size', '20', '--delta_embedding_dim', '10', '--pattn_d_model', '20', '--pattn_num_heads', '2'],
                         ['--pattn_num_layers', '1', '--lattn_d_proj', '32', '--hidden_size', '20', '--delta_embedding_dim', '10', '--pattn_d_model', '20', '--pattn_num_heads', '2'])

def test_parse_tagged_words(pretrain_file):
    """
    Small test which doesn't check results, just execution
    """
    model = build_model(pretrain_file)

    sentence = [("I", "PRP"), ("am", "VBZ"), ("Luffa", "NNP")]

    # we don't expect a useful tree out of a random model
    # so we don't check the result
    # just check that it works without crashing
    result = model.parse_tagged_words([sentence], 10)
    assert len(result) == 1
    pts = [x for x in result[0].yield_preterminals()]

    for word, pt in zip(sentence, pts):
        assert pt.children[0].label == word[0]
        assert pt.label == word[1]

def test_no_legal_transitions(pretrain_file, monkeypatch):
    """
    If no transition is legal, predict and weighted_choice return None for that state
    """
    model = build_model(pretrain_file, '--pattn_num_layers', '0', '--lattn_d_proj', '0')
    model.eval()
    states = test_parse_transitions.build_initial_state(model, 2)
    for transition_type in (parse_transitions.Shift, parse_transitions.OpenConstituent, parse_transitions.CloseConstituent):
        monkeypatch.setattr(transition_type, "is_legal", lambda self, state, model: False)

    _, pred_trans, scores = model.predict(states)
    assert pred_trans == [None, None]
    assert scores.shape == (2,)
    assert torch.all(torch.isinf(scores))

    _, pred_trans, scores = model.weighted_choice(states)
    assert pred_trans == [None, None]
    assert scores.shape == (2,)

def test_predict_legal_fallback(pretrain_file, monkeypatch):
    """
    predict should find the best legal transition, even if it is not one of the top few
    """
    model = build_model(pretrain_file, '--pattn_num_layers', '0', '--lattn_d_proj', '0')
    model.eval()
    states = test_parse_transitions.build_initial_state(model, 2)
    with torch.no_grad():
        predictions = model.forward(states)
        _, pred_trans, scores = model.predict(states, is_legal=False)
    assert [model.transitions[x] for x in torch.argmax(predictions, dim=1).tolist()] == pred_trans
    assert torch.allclose(scores, torch.max(predictions, dim=1).values)

    # only the worst transition for the first state is legal
    worst = torch.argmin(predictions[0]).item()
    legal = model.transitions[worst]
    for transition_type in (parse_transitions.Shift, parse_transitions.OpenConstituent, parse_transitions.CloseConstituent):
        monkeypatch.setattr(transition_type, "is_legal", lambda self, state, model: self == legal)
    with torch.no_grad():
        _, pred_trans, scores = model.predict(states)
    assert pred_trans == [legal, legal]
    assert torch.allclose(scores, predictions[:, worst])

def test_word_position_dropout(pretrain_file):
    """
    --word_position_dropout zeroes whole word vectors going into the word LSTM, only when training
    """
    model = build_model(pretrain_file, '--word_position_dropout', '1.0')
    lstm_inputs = []
    def capture(module, args):
        lstm_inputs.append(args[0].data)
    hook = model.word_lstm.register_forward_pre_hook(capture)
    try:
        model.train()
        test_parse_transitions.build_initial_state(model, 2)
        assert torch.all(lstm_inputs[-1] == 0.0)

        model.eval()
        test_parse_transitions.build_initial_state(model, 2)
        assert torch.all(torch.any(lstm_inputs[-1] != 0.0, dim=1))
    finally:
        hook.remove()

@pytest.mark.parametrize("boundaries", ["none", "everything"])
def test_forward_word_position_dropout(pretrain_file, boundaries):
    """
    A model with --word_position_dropout runs in both training and eval mode
    """
    model = build_model(pretrain_file, '--word_position_dropout', '0.5', '--sentence_boundary_vectors', boundaries)
    model.train()
    run_forward_checks(model, num_states=3)
    model.eval()
    run_forward_checks(model, num_states=3)

def gold_constituents(model, trees):
    """
    Follow the gold sequence of each tree and return the final Constituent and the word queue
    """
    from stanza.models.constituency import transition_sequence
    if model.reverse_sentence:
        sequences = [transition_sequence.build_sequence(tree.reverse(), model.transition_scheme) for tree in trees]
    else:
        sequences = [transition_sequence.build_sequence(tree, model.transition_scheme) for tree in trees]
    states = model.initial_state_from_gold_trees(trees, sequences)
    word_queues = [state.word_queue for state in states]
    while not all(state.num_transitions == len(state.gold_sequence) for state in states):
        unfinished = [state for state in states if state.num_transitions < len(state.gold_sequence)]
        finished = [state for state in states if state.num_transitions == len(state.gold_sequence)]
        updated = model.bulk_apply(unfinished, [state.gold_sequence[state.num_transitions] for state in unfinished])
        # keep the original order
        by_id = {id(old): new for old, new in zip(unfinished, updated)}
        states = [by_id.get(id(state), state) for state in states]
    return [state.constituents.value.value for state in states], word_queues

@pytest.mark.parametrize("scheme", ["IN_ORDER", "IN_ORDER_COMPOUND", "IN_ORDER_UNARY", "TOP_DOWN", "TOP_DOWN_COMPOUND", "TOP_DOWN_UNARY"])
@pytest.mark.parametrize("composition", ["MAX", "BILSTM", "TREE_LSTM"])
def test_compose_subtrees(pretrain_file, scheme, composition):
    """
    Composing an entire tree outside the transition system gets the same constituent as the gold sequence
    """
    model = build_model(pretrain_file, '--transition_scheme', scheme, '--constituency_composition', composition)
    model.eval()
    trees = tree_reader.read_trees(TREEBANK)
    with torch.no_grad():
        expected, word_queues = gold_constituents(model, trees)
        composed = model.compose_subtrees(word_queues, trees, [0] * len(trees))
    assert len(composed) == len(trees)
    for tree, exp, comp in zip(trees, expected, composed):
        assert comp.value == tree
        assert torch.allclose(exp.tree_hx, comp.tree_hx, atol=1e-6)

def test_compose_subtrees_reversed(pretrain_file):
    model = build_model(pretrain_file, '--reversed')
    model.eval()
    trees = tree_reader.read_trees(TREEBANK)
    with torch.no_grad():
        expected, word_queues = gold_constituents(model, trees)
        composed = model.compose_subtrees(word_queues, [tree.reverse() for tree in trees], [0] * len(trees))
    for exp, comp in zip(expected, composed):
        assert torch.allclose(exp.tree_hx, comp.tree_hx, atol=1e-6)

def test_compose_subtrees_offset(pretrain_file):
    """
    A subtree in the middle of a sentence uses the word vectors at its own position
    """
    model = build_model(pretrain_file)
    model.eval()
    trees = tree_reader.read_trees(TREEBANK)
    # (ROOT (S (NP (PRP I)) (VP (ADVP (RB really)) (VBP hate) (NP (DT the) (NNP @MBTA)))))
    tree = trees[2]
    vp = tree.children[0].children[1]
    np = vp.children[2]
    with torch.no_grad():
        word_queues = model.initial_word_queues([list(tree.yield_preterminals())])
        composed = model.compose_subtrees(word_queues * 3, [tree, vp, np], [0, 1, 3])
        # the NP built by itself matches the NP built inside the VP
        np_alone = model.build_constituents([('NP',)], [[lstm_model.ComposedChild(model.word_node_to_constituent(word_queues[0][4])),
                                                         lstm_model.ComposedChild(model.word_node_to_constituent(word_queues[0][5]))]])
    assert composed[1].value == vp
    assert composed[2].value == np
    assert torch.allclose(composed[2].tree_hx, np_alone[0].tree_hx, atol=1e-6)
    assert not torch.allclose(composed[1].tree_hx, composed[2].tree_hx)

def test_step_path(pretrain_file):
    """
    In the COMPOUND schemes, a node at the bottom of a unary chain is built in the chain's step
    """
    tree = tree_reader.read_trees("(ROOT (S (VP (VB Seek) (NP (PRP ye)))))")[0]
    path = (0, 0)
    in_order = build_model(pretrain_file, '--transition_scheme', 'IN_ORDER')
    assert in_order.step_path(tree, path) == path
    # IN_ORDER_COMPOUND builds (S, VP) in one step, and ROOT separately
    compound = build_model(pretrain_file, '--transition_scheme', 'IN_ORDER_COMPOUND')
    assert compound.step_path(tree, path) == (0,)
    assert compound.step_path(tree, (0,)) == (0,)
    # TOP_DOWN_COMPOUND builds (ROOT, S, VP) in one step
    top_down = build_model(pretrain_file, '--transition_scheme', 'TOP_DOWN_COMPOUND')
    assert top_down.step_path(tree, path) == ()
