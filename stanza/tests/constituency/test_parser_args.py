"""
Tests for how constituency_parser resolves the transformer finetuning flags and builds the save name
"""

import os

import pytest

from stanza.models import constituency_parser

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

def parse(*args):
    return constituency_parser.parse_args(['--shorthand', 'en_test', '--save_dir', 'unused', '--bert_model', 'unused', '--no_seed'] + list(args))

def test_peft_multistage():
    """
    --use_peft with --multistage (the default) finetunes the transformer in the first stage
    """
    args = parse('--use_peft')
    assert args['stage1_bert_finetune']
    assert not args['bert_finetune']
    # the second stage optimizer is chosen as for any other stage 1 finetuning
    assert args['optim'] == 'adamw'

def test_peft_no_multistage():
    args = parse('--use_peft', '--no_multistage')
    assert args['bert_finetune']
    assert args['optim'] == 'adadelta'

    # with an explicit optimizer, finetuning should still be turned on
    args = parse('--use_peft', '--no_multistage', '--optim', 'adamw')
    assert args['bert_finetune']

def test_peft_explicit_flags():
    args = parse('--use_peft', '--bert_finetune')
    assert args['bert_finetune']
    assert args['stage1_bert_finetune']

    args = parse('--use_peft', '--no_stage1_bert_finetune')
    assert not args['bert_finetune']
    assert not args['stage1_bert_finetune']

def test_no_peft():
    args = parse()
    assert not args['bert_finetune']
    assert not args['stage1_bert_finetune']

def test_save_name_word_position_dropout():
    """
    {word_position_dropout} in the save_name is empty unless word positions are dropped
    """
    args = parse('--save_name', '{shorthand}_{word_position_dropout}_constituency.pt', '--shorthand', 'id_icon', '--save_dir', 'saved_models')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_constituency.pt')

    args = parse('--save_name', '{shorthand}_{word_position_dropout}_constituency.pt', '--shorthand', 'id_icon', '--save_dir', 'saved_models', '--word_position_dropout', '0.2')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_wpd0.2_constituency.pt')

def test_save_name_composition():
    """
    {composition} in the save_name is the constituency composition, with the max label composition if there is one
    """
    save_name = ['--save_name', '{shorthand}_{composition}_constituency.pt', '--shorthand', 'id_icon', '--save_dir', 'saved_models']
    args = parse(*save_name)
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_max_constituency.pt')

    args = parse(*save_name, '--constituency_composition', 'untied_max')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_untiedmax_constituency.pt')

    args = parse(*save_name, '--max_label_composition', 'bias')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_maxbias_constituency.pt')

    args = parse(*save_name, '--max_label_composition', 'film')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_maxfilm_constituency.pt')

def test_save_name_contrastive():
    """
    {contrastive} in the save_name has the weights, margin, and min count, or is empty if the losses are off
    """
    save_name = ['--save_name', '{shorthand}_{contrastive}_constituency.pt', '--shorthand', 'id_icon', '--save_dir', 'saved_models']
    args = parse(*save_name)
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_constituency.pt')

    args = parse(*save_name, '--contrastive_weight', '1.0')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_ctr1m0.5c5_constituency.pt')

    args = parse(*save_name, '--contrastive_weight', '0.3', '--contrastive_margin', '0.7', '--contrastive_min_count', '10')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_ctr0.3m0.7c10_constituency.pt')

    # the margin and count alone do not turn the loss on
    args = parse(*save_name, '--contrastive_margin', '0.7')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_constituency.pt')

    # the relabel loss alone, and both losses
    args = parse(*save_name, '--contrastive_relabel_weight', '1.0')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_rel1m0.5c5_constituency.pt')
    args = parse(*save_name, '--contrastive_weight', '3.0', '--contrastive_relabel_weight', '1.0')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_ctr3rel1m0.5c5_constituency.pt')

def test_save_name_extension():
    """
    An empty field right before the extension does not leave a _ behind
    """
    args = parse('--save_name', '{shorthand}_{word_position_dropout}.pt', '--shorthand', 'id_icon', '--save_dir', 'saved_models')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon.pt')

    args = parse('--save_name', '{shorthand}_{word_position_dropout}.pt', '--shorthand', 'id_icon', '--save_dir', 'saved_models', '--word_position_dropout', '0.2')
    assert constituency_parser.build_model_filename(args) == os.path.join('saved_models', 'id_icon_wpd0.2.pt')
