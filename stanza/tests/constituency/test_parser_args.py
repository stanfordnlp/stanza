"""
Tests for how constituency_parser.parse_args resolves the transformer finetuning flags
"""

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

def test_save_name_pool():
    """
    {pool} in the save_name is replaced with the --bert_pooling method
    """
    args = parse('--bert_pooling', 'attn', '--save_name', '{shorthand}_{pool}_constituency.pt')
    assert args['save_name'].endswith('en_test_attn_constituency.pt')

    args = parse('--save_name', '{shorthand}_{pool}_constituency.pt')
    assert args['save_name'].endswith('en_test_last_constituency.pt')
