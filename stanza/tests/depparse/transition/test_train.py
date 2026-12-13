"""
Train the transition parser on a very small amount of training data

Uses a couple sentences of UD_English-EWT as training/dev data
"""

import os
import pytest

import torch

from stanza.models.common import pretrain
from stanza.models.depparse.trainer import Trainer
from stanza.tests import TEST_WORKING_DIR
from stanza.tests.depparse.parser_training import run_training
from stanza.tests.depparse.test_parser import TRAIN_DATA, DEV_DATA

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

class TestParser:
    @pytest.fixture(scope="class")
    def wordvec_pretrain_file(self):
        return f'{TEST_WORKING_DIR}/in/tiny_emb.pt'

    def test_train(self, tmp_path, wordvec_pretrain_file):
        """
        Simple test of a few 'epochs' of tagger training
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition")
        assert trainer.args['model_type'] == 'transition'

    def test_train_transition_dims(self, tmp_path, wordvec_pretrain_file):
        """
        Test training with different sizes for the transition embedding and transition LSTM
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition",
                               extra_args=['--transition_embedding_dim', '15', '--transition_hidden_dim', '25'])
        assert trainer.model.transition_start.shape == (15,)
        assert trainer.model.transition_h0.shape[-1] == 25

    def test_train_positions(self, tmp_path, wordvec_pretrain_file):
        """
        Test training with the distance and stack position embeddings, then reloading the model
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition",
                               extra_args=['--transition_distance', '--transition_stack_position', '--transition_position_dim', '12'])
        assert trainer.model.use_distance
        assert trainer.model.use_stack_position
        assert trainer.model.distance_embedding.weight.shape[1] == 12
        assert trainer.model.stack_position_embedding.weight.shape[1] == 12

    def test_train_arc_attention(self, tmp_path, wordvec_pretrain_file):
        """
        Test training with the attention over the arcs already built, then reloading the model
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition",
                               extra_args=['--transition_arc_attention', '--transition_arc_attention_dim', '16', '--transition_arc_attention_heads', '2'])
        assert trainer.model.use_arc_attention
        assert trainer.model.arc_start.shape == (trainer.model.merge_hidden_dim,)

    def test_train_arc_attention_layers(self, tmp_path, wordvec_pretrain_file):
        """
        Test training with two layers of attention over the arcs, storing the last layer's output
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition",
                               extra_args=['--transition_arc_attention', '--transition_arc_attention_dim', '16', '--transition_arc_attention_heads', '2',
                                           '--transition_arc_attention_layers', '2', '--transition_arc_attention_store', 'output',
                                           '--transition_arc_attention_mlp', '--transition_arc_attention_mlp_dim', '24'])
        assert len(trainer.model.arc_attention_layers) == 2
        assert all(layer.mlp_dim == 24 for layer in trainer.model.arc_attention_layers)
        assert trainer.model.arc_attention_layers[0].mlp_input.weight.shape == (24, trainer.model.merge_hidden_dim)
        assert trainer.model.arc_attention_store == 'output'

    def test_train_lookahead(self, tmp_path, wordvec_pretrain_file):
        """
        Test training with the next word in the buffer as a feature, then reloading the model
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition",
                               extra_args=['--transition_lookahead'])
        assert trainer.model.lookahead
        assert trainer.model.buffer_end.shape == (trainer.args['hidden_dim'] * 2,)

    def test_train_soft_skip(self, tmp_path, wordvec_pretrain_file):
        """
        Test training with soft skips in the transition and stack LSTMs, then reloading the model
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition",
                               extra_args=['--transition_lstm_skip', '4', '--transition_stack_skip', '3', '--transition_skip_dim', '8'])
        assert trainer.model.transition_skip.num_slots == 4
        assert trainer.model.partial_tree_skip.num_slots == 3
        assert trainer.model.partial_tree_skip.key.weight.shape == (8, trainer.args['hidden_dim'])

    def test_train_bilstm_merge(self, tmp_path, wordvec_pretrain_file):
        """
        Test training with the bilstm merge method
        """
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition", extra_args=['--transition_subtree_combination', 'BILSTM'])

    def test_train_lstm_merge(self, tmp_path, wordvec_pretrain_file):
        """
        Test training with the lstm merge method
        """
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type="transition", extra_args=['--transition_subtree_combination', 'LSTM'])

