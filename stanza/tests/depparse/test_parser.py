"""
Run the tagger for a couple iterations on some fake data

Uses a couple sentences of UD_English-EWT as training/dev data
"""

import os
import pytest

import torch

from stanza.models import parser
from stanza.models.common import pretrain
from stanza.models.depparse.data import DataLoader
from stanza.models.depparse.trainer import Trainer
from stanza.tests import TEST_WORKING_DIR
from stanza.tests.depparse.parser_training import run_training
from stanza.utils.conll import CoNLL

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

TRAIN_DATA = """
# sent_id = weblog-juancole.com_juancole_20051126063000_ENG_20051126_063000-0003
# text = DPA: Iraqi authorities announced that they had busted up 3 terrorist cells operating in Baghdad.
1	DPA	DPA	PROPN	NNP	Number=Sing	0	root	0:root	SpaceAfter=No
2	:	:	PUNCT	:	_	1	punct	1:punct	_
3	Iraqi	Iraqi	ADJ	JJ	Degree=Pos	4	amod	4:amod	_
4	authorities	authority	NOUN	NNS	Number=Plur	5	nsubj	5:nsubj	_
5	announced	announce	VERB	VBD	Mood=Ind|Number=Plur|Person=3|Tense=Past|VerbForm=Fin	1	parataxis	1:parataxis	_
6	that	that	SCONJ	IN	_	9	mark	9:mark	_
7	they	they	PRON	PRP	Case=Nom|Number=Plur|Person=3|PronType=Prs	9	nsubj	9:nsubj	_
8	had	have	AUX	VBD	Mood=Ind|Number=Plur|Person=3|Tense=Past|VerbForm=Fin	9	aux	9:aux	_
9	busted	bust	VERB	VBN	Tense=Past|VerbForm=Part	5	ccomp	5:ccomp	_
10	up	up	ADP	RP	_	9	compound:prt	9:compound:prt	_
11	3	3	NUM	CD	NumForm=Digit|NumType=Card	13	nummod	13:nummod	_
12	terrorist	terrorist	ADJ	JJ	Degree=Pos	13	amod	13:amod	_
13	cells	cell	NOUN	NNS	Number=Plur	9	obj	9:obj	_
14	operating	operate	VERB	VBG	VerbForm=Ger	13	acl	13:acl	_
15	in	in	ADP	IN	_	16	case	16:case	_
16	Baghdad	Baghdad	PROPN	NNP	Number=Sing	14	obl	14:obl:in	SpaceAfter=No
17	.	.	PUNCT	.	_	1	punct	1:punct	_

# sent_id = weblog-juancole.com_juancole_20051126063000_ENG_20051126_063000-0004
# text = Two of them were being run by 2 officials of the Ministry of the Interior!
1	Two	two	NUM	CD	NumForm=Word|NumType=Card	6	nsubj:pass	6:nsubj:pass	_
2	of	of	ADP	IN	_	3	case	3:case	_
3	them	they	PRON	PRP	Case=Acc|Number=Plur|Person=3|PronType=Prs	1	nmod	1:nmod:of	_
4	were	be	AUX	VBD	Mood=Ind|Number=Plur|Person=3|Tense=Past|VerbForm=Fin	6	aux	6:aux	_
5	being	be	AUX	VBG	VerbForm=Ger	6	aux:pass	6:aux:pass	_
6	run	run	VERB	VBN	Tense=Past|VerbForm=Part|Voice=Pass	0	root	0:root	_
7	by	by	ADP	IN	_	9	case	9:case	_
8	2	2	NUM	CD	NumForm=Digit|NumType=Card	9	nummod	9:nummod	_
9	officials	official	NOUN	NNS	Number=Plur	6	obl	6:obl:by	_
10	of	of	ADP	IN	_	12	case	12:case	_
11	the	the	DET	DT	Definite=Def|PronType=Art	12	det	12:det	_
12	Ministry	Ministry	PROPN	NNP	Number=Sing	9	nmod	9:nmod:of	_
13	of	of	ADP	IN	_	15	case	15:case	_
14	the	the	DET	DT	Definite=Def|PronType=Art	15	det	15:det	_
15	Interior	Interior	PROPN	NNP	Number=Sing	12	nmod	12:nmod:of	SpaceAfter=No
16	!	!	PUNCT	.	_	6	punct	6:punct	_

""".lstrip()


DEV_DATA = """
1	From	from	ADP	IN	_	3	case	3:case	_
2	the	the	DET	DT	Definite=Def|PronType=Art	3	det	3:det	_
3	AP	AP	PROPN	NNP	Number=Sing	4	obl	4:obl:from	_
4	comes	come	VERB	VBZ	Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin	0	root	0:root	_
5	this	this	DET	DT	Number=Sing|PronType=Dem	6	det	6:det	_
6	story	story	NOUN	NN	Number=Sing	4	nsubj	4:nsubj	_
7	:	:	PUNCT	:	_	4	punct	4:punct	_

""".lstrip()



class TestParser:
    @pytest.fixture(scope="class")
    def wordvec_pretrain_file(self):
        return f'{TEST_WORKING_DIR}/in/tiny_emb.pt'

    def test_train(self, tmp_path, wordvec_pretrain_file):
        """
        Simple test of a few 'epochs' of tagger training
        """
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA)

    def test_ufeats_embedding(self, tmp_path, wordvec_pretrain_file):
        """
        Check that a new model uses the ufeats embedding, and a model without ufeats_embedding_fixed does not
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA)
        assert trainer.args['ufeats_embedding_fixed']

        pt = pretrain.Pretrain(wordvec_pretrain_file)
        doc = CoNLL.conll2doc(input_str=TRAIN_DATA)
        batch = DataLoader(doc, 5000, trainer.args, pt, vocab=trainer.vocab, evaluation=True)[0]

        def ufeats_grad():
            trainer.update(batch)
            return sum(emb.weight.grad.abs().sum().item() for emb in trainer.model.ufeats_emb if emb.weight.grad is not None)

        assert ufeats_grad() > 0.0
        trainer.model.args['ufeats_embedding_fixed'] = False
        assert ufeats_grad() == 0.0

    def test_arc_embedding(self, tmp_path, wordvec_pretrain_file):
        """
        Simple test w/ and w/o arc embedding
        """
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=['--use_arc_embedding'])

    def test_no_arc_embedding(self, tmp_path, wordvec_pretrain_file):
        """
        Simple test w/ and w/o arc embedding
        """
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=['--no_use_arc_embedding'])

    def test_zipfile_train(self, tmp_path, wordvec_pretrain_file):
        """
        Simple test of a few 'epochs' of tagger training with a zipfile
        """
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, zip_train_data=True)

    def test_with_bert_nlayers(self, tmp_path, wordvec_pretrain_file):
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=['--bert_model', 'hf-internal-testing/tiny-bert', '--bert_hidden_layers', '2'])

    @pytest.mark.parametrize("model_type", ["graph", "transition"])
    @pytest.mark.parametrize("bert_pooling", ["max", "attn", "lstm"])
    def test_with_bert_pooling(self, tmp_path, wordvec_pretrain_file, model_type, bert_pooling):
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type=model_type,
                               extra_args=['--bert_model', 'hf-internal-testing/tiny-bert', '--bert_hidden_layers', '2', '--bert_pooling', bert_pooling])
        assert trainer.args['bert_pooling'] == bert_pooling
        assert trainer.model.bert_pooling.method == bert_pooling

    @pytest.mark.parametrize("model_type", ["graph", "transition"])
    def test_bert_pooling_reload(self, tmp_path, wordvec_pretrain_file, model_type):
        """
        The learned pooling trains, and a different --bert_pooling does not override it when loading
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, model_type=model_type,
                               extra_args=['--bert_model', 'hf-internal-testing/tiny-bert', '--bert_hidden_layers', '2', '--bert_pooling', 'attn'])
        # the query starts at 0
        assert torch.any(trainer.model.bert_pooling.query != 0)

        save_file = str(tmp_path / "test_parser.pt")
        pt = pretrain.Pretrain(wordvec_pretrain_file)
        reloaded = Trainer.load(filename=save_file, pretrain=pt, args={'bert_pooling': 'lstm'})
        assert reloaded.args['bert_pooling'] == 'attn'
        assert reloaded.model.bert_pooling.method == 'attn'
        assert torch.any(reloaded.model.bert_pooling.query != 0)

    def test_save_name_pool(self):
        args = parser.parse_args(['--save_name', '{shorthand}_{pool}_parser.pt', '--shorthand', 'en_test', '--bert_pooling', 'max'])
        assert parser.model_file_name(args).endswith('en_test_max_parser.pt')

    def test_with_bert_finetuning(self, tmp_path, wordvec_pretrain_file):
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=['--bert_model', 'hf-internal-testing/tiny-bert', '--bert_finetune', '--bert_hidden_layers', '2'])
        assert 'bert_optimizer' in trainer.optimizer.keys()
        assert 'bert_optimizer_scheduler' in trainer.scheduler.keys()

    def test_with_bert_finetuning_resaved(self, tmp_path, wordvec_pretrain_file):
        """
        Check that if we save, then load, then save a model with a finetuned bert, that bert isn't lost
        """
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=['--bert_model', 'hf-internal-testing/tiny-bert', '--bert_finetune', '--bert_hidden_layers', '2'])
        assert 'bert_optimizer' in trainer.optimizer.keys()
        assert 'bert_optimizer_scheduler' in trainer.scheduler.keys()

        save_name = trainer.args['save_name']
        filename = tmp_path / save_name
        assert os.path.exists(filename)
        checkpoint = torch.load(filename, lambda storage, loc: storage, weights_only=True)
        assert any(x.startswith("bert_model") for x in checkpoint['model'].keys())

        # Test loading the saved model, saving it, and still having bert in it
        # even if we have set bert_finetune to False for this incarnation
        pt = pretrain.Pretrain(wordvec_pretrain_file)
        args = {"bert_finetune": False}
        saved_model = Trainer.load(filename=filename, pretrain=pt, args=args)

        saved_model.save(filename)

        # This is the part that would fail if the force_bert_saved option did not exist
        checkpoint = torch.load(filename, lambda storage, loc: storage, weights_only=True)
        assert any(x.startswith("bert_model") for x in checkpoint['model'].keys())

    def test_with_peft(self, tmp_path, wordvec_pretrain_file):
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=['--bert_model', 'hf-internal-testing/tiny-bert', '--bert_finetune', '--bert_hidden_layers', '2', '--use_peft'])
        assert 'bert_optimizer' in trainer.optimizer.keys()
        assert 'bert_optimizer_scheduler' in trainer.scheduler.keys()

    @pytest.mark.parametrize("model_type", ["graph", "transition"])
    @pytest.mark.parametrize("frozen_stage", ["first", "second"])
    def test_peft_zero_learning_rate(self, tmp_path, wordvec_pretrain_file, monkeypatch, model_type, frozen_stage):
        """
        With --use_peft and a transformer learning rate of 0, no training step changes the transformer

        That covers the LoRA weights as well as the base model, and
        includes weight decay, which is set here to make sure it
        is not applied.  The first stage case uses --bert_learning_rate 0,
        and the second stage case uses --second_bert_learning_rate 0
        after finetuning in the first stage.  In the second case, the
        first stage is checked to change the LoRA weights, so that the
        test can tell when the weights move at all.
        """
        def bert_weights(model):
            return {name: param.detach().clone() for name, param in model.named_parameters() if name.startswith("bert_model.")}

        updates = []
        original_update = Trainer.update
        def update(self, batch, eval=False):
            if eval:
                return original_update(self, batch, eval)
            before = bert_weights(self.model)
            result = original_update(self, batch, eval)
            after = bert_weights(self.model)
            changed = [name for name in before if not torch.equal(before[name], after[name])]
            updates.append({'second_stage': self.args.get('second_stage', False),
                            'step': self.global_step,
                            'changed': changed,
                            'bert_finetuning': self.model.bert_finetuning,
                            'optimizers': sorted(self.optimizer.keys())})
            return result
        monkeypatch.setattr(Trainer, "update", update)

        extra_args = ['--bert_model', 'hf-internal-testing/tiny-bert', '--bert_finetune', '--bert_hidden_layers', '2', '--use_peft',
                      '--bert_weight_decay', '0.1']
        if frozen_stage == "first":
            extra_args.extend(['--bert_learning_rate', '0.0', '--no_second_optim'])
        else:
            # the scheduler counts steps at each dev eval, so start the finetuning
            # right away to have it unfrozen before the switch at step 12
            extra_args.extend(['--second_optim', 'adam', '--second_optim_start_step', '12', '--second_bert_learning_rate', '0.0',
                               '--bert_start_finetuning', '0'])
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=extra_args, model_type=model_type)

        frozen = [x for x in updates if x['second_stage'] == (frozen_stage == "second")]
        assert len(frozen) > 0
        for x in frozen:
            assert x['changed'] == [], "Step %d changed %s" % (x['step'], x['changed'])
            assert not x['bert_finetuning']
            assert 'bert_optimizer' not in x['optimizers']

        if frozen_stage == "second":
            first_stage = [x for x in updates if not x['second_stage']]
            assert any(any("lora_" in name for name in x['changed']) for x in first_stage)

    def test_single_optimizer_checkpoint(self, tmp_path, wordvec_pretrain_file):
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=['--optim', 'adam'])

        save_dir = trainer.args['save_dir']
        save_name = trainer.args['save_name']
        checkpoint_name = trainer.args["checkpoint_save_name"]

        assert os.path.exists(os.path.join(save_dir, save_name))
        assert checkpoint_name is not None
        assert os.path.exists(checkpoint_name)

        assert len(trainer.optimizer) == 1
        for opt in trainer.optimizer.values():
            assert isinstance(opt, torch.optim.Adam)

        pt = pretrain.Pretrain(wordvec_pretrain_file)
        checkpoint = Trainer.load(filename=checkpoint_name, args=trainer.args, pretrain=pt)
        assert checkpoint.optimizer is not None
        assert len(checkpoint.optimizer) == 1
        for opt in checkpoint.optimizer.values():
            assert isinstance(opt, torch.optim.Adam)

    def test_two_optimizers_checkpoint(self, tmp_path, wordvec_pretrain_file):
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=['--optim', 'adam', '--second_optim', 'sgd', '--second_optim_start_step', '12'])

        save_dir = trainer.args['save_dir']
        save_name = trainer.args['save_name']
        checkpoint_name = trainer.args["checkpoint_save_name"]

        assert os.path.exists(os.path.join(save_dir, save_name))
        assert checkpoint_name is not None
        assert os.path.exists(checkpoint_name)

        assert len(trainer.optimizer) == 1
        for opt in trainer.optimizer.values():
            assert isinstance(opt, torch.optim.SGD)

        pt = pretrain.Pretrain(wordvec_pretrain_file)
        checkpoint = Trainer.load(filename=checkpoint_name, args=trainer.args, pretrain=pt)
        assert checkpoint.optimizer is not None
        assert len(checkpoint.optimizer) == 1
        for opt in trainer.optimizer.values():
            assert isinstance(opt, torch.optim.SGD)

    def test_second_stage_checkpoint_restart(self, tmp_path, wordvec_pretrain_file, caplog):
        """
        Restarting from a checkpoint saved in the second stage stays in the second stage
        """
        extra_args = ['--optim', 'adam', '--second_optim', 'sgd', '--second_optim_start_step', '12']
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=extra_args)
        assert "Switching to second optimizer" in caplog.text

        caplog.clear()
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, extra_args=extra_args + ['--max_steps', '24'])
        assert "Continuing from checkpoint" in caplog.text
        assert "Switching to second optimizer" not in caplog.text
        assert trainer.global_step == 24
        assert len(trainer.optimizer) == 1
        for opt in trainer.optimizer.values():
            assert isinstance(opt, torch.optim.SGD)

    def test_midpoint(self, tmp_path, wordvec_pretrain_file, caplog):
        """
        --save_midpoint saves the model at the switch, and --start_from_midpoint trains only the second stage from it
        """
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA,
                     extra_args=['--optim', 'adam', '--second_optim', 'sgd', '--second_optim_start_step', '12', '--save_midpoint'])
        midpoint_file = tmp_path / "test_parser_midpoint.pt"
        assert os.path.exists(midpoint_file)
        midpoint = torch.load(midpoint_file, lambda storage, loc: storage, weights_only=True)
        assert midpoint['global_step'] == 12
        assert midpoint['last_best_step'] == 12
        assert midpoint['config']['second_stage']
        assert 'optimizer_state_dict' not in midpoint

        # a different second optimizer than the one used for the midpoint
        caplog.clear()
        trainer = run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, save_name="test_parser_second.pt",
                               extra_args=['--optim', 'adam', '--second_optim', 'adamw', '--start_from_midpoint', str(midpoint_file)])
        assert "Starting the second stage from" in caplog.text
        assert "Switching to second optimizer" not in caplog.text
        # training picks up after the step of the midpoint
        assert "Finished STEP 3/" not in caplog.text
        assert "Finished STEP 15/" in caplog.text
        assert trainer.global_step == 18
        assert len(trainer.optimizer) == 1
        for opt in trainer.optimizer.values():
            assert isinstance(opt, torch.optim.AdamW)

        # with no dev eval in the second stage, the midpoint is the saved model
        # (run_training checks that the model file exists)
        run_training(tmp_path, wordvec_pretrain_file, TRAIN_DATA, DEV_DATA, save_name="test_parser_short.pt",
                     extra_args=['--optim', 'adam', '--second_optim', 'adamw', '--start_from_midpoint', str(midpoint_file), '--max_steps', '14'])



@pytest.mark.parametrize("extra_args, expected", [
    ([], ""),
    (["--transition_arc_attention"], "arcL1I"),
    (["--transition_arc_attention", "--transition_arc_attention_store", "output"], "arcL1O"),
    (["--transition_arc_attention", "--transition_arc_attention_layers", "2", "--transition_arc_attention_store", "output"], "arcL2O"),
    (["--transition_arc_attention", "--transition_arc_attention_store", "output", "--transition_arc_attention_mlp"], "arcL1OMLP"),
    (["--transition_arc_attention", "--transition_arc_attention_mlp", "--transition_arc_attention_mlp_dim", "256"], "arcL1IM256"),
    # the MLP size alone doesn't turn on the MLP
    (["--transition_arc_attention", "--transition_arc_attention_mlp_dim", "256"], "arcL1I"),
    # nor do the other options turn on the attention
    (["--transition_arc_attention_layers", "2", "--transition_arc_attention_mlp"], ""),
])
def test_arc_attention_name(extra_args, expected):
    """
    {arc} in --save_name describes the arc attention options
    """
    args = parser.parse_args(["--shorthand", "en_test", "--save_name", "{shorthand}_{arc}_parser.pt", "--save_dir", "saved"] + extra_args)
    assert parser.arc_attention_name(args) == expected
    model_file = parser.model_file_name(args)
    if expected:
        assert model_file == os.path.join("saved", "en_test_%s_parser.pt" % expected)
    else:
        # the empty field leaves no doubled _
        assert model_file == os.path.join("saved", "en_test_parser.pt")
