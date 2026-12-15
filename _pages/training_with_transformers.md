---
layout: page
title: Training with Transformer Embeddings
keywords: stanza, model training, bert, transformer, peft
permalink: '/training_with_transformers.html'
nav_order: 1.5
parent: Training
---

## Overview

In addition to the word vector and charlm embeddings described in [Model Training and Evaluation](training_and_evaluation.md), the POS/morphological features tagger, dependency parser, NER tagger, constituency parser, and sentiment classifier can all be trained using contextual embeddings from a transformer model.

Stanza's pretrained models each use a transformer we have found to work best for that language and task. However, you are not limited to those choices — any transformer model on [Hugging Face](https://huggingface.co/models) can be used when retraining a model, whether that's a different existing model or one you have finetuned yourself.

The coreference model also uses a transformer, but it is configured through a `.toml` file of experiments rather than the flags on this page. See [Adding a new Coref model](new_language_coref.md) for details.

## Using the Default Transformer: `--use_bert`

Each of the following training scripts accepts a `--use_bert` flag:

```bash
python -m stanza.utils.training.run_pos ${corpus} --use_bert
python -m stanza.utils.training.run_depparse ${corpus} --use_bert
python -m stanza.utils.training.run_ner ${corpus} --use_bert
python -m stanza.utils.training.run_constituency ${corpus} --use_bert
python -m stanza.utils.training.run_sentiment ${corpus} --use_bert
```

Adding `--use_bert` will train the model using the transformer we currently consider the best choice for that language, based on our own internal benchmarking. This is the same transformer used by the corresponding pretrained model we distribute for that language, if one exists.

If there is no default transformer for the language, the model is trained without one. In that case, use `--bert_model` (below) to name one.

{% include alerts.html %}
{{ note }}
{{ "For the sentiment classifier, `--use_bert` also turns off the charlm. Add `--use_charlm` to train with both." | markdownify }}
{{ end }}

## Choosing a Specific Transformer: `--bert_model`

If you want to use a different transformer than our current default — for example, a newer model, a domain-specific model, or one you have finetuned yourself — you can specify it directly with `--bert_model`:

```bash
python -m stanza.utils.training.run_pos ${corpus} --bert_model ${transformer_name}
```

`${transformer_name}` can be any model identifier recognized by Hugging Face's `transformers` library (i.e., anything you could pass to `AutoModel.from_pretrained`). This includes models hosted on the Hugging Face Hub as well as models saved locally on disk.

`--bert_model` implies `--use_bert`, so there is no need to specify both flags together.

{% include alerts.html %}
{{ note }}
{{ "Not all transformer architectures behave identically, and some may require more GPU memory or different batch sizes than our defaults. You may need to adjust `--batch_size` or other training arguments accordingly." | markdownify }}
{{ end }}

### Finding the Current Default for a Language

The transformer used by `--use_bert` for each language is defined in [`stanza/resources/default_packages.py`](https://github.com/stanfordnlp/stanza/blob/main/stanza/resources/default_packages.py):

- `TRANSFORMERS` is a map from language code to the transformer we currently select for that language. Each entry also includes a comment explaining the reasoning behind that choice (e.g., benchmark results, coverage, size tradeoffs), so it's a good place to check before deciding whether to override it with `--bert_model`.
- `TRANSFORMER_NICKNAMES` provides short, easier-to-type aliases for some of the longer Hugging Face model names used in `TRANSFORMERS`. These nicknames also appear in model file names and package names, such as `combined_electra-large`.
- `TRANSFORMER_LAYERS` sets the number of transformer hidden layers used by the constituency parser for some languages when `--use_bert` is given. An explicit `--bert_hidden_layers` takes precedence.

If you want to try one of our existing choices for a *different* language than its default, or want to see the full name behind a nickname, these maps are the place to look.

### Other Embedding Options

These flags are passed through the `run_${module}` scripts to the model's own argument parser:

| Flag                     | Modules     | Description                                                     |
|--------------------------|-------------|-----------------------------------------------------------------|
| `--bert_hidden_layers N` | all five    | Number of transformer hidden layers used to build the embedding. The default differs by module. |
| `--no_bert_model`        | all five    | Train without a transformer.                                    |

## Finetuning the Transformer

By default, the transformer is used as a fixed feature extractor: its weights are not updated during training. There are two ways to update it along with the rest of the model.

### Full Finetuning: `--bert_finetune`

`--bert_finetune` updates all of the transformer's weights during training. The finetuned transformer weights are saved in the model file, so these files are much larger than models trained without finetuning.

```bash
python -m stanza.utils.training.run_depparse ${corpus} --use_bert --bert_finetune
```

The transformer's learning rate and schedule can be adjusted with the following flags:

| Flag                           | Modules                          | Description                                                        |
|--------------------------------|----------------------------------|--------------------------------------------------------------------|
| `--bert_finetune`              | all five                         | Finetune the transformer along with the rest of the model.         |
| `--bert_learning_rate X`       | all five                         | Scale the learning rate for the transformer by X.                  |
| `--bert_weight_decay X`        | depparse, constituency, sentiment | Weight decay for the transformer parameters.                      |
| `--bert_finetune_layers N`     | depparse, constituency           | Only finetune this many layers of the transformer.                 |
| `--second_bert_learning_rate X`| depparse, NER                    | Learning rate scale for the transformer in the second training stage. |
| `--bert_start_finetuning N`    | depparse                         | Step at which to start finetuning the transformer.                 |
| `--bert_warmup_steps N`        | depparse                         | Number of steps of linear warmup once finetuning starts.           |
| `--stage1_bert_finetune`       | constituency                     | Finetune the transformer during the first (AdaDelta) training stage. |
| `--stage1_bert_learning_rate X`| constituency                     | Learning rate scale for the transformer in the first training stage. |
| `--bert_finetune_begin_epoch N`, `--bert_finetune_end_epoch N` | constituency | Limit finetuning to a range of epochs.             |

The constituency parser trains in multiple stages by default. `--stage1_bert_finetune` controls whether the transformer is updated in the first stage, and `--bert_finetune` controls the later stages.

### PEFT Finetuning: `--use_peft`

Stanza also integrates with [PEFT](https://github.com/huggingface/peft) (Parameter-Efficient Fine-Tuning). With `--use_peft`, Stanza trains LoRA adapter weights for the transformer rather than updating every weight. Only the adapter weights are saved in the model file, so it stays much smaller than a fully finetuned model. This is available for the same set of modules: POS, depparse, NER, constituency, and sentiment.

```bash
python -m stanza.utils.training.run_sentiment ${corpus} --use_bert --use_peft
```

For POS, depparse, NER, and sentiment, `--use_peft` also turns on `--bert_finetune`. For the constituency parser, `--bert_finetune` and `--stage1_bert_finetune` control which training stages update the adapter, as described above.

In our own experiments, PEFT finetuning has mainly been beneficial for the **constituency parser** and the **sentiment classifier**. For POS, depparse, and NER, we have not observed a consistent improvement from enabling PEFT, so it's worth treating it as experimental for those modules and comparing against a non-PEFT baseline on your own data before relying on it.

The PEFT flags are defined in [`stanza/models/common/peft_config.py`](https://github.com/stanfordnlp/stanza/blob/main/stanza/models/common/peft_config.py) and are shared by all five modules:

| Flag                       | Default                                       | Description                                          |
|----------------------------|-----------------------------------------------|------------------------------------------------------|
| `--use_peft`               | off                                           | Finetune the transformer with LoRA adapters.         |
| `--lora_rank N`            | 64                                            | Rank of the LoRA approximation.                      |
| `--lora_alpha N`           | 128                                           | LoRA alpha.                                          |
| `--lora_dropout X`         | 0.1                                           | Dropout for the LoRA layers.                         |
| `--lora_target_modules L`  | `query,value,output.dense,intermediate.dense` | Comma-separated list of modules to adapt.            |
| `--lora_modules_to_save L` | (none)                                        | Comma-separated list of modules to fully train and save. |

The defaults in that file can also be overridden for a particular transformer. For example, a model whose layers are not named `query`, `value`, and so on needs its own entry in `TRANSFORMER_LORA_TARGETS`.

## Using the Trained Model

By default, the saved model's file name includes the transformer's nickname from `TRANSFORMER_NICKNAMES`, or `transformer` if it has none. For example, an English EWT tagger trained with `--use_bert` is saved as `en_ewt_electra-large_tagger.pt`. Use `--save_name` to choose a different name.

To use the model, pass it to the `Pipeline` with the usual `{processor}_model_path` option:

```python
import stanza
nlp = stanza.Pipeline("en", processors="tokenize,pos", pos_model_path="saved_models/pos/en_ewt_electra-large_tagger.pt")
```

The model file records which transformer it was trained with. The transformer itself is not part of the Stanza model download: the `Pipeline` loads it through Hugging Face when the model is loaded, downloading it to the Hugging Face cache if needed. When the `Pipeline` is built with `download_method=None` (see [Download Models](download_models.md)), the transformer is only loaded from files already in that cache.

## Results

Results with transformer models coming soon.
