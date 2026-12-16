---
layout: page
title: Self-training the Constituency Parser
keywords: constituency, stanza, model training, silver trees, self-training
permalink: '/constituency_silver.html'
nav_order: 7.5
parent: Training
---

## Overview

Adding a large set of automatically parsed "silver" trees to the training data can improve the constituency parser significantly, especially for smaller treebanks.

The theory is that two different parsers will make different errors, so in cases where they agree on a tree, that tree is more likely to be correct than if they disagree.  We train an ensemble of top-down parsers and an ensemble of in-order parsers on the gold treebank, use both ensembles to parse a large amount of raw text (usually Wikipedia), and keep the trees where the two ensembles agree.  A sample of those trees is then used as additional training data for a new parser.

For both Italian (VIT) and Vietnamese, where a gold treebank of about 8000 training trees gives a parser with F1 in the low 80s, adding a silver dataset improved F1 by about 1.  For English, the gain on the Penn Treebank is smaller but still measurable.  Details and results for seven languages are in [High-Accuracy Transition-Based Constituency Parsing](https://aclanthology.org/2025.iwpt-1.4/) (Bauer and Manning, IWPT 2025).

The steps are:

1. Train two ensembles of parsers on the gold treebank
2. Download and extract Wikipedia
3. Tokenize the extracted text
4. Choose the sentences to parse
5. Parse with both ensembles and find the trees they agree on
6. Choose the trees to keep
7. Train a new parser with the silver trees

The examples below use the Italian VIT treebank, `it_vit`.  Replace the dataset name, language, and file names as appropriate.

## Train two ensembles

Train five in-order parsers and five top-down parsers on the gold data, using the best settings you have for that dataset (usually with a transformer, see [Training with Transformer Embeddings](training_with_transformers.md)).  The models in each ensemble should be slightly different from each other, which is most easily done by giving each one a different `--seed`:

```bash
for seed in 1000 1001 1002 1003 1004; do
    python3 -m stanza.utils.training.run_constituency it_vit --use_bert --seed $seed \
        --save_name it_vit_electra_${seed}_in_constituency.pt
    python3 -m stanza.utils.training.run_constituency it_vit --use_bert --seed $seed \
        --transition_scheme TOP_DOWN --save_name it_vit_electra_${seed}_top_constituency.pt
done
```

Each of these is a full training run, so in practice you will want to run them in parallel on separate GPUs rather than in a loop.

`IN_ORDER` is the default `--transition_scheme`.  Other ways to vary the models within an ensemble include using a different number of transformer layers with `--bert_hidden_layers N`.  `--reversed`, which parses the sentence backwards, is another option for building a second, different ensemble.

## Download and extract Wikipedia

Although there are many possible data sources, Wikipedia generally has good text and is easy to extract.

[Wikipedia dumps](https://dumps.wikimedia.org/backup-index-bydb.html) are listed by language code.  Download the `<lang>wiki-<date>-pages-articles.xml.bz2` file for your language, then use [Prof. Attardi's wikiextractor](https://github.com/attardi/wikiextractor) to extract the text:

```bash
pip install wikiextractor
python3 -m wikiextractor.WikiExtractor itwiki-<date>-pages-articles.xml.bz2 -o itwiki --processes 8
```

This produces a series of subdirectories `AA`, `AB`, and so on, each containing files `wiki_00`, `wiki_01`, and so on.  Use the default `<doc>` output format, not `--json`, as the tokenization script below reads the `<doc>` markers.

Other text sources can be used as well.  The tokenization script expects wikiextractor's format, but you can also skip that step and produce a file of tokenized sentences yourself, one sentence per line with the words separated by spaces.

## Tokenize the extracted text

`tokenize_wiki` uses Stanza's tokenizer for the language to turn the extracted text into one sentence per line, with the words separated by spaces.  It is easiest to run it once for each wikiextractor subdirectory, which also makes it easy to run the subdirectories in parallel:

```bash
for i in itwiki/*; do
    sub=$(basename $i)
    python3 -m stanza.utils.datasets.constituency.tokenize_wiki --lang it \
        --input_dir $i --output_file it_wiki_tokenized_$sub.txt
done
```

`--input_dir` searches the directory recursively for files whose names start with `wiki_`.  Use `--input_file` instead to tokenize a single file, which can be any file in wikiextractor's `<doc>` format.  If the subdirectories are an inconvenient size, you can `cat` the extracted files together and `split` them into chunks with whatever number of lines you like.

The script skips the first line of each document, which is usually the title, and skips documents with two or fewer paragraphs, which are mostly lists of links.  It then filters out sentences which are likely to be noise:

- sentences shorter than `--min_len` (default 5) or longer than `--max_len` (default 100) words
- sentences containing `|`, `_`, `<`, `>`, `[`, `]`, or an em dash, which usually come from markup or lists
- sentences with very long words, or with long runs of Chinese or Japanese characters in another language's Wikipedia

Spaces inside words, such as in Vietnamese, are written as `_`.  The parser turns these back into spaces when it reads the file.

Other useful options:

- `--tokenizer_model` uses a tokenizer model of your own instead of Stanza's default.  Add `--download_method None` if the pipeline should not try to download anything.
- `--bert_tokenizer` takes the name of a transformer and drops sentences which are too long for that transformer.

## Choose the sentences to parse

Wikipedia generally has far more sentences than you need, and parsing them is the expensive step, as each sentence is parsed by both ensembles.  So rather than parsing everything, take a random sample.

How large a sample to take depends on how many silver trees you want at the end.  Only some of the parsed sentences become silver trees: the two ensembles have to agree, and the trees which every model agrees on are discarded (see below).  In our experiments, the share of trees with full agreement ranged from about a fifth for Chinese to about two thirds for English.  Plan on parsing several times as many sentences as the number of silver trees you want.

Wikipedia also repeats many short sentences, such as boilerplate introductions, so remove duplicates first.  Then split the sample into chunks, so that each parsing job is reasonably short and the jobs can run in parallel:

```bash
cat it_wiki_tokenized_*.txt | sort -u | shuf | head -n $NUM_SENTENCES > it_wiki_sample.txt
split --additional-suffix=.txt -l 100000 it_wiki_sample.txt it_wiki_sample_
```

## Parse with both ensembles

`build_silver_dataset` loads both ensembles, parses a file of tokenized sentences, and writes out the trees the two ensembles agree on:

```bash
for i in it_wiki_sample_*.txt; do
    python3 -m stanza.utils.datasets.constituency.build_silver_dataset --lang it \
        --tokenized_file $i --output_file ${i%.txt}.trees \
        --e1 saved_models/constituency/it_vit_electra_100?_in_constituency.pt \
        --e2 saved_models/constituency/it_vit_electra_100?_top_constituency.pt
done
```

As with training, you will probably want to run each chunk as a separate job.

For each block of 1000 sentences, the script does the following:

- Parses the sentences with each ensemble.  An ensemble sums the scores of its models at each transition, so each ensemble produces a single tree per sentence.
- Keeps the sentences where the two ensembles produce exactly the same tree.
- Parses those sentences again with each of the ten models individually, and counts how many of them produce that same tree.

Each line of the output file is a JSON object with the tree and that count, such as `{"tree": "(ROOT ...)", "count": 7}`.

Some details:

- All of the models are loaded at once, so this needs a GPU with enough memory to hold them.
- The parser's input POS tags come from retagging the sentences with Stanza's default POS tagger for the language, as in training.  Use `--retag_package` or `--retag_model_path` to use a different tagger.
- If a job dies partway through, `--start_tree N` (and `--end_tree N`) restart it from a given sentence.  The output file is overwritten, so use a different `--output_file` for the restarted job.

An older way of doing the same thing is to combine each set of models into a single model file with `stanza/models/constituency/ensemble.py`, parse each chunk with each ensemble using `stanza.models.constituency_parser --mode parse_text`, and then find the matching trees with `stanza.utils.datasets.constituency.common_trees`.  This keeps the full parses from both ensembles, but does not record how many individual models agree.

## Choose the trees to keep

`extract_all_silver_dataset` sorts the trees from the `.trees` files into one file per agreement count:

```bash
python3 -m stanza.utils.datasets.constituency.extract_all_silver_dataset \
    --output_prefix it_silver_ --parsed_trees it_wiki_sample_*.trees
```

With five models in each ensemble, this produces `it_silver_0.mrg` through `it_silver_10.mrg`.  (`extract_silver_dataset` does the same for a single agreement count, using `--keep_score N`.)

Trees with a count of 10 are ones every individual model already parses the same way.  They are mostly easy for the parser and add little when used as training data, so we leave them out.  This is the setting used for the results in the paper: we kept every tree with a count of 0 through 9.  A more aggressive option is to also leave out the trees with a count of 9, as we did when building the Japanese silver dataset.  This keeps a higher share of difficult trees, but requires parsing more text to get the same number of trees.  The low-count files are too small to use by themselves, so in either case, combine several counts.

Combine the counts you want, remove duplicates, shuffle, and take a random sample:

```bash
cat it_silver_[0-9].mrg | sort -u | shuf | head -n 200000 > it_silver_200K.mrg
```

(`[0-9]` matches the single-digit counts, so this leaves out `it_silver_10.mrg`.)  We used 200,000 silver trees in the paper.  Earlier experiments used up to 1M.

## Train with the silver trees

Pass the silver file to the parser with `--silver_file`:

```bash
python3 -m stanza.utils.training.run_constituency it_vit --use_bert --silver_file it_silver_200K.mrg
```

Each training epoch consists of `--epoch_size` gold trees (default 5000) plus `--silver_epoch_size` silver trees (by default, the same as `--epoch_size`), so the parser sees gold and silver trees in equal numbers.  Both sets are cycled through separately, so every tree in each set is used before any is repeated.  Only the gold dev set is used for scoring and choosing the best model.

The silver trees are retagged with the same POS tagger as the gold trees.  Their constituent labels and transitions are checked against the gold training data, which should not be a problem for trees produced by parsers trained on that data.

The relevant flags are:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--silver_file` | -- | File of silver trees to add to the training data |
| `--silver_epoch_size N` | same as `--epoch_size` | Number of silver trees in each epoch |
| `--silver_remove_duplicates` | off | Remove duplicate trees from the silver file.  Not needed if duplicates were removed when building it |
| `--no_use_silver_words` | -- | By default, common words which appear only in the silver trees are added to the trained word embeddings.  This turns that off |
