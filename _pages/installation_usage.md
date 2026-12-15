---
layout: page
title: Installation
keywords: installation-download
permalink: '/installation_usage.html'
nav_order: 1
parent: Usage
---

To use Stanza for text analysis, a first step is to install the package and download the models for the languages you want to analyze. After the download is done, an NLP pipeline can be constructed, which can process input documents and create annotations.

On this page, we introduce the installation of Stanza. For an introduction on how to use the neural pipeline, please see [Getting Started](getting_started.md).  For more examples of the neural pipeline, please check out our [Tutorials](tutorials). For usage information of the Stanford CoreNLP Python interface, please refer to the [CoreNLP Client](corenlp_client) page.

## Installation

### pip

Stanza supports Python 3.6 or later. We recommend that you install Stanza via [pip](https://pip.pypa.io/en/stable/installing/), the Python package manager. To install, simply run:
```bash
pip install stanza
```
This should also help resolve all of the dependencies of Stanza, for instance [PyTorch](https://pytorch.org/) 1.3.0 or above.

If you currently have a previous version of `stanza` installed, use:
```bash
pip install stanza -U
```

### Anaconda

To install Stanza via Anaconda, use the following conda command:

```bash
conda install -c stanfordnlp stanza
```

Note that for now installing Stanza via Anaconda does not work for Python 3.8. For Python 3.8 please use pip installation.

### From Source

Alternatively, you can also install from source via Stanza's git
repository, which will give you more flexibility in developing on top
of Stanza. For this option, first install
[Cuda](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html)
(optional, but highly recommended), then install
[PyTorch](https://pytorch.org/), then run

```bash
git clone https://github.com/stanfordnlp/stanza.git
cd stanza
pip install -e .
```

### Transformer support

The `default` models only need the packages installed along with Stanza.  The transformer-based models need Hugging Face's [transformers](https://github.com/huggingface/transformers) library, and the ones finetuned with [PEFT](https://github.com/huggingface/peft) also need `peft`.  This covers the models in the `default_accurate` package, all of the [coreference](coref.md) models, and any model you train with a transformer.  Both libraries are installed by the `transformers` extra:

```bash
pip install "stanza[transformers]"
```

For a source install, use `pip install -e ".[transformers]"` instead.  If you installed Stanza with conda, or want to add these to an existing install, you can also install them directly with `pip install transformers peft`.  Hugging Face's `tokenizers` library is installed as a dependency of `transformers`.

{% include alerts.html %}
{{ note }}
{{ "The `stanza[tokenizers]` extra is unrelated to Hugging Face's `tokenizers` library.  It installs third-party word segmenters such as jieba, spaCy, and SudachiPy, which can be used as alternative tokenizers for some languages." | markdownify }}
{{ end }}

The transformer weights are not part of the Stanza model download.  They are downloaded from the Hugging Face Hub the first time a model that uses them is loaded, and stored in the Hugging Face cache rather than in `stanza_resources`.  The `HF_HOME` environment variable controls where that cache is.  See [Training with Transformer Embeddings](training_with_transformers.md#using-the-trained-model) for how this interacts with `download_method=None`.
