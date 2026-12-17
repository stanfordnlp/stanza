<div align="center"><img src="stanza/pipeline/demo/stanza-logo.png" height="100px"/></div>

<h2 align="center">Stanza：支持多种人类语言的 Python NLP 库</h2>

<div align="center">
    <a href="https://github.com/stanfordnlp/stanza/actions">
       <img alt="Run Tests" src="https://github.com/stanfordnlp/stanza/actions/workflows/stanza-tests.yaml/badge.svg">
    </a>
    <a href="https://pypi.org/project/stanza/">
        <img alt="PyPI Version" src="https://img.shields.io/pypi/v/stanza?color=blue">
    </a>
    <a href="https://anaconda.org/stanfordnlp/stanza">
        <img alt="Conda Versions" src="https://img.shields.io/conda/vn/stanfordnlp/stanza?color=blue&label=conda">
    </a>
    <a href="https://pypi.org/project/stanza/">
        <img alt="Python Versions" src="https://img.shields.io/pypi/pyversions/stanza?colorB=blue">
    </a>
</div>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

斯坦福自然语言处理研究组（Stanford NLP Group）官方推出的 Python NLP 工具库。它支持对 60 多种人类语言运行高精度的自然语言处理工具，并支持通过 Python 调用 Java 版 Stanford CoreNLP 软件。如需了解更多详细信息，请访问我们的 [官方网站](https://stanfordnlp.github.io/stanza/)。

🔥 &nbsp;全新推出的**生物医学（biomedical）**与**临床医学（clinical）**英文模型包现已正式发布，可为生物医学文献文本和临床病历记录提供开箱即用的句法分析与命名实体识别（NER）能力。更多详情请参阅我们的 [生物医学模型文档页面](https://stanfordnlp.github.io/stanza/biomed.html)。

### 引用文献

如果您在研究中使用了本工具库，请引用我们的 [ACL2020 Stanza 系统演示论文](https://arxiv.org/abs/2003.07082)：

```bibtex
@inproceedings{qi2020stanza,
    title={Stanza: A {Python} Natural Language Processing Toolkit for Many Human Languages},
    author={Qi, Peng and Zhang, Yuhao and Zhang, Yuhui and Bolton, Jason and Manning, Christopher D.},
    booktitle = "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics: System Demonstrations",
    year={2020}
}
```

如果您使用了我们的生物医学与临床医学模型，也请一并引用我们的 [Stanza 生物医学模型介绍论文](https://arxiv.org/abs/2007.14640)：

```bibtex
@article{zhang2021biomedical,
    author = {Zhang, Yuhao and Zhang, Yuhui and Qi, Peng and Manning, Christopher D and Langlotz, Curtis P},
    title = {Biomedical and clinical {E}nglish model packages for the {S}tanza {P}ython {NLP} library},
    journal = {Journal of the American Medical Informatics Association},
    year = {2021},
    month = {06},
    issn = {1527-974X}
}
```

本仓库中神经网络流水线的 PyTorch 实现由 [Peng Qi](http://qipeng.me)（@qipeng）、[Yuhao Zhang](http://yuhao.im)（@yuhaozhang）和 [Yuhui Zhang](https://cs.stanford.edu/~yuhuiz/)（@yuhui-zh15）共同完成，并得到了 [Jason Bolton](mailto:jebolton@stanford.edu)（@j38）、[Tim Dozat](https://web.stanford.edu/~tdozat/)（@tdozat）与 [John Bauer](https://www.linkedin.com/in/john-bauer-b3883b60/)（@AngledLuffa）的协助。本仓库目前由 [John Bauer](https://www.linkedin.com/in/john-bauer-b3883b60/) 主导维护。

如果您通过 Stanza 使用了 CoreNLP 软件，请按照 [此处说明](https://stanfordnlp.github.io/CoreNLP/#citing-stanford-corenlp-in-papers)（“Citing Stanford CoreNLP in papers”）引用 CoreNLP 软件包及其对应的模块。CoreNLP 客户端主要由 [Arun Chaganty](http://arun.chagantys.org/) 编写，并由 [Jason Bolton](mailto:jebolton@stanford.edu) 主导完成了两个项目的整合。

如果您使用了 CoreNLP 中的 Semgrex 或 Ssurgeon 模块，请引用我们 [关于 Semgrex 与 Ssurgeon 的 GURT 论文](https://aclanthology.org/2023.tlt-1.7/)：

```bibtex
@inproceedings{bauer-etal-2023-semgrex,
    title = "Semgrex and Ssurgeon, Searching and Manipulating Dependency Graphs",
    author = "Bauer, John  and
      Kiddon, Chlo{\'e}  and
      Yeh, Eric  and
      Shan, Alex  and
      D. Manning, Christopher",
    booktitle = "Proceedings of the 21st International Workshop on Treebanks and Linguistic Theories (TLT, GURT/SyntaxFest 2023)",
    month = mar,
    year = "2023",
    address = "Washington, D.C.",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.tlt-1.7",
    pages = "67--73",
    abstract = "Searching dependency graphs and manipulating them can be a time consuming and challenging task to get right. We document Semgrex, a system for searching dependency graphs, and introduce Ssurgeon, a system for manipulating the output of Semgrex. The compact language used by these systems allows for easy command line or API processing of dependencies. Additionally, integration with publicly released toolkits in Java and Python allows for searching text relations and attributes over natural text.",
}
```

## 问题反馈与使用问答

如需提出问题、报告缺陷或请求新功能 🤔，请使用 [GitHub Issue Tracker](https://github.com/stanfordnlp/stanza/issues)。在创建新的 Issue 之前，请务必先搜索已有的 Issue 是否已经解决您的问题，或访问我们网站上的 [常见问题解答（FAQ）页面](https://stanfordnlp.github.io/stanza/faq.html)。

## 为 Stanza 贡献代码

我们热烈欢迎社区通过修复缺陷 🛠️ 和功能增强 💡 的形式为 Stanza 做出贡献！如果您希望参与贡献，请先阅读 [我们的贡献指南](CONTRIBUTING.md)。

## 安装

### pip

Stanza 支持 Python 3.9 及以上版本。我们推荐通过 Python 包管理器 [pip](https://pip.pypa.io/en/stable/installing/) 安装 Stanza。只需运行以下命令即可完成安装：
```bash
pip install stanza
```
该命令还会自动安装 Stanza 的所有依赖项，例如 [PyTorch](https://pytorch.org/) 1.3.0 及以上版本。

如果您当前已安装旧版本的 `stanza`，请使用以下命令升级：
```bash
pip install stanza -U
```

### Anaconda

如需通过 Anaconda 安装 Stanza，请使用以下 conda 命令：

```bash
conda install -c stanfordnlp stanza
```

请注意，目前通过 Anaconda 安装 Stanza 暂不支持 Python 3.10；如果您使用的是 Python 3.10，请通过 pip 进行安装。

### 从源码安装

此外，您也可以从本 Git 仓库的源码进行安装，以便在 Stanza 之上进行更灵活的二次开发。请运行以下命令：
```bash
git clone https://github.com/stanfordnlp/stanza.git
cd stanza
pip install -e .
```

## 运行 Stanza

### 快速上手神经网络流水线

要运行您的第一个 Stanza 流水线，只需在 Python 交互式解释器中按以下步骤执行：

```python
>>> import stanza
>>> stanza.download('en')       # Optional: pre-download English models (Pipeline can auto-download if needed)
>>> nlp = stanza.Pipeline('en') # This sets up a default neural pipeline in English
>>> doc = nlp("Barack Obama was born in Hawaii. He was elected president in 2008.")
>>> doc.sentences[0].print_dependencies()
```

如果遇到 `requests.exceptions.ConnectionError` 连接错误，请尝试配置代理：

```python
>>> import stanza
>>> proxies = {'http': 'http://ip:port', 'https': 'http://ip:port'}
>>> stanza.download('en', proxies=proxies)  # Optional: pre-download English models (Pipeline can auto-download if needed)
>>> nlp = stanza.Pipeline('en')             # This sets up a default neural pipeline in English
>>> doc = nlp("Barack Obama was born in Hawaii. He was elected president in 2008.")
>>> doc.sentences[0].print_dependencies()
```

最后一条命令会输出输入字符串中第一个句子（在 Stanza 中以 [`Document`](https://stanfordnlp.github.io/stanza/data_objects.html#document) 对象表示）的所有词元、在通用依存关系（Universal Dependencies）句法分析中支配该词的中心词（“head”）索引，以及词与词之间的依存关系类型。输出结果如下所示：

```
('Barack', '4', 'nsubj:pass')
('Obama', '1', 'flat')
('was', '4', 'aux:pass')
('born', '0', 'root')
('in', '6', 'case')
('Hawaii', '4', 'obl')
('.', '4', 'punct')
```

更多细节请参阅 [我们的入门指南](https://stanfordnlp.github.io/stanza/installation_usage.html#getting-started)。

### 调用 Java 版 Stanford CoreNLP 软件

除了神经网络流水线之外，本工具包还提供官方封装接口，方便您使用 Python 代码调用 Java 版的 Stanford CoreNLP 软件。

使用前需要完成以下几个初始化配置步骤：

* 下载 [Stanford CoreNLP](https://stanfordnlp.github.io/CoreNLP/) 及其对应语言的模型包
* 将模型 `.jar` 文件放入发行目录中
* 通过设置 `CORENLP_HOME` 环境变量告知 Python 代码 Stanford CoreNLP 的安装路径（例如在类 Unix 系统中）：`export CORENLP_HOME=/path/to/stanford-corenlp-4.5.3`

我们在文档中提供了 [详尽的示例代码](https://stanfordnlp.github.io/stanza/corenlp_client.html)，展示如何通过 Stanza 使用 CoreNLP 并从中提取各类标注信息。

### 在线 Colab Notebooks

为了帮助您快速上手，我们还在 `demo` 文件夹中提供了交互式 Jupyter Notebook。您也可以直接在 [Google Colab](https://colab.research.google.com) 上打开并交互运行这些 Notebook。要查看所有可用的 Notebook，请按以下步骤操作：

* 访问 [Google Colab 网站](https://colab.research.google.com)
* 点击菜单栏 `File` -> `Open notebook`，并在弹出窗口中选择 `GitHub`
* 请注意，您**无需**向 Colab 授予您的 GitHub 账号访问权限
* 在搜索框中输入 `stanfordnlp/stanza` 并按回车键确认

### 神经网络流水线预训练模型

我们目前为 [Universal Dependencies](https://universaldependencies.org/) v2.8 中的所有树库都提供了预训练模型，并为多种广泛使用的语言提供了命名实体识别（NER）模型。您可以在 [此处](https://stanfordnlp.github.io/stanza/models.html) 查找下载与使用这些模型的详细说明。

### 批处理以最大化流水线运行速度

为了获得最佳的运行速度与性能，务必以文档批处理（batch）的方式运行流水线。通过 `for` 循环逐句处理会非常缓慢。目前推荐的最佳做法是将多个文档拼接在一起，每个文档之间以空行分隔（即两个换行符 `\n\n`）。分词器会自动将空行识别为句子边界。我们也在持续积极改进多文档批处理能力。

## 训练您自己的神经网络流水线

本库中的所有神经模块均支持使用您自己的数据进行训练。其中，分词器（tokenizer）、多词词元（MWT）扩展器、词性（POS）/形态特征标注器、词形还原器（lemmatizer）以及依存句法分析器均要求使用 [CoNLL-U](https://universaldependencies.org/format.html) 格式的数据，而命名实体识别（NER）模型则要求使用 BIOES 格式的数据。目前我们尚不支持通过 `Pipeline` 接口直接训练模型；因此，如需训练自定义模型，您需要克隆本 Git 仓库并从源码启动训练流程。

有关如何训练和评估自定义模型的分步详细指南，请访问我们的 [训练文档](https://stanfordnlp.github.io/stanza/training.html)。

## 开源协议

Stanza 基于 Apache License, Version 2.0 协议发布。更多详情请参阅 [LICENSE](https://github.com/stanfordnlp/stanza/blob/master/LICENSE) 文件。

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月17日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
