"""Invokes the Java ssurgeon on a document

"ssurgeon" sends text to Java CoreNLP for processing with a ssurgeon
(Semantic graph SURGEON) query

Each sentence is sent with its basic dependencies and, if it has them,
its enhanced dependencies and empty words.  The edits apply to both
graphs: an edit which adds, removes, or renumbers words does so in
both, and the semgrex can search the enhanced graph with relations
such as >nsubj@enhanced.  The edited sentences come back with their
DEPS and empty words as well as their basic dependencies.

This needs a CoreNLP which knows about SsurgeonRequest.sentence.  An
older one ignores the sentences, and convert_response_to_doc says so.

The main program in this file gives a very short intro to how to use it.
"""


import argparse
from collections import namedtuple
import copy
import os
import re
import sys

from stanza.models.common.utils import misc_to_space_after, space_after_to_misc
from stanza.protobuf import SsurgeonRequest, SsurgeonResponse
from stanza.server import java_protobuf_requests
from stanza.utils.conll import CoNLL

from stanza.models.common.doc import ID, TEXT, LEMMA, UPOS, XPOS, FEATS, HEAD, DEPREL, DEPS, MISC, START_CHAR, END_CHAR, NER, Word, Token, Sentence

SSURGEON_JAVA = "edu.stanford.nlp.semgraph.semgrex.ssurgeon.ProcessSsurgeonRequest"

SsurgeonEdit = namedtuple("SsurgeonEdit",
                          "semgrex_pattern ssurgeon_edits ssurgeon_id notes language",
                          defaults=[None, None, "UniversalEnglish"])

def parse_ssurgeon_edits(ssurgeon_text):
    ssurgeon_text = ssurgeon_text.strip()
    ssurgeon_blocks = re.split("\n\n+", ssurgeon_text)
    ssurgeon_edits = []
    for idx, block in enumerate(ssurgeon_blocks):
        lines = block.split("\n")
        comments = [line[1:].strip() for line in lines if line.startswith("#")]
        notes = " ".join(comments)
        lines = [x.strip() for x in lines if x.strip() and not x.startswith("#")]
        if len(lines) == 0:
            # was a block of entirely comments
            continue
        semgrex = lines[0]
        ssurgeon = lines[1:]
        ssurgeon_edits.append(SsurgeonEdit(semgrex, ssurgeon, "%d" % (idx + 1), notes))
    return ssurgeon_edits

def read_ssurgeon_edits(edit_file):
    with open(edit_file, encoding="utf-8") as fin:
        return parse_ssurgeon_edits(fin.read())

def send_ssurgeon_request(request):
    return java_protobuf_requests.send_request(request, SsurgeonResponse, SSURGEON_JAVA)

def build_request(doc, ssurgeon_edits):
    """
    Build an SsurgeonRequest for the given doc and edits

    Each sentence is sent with its sent_id, its basic dependencies, and,
    if it has them, its enhanced dependencies and empty words, so that
    the edits keep the two in step
    """
    request = SsurgeonRequest()

    for ssurgeon in ssurgeon_edits:
        ssurgeon_proto = request.ssurgeon.add()
        ssurgeon_proto.semgrex = ssurgeon.semgrex_pattern
        for operation in ssurgeon.ssurgeon_edits:
            ssurgeon_proto.operation.append(operation)
        if ssurgeon.ssurgeon_id is not None:
            ssurgeon_proto.id = ssurgeon.ssurgeon_id
        if ssurgeon.notes is not None:
            ssurgeon_proto.notes = ssurgeon.notes
        if ssurgeon.language is not None:
            ssurgeon_proto.language = ssurgeon.language

    try:
        for sent_idx, sentence in enumerate(doc.sentences):
            java_protobuf_requests.add_dependencies(request.sentence.add(), sentence, sent_idx)
    except Exception as e:
        raise RuntimeError("Failed to process sentence {}:\n{:C}".format(sent_idx, sentence)) from e

    return request

def build_request_one_operation(doc, semgrex_pattern, ssurgeon_edits, ssurgeon_id=None, notes=None):
    ssurgeon_edit = SsurgeonEdit(semgrex_pattern, ssurgeon_edits, ssurgeon_id, notes)
    return build_request(doc, [ssurgeon_edit])

def process_doc(doc, ssurgeon_edits):
    """
    Returns the result of processing the given semgrex expression and ssurgeon edits on the stanza doc.

    Currently the return is a SsurgeonResponse from CoreNLP.proto
    """
    request = build_request(doc, ssurgeon_edits)

    return send_ssurgeon_request(request)

def process_doc_one_operation(doc, semgrex_pattern, ssurgeon_edits, ssurgeon_id=None, notes=None):
    request = build_request_one_operation(doc, semgrex_pattern, ssurgeon_edits, ssurgeon_id, notes)

    return send_ssurgeon_request(request)

def node_id(index, empty_index):
    """
    The stanza id of a word: its index, or (index, empty_index) for an empty word
    """
    if empty_index:
        return (index, empty_index)
    return index

def build_word_entry(graph_word):
    """
    The CoNLL-U dict for a token of an edited sentence

    The id comes from the token's index and emptyIndex, which CoreNLP
    sets on each token it returns
    """
    word_entry = {
        ID: node_id(graph_word.index, graph_word.emptyIndex),
        TEXT: graph_word.word if graph_word.word else None,
        LEMMA: graph_word.lemma if graph_word.lemma else None,
        UPOS: graph_word.coarseTag if graph_word.coarseTag else None,
        XPOS: graph_word.pos if graph_word.pos else None,
        FEATS: java_protobuf_requests.features_to_string(graph_word.conllUFeatures),
        DEPS: None,
        NER: graph_word.ner if graph_word.ner else None,
        MISC: None,
        START_CHAR: None,   # TODO: fix this?  one problem is the text positions
        END_CHAR: None,     #   might change across all of the sentences
        # presumably python will complain if this conflicts
        # with one of the constants above
        "is_mwt": graph_word.isMWT,
        "is_first_mwt": graph_word.isFirstMWT,
        "mwt_text": graph_word.mwtText,
        "mwt_misc": graph_word.mwtMisc,
        "mwt_feats": java_protobuf_requests.features_to_string(graph_word.mwtFeatures),
    }
    # TODO: do "before" as well
    word_entry[MISC] = space_after_to_misc(graph_word.after)
    if graph_word.conllUMisc:
        word_entry[MISC] = java_protobuf_requests.substitute_space_misc(graph_word.conllUMisc, word_entry[MISC])
    return word_entry

def check_no_copies(graph):
    """
    Stanza has no way to represent the copy nodes of an enhanced++ graph,
    and never sends any, so an edit which made one cannot be converted
    """
    for edge in graph.edge:
        if edge.sourceCopy or edge.targetCopy:
            raise ValueError("Ssurgeon returned a copy node, which stanza cannot represent: %d -%s-> %d" % (edge.source, edge.dep, edge.target))

def deps_from_graph(graph):
    """
    The DEPS of each node of an enhanced graph, as a CoNLL-U DEPS string

    Returns a map from the stanza id of each word with any incoming edges
    (or which is a root) to its DEPS, such as "2:nsubj|4:nsubj:xsubj"
    """
    check_no_copies(graph)
    deps = {}
    for root in graph.rootNode:
        node = graph.node[root]
        deps.setdefault(node_id(node.index, node.emptyIndex), []).append("0:root")
    for edge in graph.edge:
        if edge.sourceEmpty:
            source = "%d.%d" % (edge.source, edge.sourceEmpty)
        else:
            source = "%d" % edge.source
        deps.setdefault(node_id(edge.target, edge.targetEmpty), []).append("%s:%s" % (source, edge.dep))
    return {node: "|".join(pieces) for node, pieces in deps.items()}

def convert_response_to_doc(doc, ssurgeon_response, add_missing_text):
    """
    Rebuild the doc from the edited sentences of an SsurgeonResponse

    Each sentence is rebuilt from the tokens CoreNLP returns, with HEAD
    and DEPREL from the basic graph and, if the sentence was sent with
    enhanced dependencies, DEPS and empty words from the enhanced graph.

    Raises RuntimeError if the response has no edited sentences, as from
    a CoreNLP too old to know about SsurgeonRequest.sentence
    """
    if len(doc.sentences) > 0 and len(ssurgeon_response.sentenceResult) == 0:
        raise RuntimeError("Ssurgeon returned no sentences.  This version of stanza needs a CoreNLP which handles SsurgeonRequest.sentence")
    if len(ssurgeon_response.sentenceResult) != len(doc.sentences):
        raise ValueError("Ssurgeon returned %d sentences for a document of %d sentences" % (len(ssurgeon_response.sentenceResult), len(doc.sentences)))

    doc = copy.deepcopy(doc)
    try:
        for sent_idx, (sentence, ssurgeon_result) in enumerate(zip(doc.sentences, ssurgeon_response.sentenceResult)):
            # every sentence is rebuilt from the response, whether or not
            # it changed, so the output is written the same way throughout
            result_sentence = ssurgeon_result.sentence
            basic_graph = result_sentence.graph
            check_no_copies(basic_graph)
            deps = None
            if result_sentence.HasField("enhancedGraph"):
                deps = deps_from_graph(result_sentence.enhancedGraph)

            tokens = []
            empty_words = []
            token_id_to_idx = {}
            for graph_word in result_sentence.token:
                word_entry = build_word_entry(graph_word)
                if deps is not None:
                    word_entry[DEPS] = deps.get(word_entry[ID], None)
                if graph_word.emptyIndex:
                    empty_words.append(word_entry)
                    continue
                token_id_to_idx[graph_word.index] = len(tokens)
                tokens.append(word_entry)
            for root in basic_graph.root:
                tokens[token_id_to_idx[root]][HEAD] = 0
                tokens[token_id_to_idx[root]][DEPREL] = "root"
            for edge in basic_graph.edge:
                # the basic graph has no extra dependencies of its own;
                # the enhanced dependencies come back in the enhanced graph
                if edge.isExtra:
                    continue
                tokens[token_id_to_idx[edge.target]][HEAD] = edge.source
                tokens[token_id_to_idx[edge.target]][DEPREL] = edge.dep

            tokens.sort(key=lambda x: x[ID])

            # for any MWT, produce a token_entry which represents the word range
            mwt_tokens = []
            for word_start_idx, word in enumerate(tokens):
                if not word["is_first_mwt"]:
                    if word["is_mwt"]:
                        word[MISC] = java_protobuf_requests.remove_space_misc(word[MISC])
                    mwt_tokens.append(word)
                    continue
                word_end_idx = word_start_idx + 1
                while word_end_idx < len(tokens) and tokens[word_end_idx]["is_mwt"] and not tokens[word_end_idx]["is_first_mwt"]:
                    word_end_idx += 1
                mwt_token_entry = {
                    # the tokens don't fencepost the way lists do
                    ID: (tokens[word_start_idx][ID], tokens[word_end_idx-1][ID]),
                    TEXT: word["mwt_text"],
                    # the MWT features, such as Typo=Yes, are kept on the first word
                    FEATS: word["mwt_feats"],
                    NER: word[NER],
                    # use the SpaceAfter=No (or not) from the last word in the token
                    MISC: None,
                }
                mwt_token_entry[MISC] = java_protobuf_requests.misc_space_pieces(tokens[word_end_idx-1][MISC])
                if tokens[word_end_idx-1]["mwt_misc"]:
                    mwt_token_entry[MISC] = java_protobuf_requests.substitute_space_misc(tokens[word_end_idx-1]["mwt_misc"], mwt_token_entry[MISC])
                word[MISC] = java_protobuf_requests.remove_space_misc(word[MISC])
                mwt_tokens.append(mwt_token_entry)
                mwt_tokens.append(word)

            old_comments = list(sentence.comments)
            sentence = Sentence(mwt_tokens, doc, empty_words=empty_words)

            token_text = []
            for token_idx, token in enumerate(sentence.tokens):
                token_text.append(token.text)
                if token_idx == len(sentence.tokens) - 1:
                    break
                token_text.append(token.spaces_after)

            sentence_text = "".join(token_text)

            found_text = False
            for comment in old_comments:
                if comment.startswith("# text ") or comment.startswith("#text ") or comment.startswith("# text=") or comment.startswith("#text="):
                    sentence.add_comment("# text = " + sentence_text)
                    found_text = True
                else:
                    sentence.add_comment(comment)
            if not found_text and add_missing_text:
                sentence.add_comment("# text = " + sentence_text)

            doc.sentences[sent_idx] = sentence

            sentence.rebuild_dependencies()
    except Exception as e:
        raise RuntimeError("Ssurgeon could not process sentence {}\nSsurgeon result:\n{}\nOriginal sentence:\n{:C}".format(sent_idx, ssurgeon_result, sentence)) from e
    return doc

class Ssurgeon(java_protobuf_requests.JavaProtobufContext):
    """
    Ssurgeon context window

    This is a context window which keeps a process open.  Should allow
    for multiple requests without launching new java processes each time.
    """
    def __init__(self, classpath=None):
        super(Ssurgeon, self).__init__(classpath, SsurgeonResponse, SSURGEON_JAVA)

    def process(self, doc, ssurgeon_edits):
        """
        Apply each of the ssurgeon patterns to each of the dependency trees in doc
        """
        request = build_request(doc, ssurgeon_edits)
        return self.process_request(request)

    def process_one_operation(self, doc, semgrex_pattern, ssurgeon_edits, ssurgeon_id=None, notes=None):
        """
        Convenience method - build one operation, then apply it
        """
        request = build_request_one_operation(doc, semgrex_pattern, ssurgeon_edits, ssurgeon_id, notes)
        return self.process_request(request)

SAMPLE_DOC = """
# sent_id = 271
# text = Hers is easy to clean.
# previous = What did the dealer like about Alex's car?
# comment = extraction/raising via "tough extraction" and clausal subject
1	Hers	hers	PRON	PRP	Gender=Fem|Number=Sing|Person=3|Poss=Yes|PronType=Prs	3	nsubj	_	_
2	is	be	AUX	VBZ	Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin	3	cop	_	_
3	easy	easy	ADJ	JJ	Degree=Pos	0	root	_	_
4	to	to	PART	TO	_	5	mark	_	_
5	clean	clean	VERB	VB	VerbForm=Inf	3	csubj	_	SpaceAfter=No
6	.	.	PUNCT	.	_	5	punct	_	_
"""

def main():
    # for Windows, so that we aren't randomly printing garbage (or just failing to print)
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        # TODO: deprecate 3.6 support after the next release
        pass

    # The default semgrex detects sentences in the UD_English-Pronouns dataset which have both nsubj and csubj on the same word.
    # The default ssurgeon transforms the unwanted csubj to advcl
    # See https://github.com/UniversalDependencies/docs/issues/923
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default=None, help="Input file / directory to process (otherwise will process a sample text)")
    parser.add_argument('--output', type=str, default=None, help="Output location (otherwise will write back to the input directory)")
    parser.add_argument('--stdout', action='store_true', default=False, help='Output to stdout')
    parser.add_argument('--input_filter', type=str, default=".*[.]conllu", help="If processing a directory, only process files from --input that match this filter - regex, not shell filter.  Default: %(default)s")
    parser.add_argument('--no_input_filter', action='store_const', const=None, dest="input_filter", help="Remove the default input filename filter")
    parser.add_argument('--edit_file', type=str, default=None, help="File to get semgrex and ssurgeon rules from")
    parser.add_argument('--semgrex', type=str, default="{}=source >nsubj {} >csubj=bad {}", help="Semgrex to apply to the text.  A default detects words which have both an nsubj and a csubj.  Default: %(default)s")
    parser.add_argument('ssurgeon', type=str, default=["relabelNamedEdge -edge bad -reln advcl"], nargs="*", help="Ssurgeon edits to apply based on the Semgrex.  Can have multiple edits in a row.  A default exists to transform csubj into advcl.  Default: %(default)s")
    parser.add_argument('--print_input', dest='print_input', action='store_true', default=False, help="Print the input alongside the output - gets kind of noisy.  Default: %(default)s")
    parser.add_argument('--no_print_input', dest='print_input', action='store_false', help="Don't print the input alongside the output - gets kind of noisy")
    parser.add_argument('--no_add_missing_text', dest='add_missing_text', action='store_false', help="By default, the tool will add a #text comment if one does not exist.  This leaves that blank")
    args = parser.parse_args()

    if args.edit_file:
        ssurgeon_edits = read_ssurgeon_edits(args.edit_file)
    else:
        ssurgeon_edits = [SsurgeonEdit(args.semgrex, args.ssurgeon)]

    if args.input:
        if os.path.isfile(args.input):
            docs = [CoNLL.conll2doc(input_file=args.input, ignore_gapping=False)]
            if args.output is None:
                outputs = [args.input]
            else:
                # TODO: could check if --output is a directory
                outputs = [args.output]
            input_output = zip(docs, outputs)
        else:
            if not args.output:
                args.output = args.input
            if not os.path.exists(args.output):
                os.makedirs(args.output)
            def read_docs():
                for doc_filename in os.listdir(args.input):
                    if args.input_filter:
                        if not re.match(args.input_filter, doc_filename):
                            continue
                    doc_path = os.path.join(args.input, doc_filename)
                    if not os.path.isfile(doc_path):
                        continue
                    output_path = os.path.join(args.output, doc_filename)
                    print("Processing %s to %s" % (doc_path, output_path))
                    yield CoNLL.conll2doc(input_file=doc_path, ignore_gapping=False), output_path
            input_output = read_docs()
    else:
        docs = [CoNLL.conll2doc(input_str=SAMPLE_DOC, ignore_gapping=False)]
        outputs = [None]
        input_output = zip(docs, outputs)
        args.stdout = True

    for doc, output in input_output:
        if args.print_input:
            print("{:C}".format(doc))
        ssurgeon_request = build_request(doc, ssurgeon_edits)
        ssurgeon_response = send_ssurgeon_request(ssurgeon_request)
        updated_doc = convert_response_to_doc(doc, ssurgeon_response, args.add_missing_text)
        if output is not None:
            with open(output, "w", encoding="utf-8") as fout:
                fout.write("{:C}\n\n".format(updated_doc))
        if args.stdout:
            print("{:C}\n".format(updated_doc))

if __name__ == '__main__':
    main()
