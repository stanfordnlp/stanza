from collections import deque
import logging
import os
import re
import subprocess
import tempfile

from stanza.models.common.utils import misc_to_space_after
from stanza.models.constituency.parse_tree import Tree
from stanza.protobuf import DependencyGraph, FlattenedParseTree
from stanza.server.client import resolve_classpath

def send_request(request, response_type, java_main, classpath=None):
    """
    Use subprocess to run a Java protobuf processor on the given request

    Returns the protobuf response
    """
    classpath = resolve_classpath(classpath)
    if classpath is None:
        raise ValueError("Classpath is None,  Perhaps you need to set the $CLASSPATH or $CORENLP_HOME environment variable to point to a CoreNLP install.")
    pipe = subprocess.run(["java", "-cp", classpath, java_main],
                          input=request.SerializeToString(),
                          stdout=subprocess.PIPE,
                          check=True)
    response = response_type()
    response.ParseFromString(pipe.stdout)
    return response

def add_tree_nodes(proto_tree, tree, score):
    """
    Add the nodes for this tree to the FlattenedParseTree

    Each non-leaf is an open node, a node with the label, the children, and a close node.
    A leaf below the top of the tree is just one node.
    """
    # iterators over the children of the nodes which have not been closed yet
    # it is used instead of recursion so that a very deep tree does not blow up the call stack
    stack = []

    def open_node(node, score=None):
        proto_node = proto_tree.nodes.add()
        proto_node.openNode = True
        if score is not None:
            proto_node.score = score
        proto_tree.nodes.add().value = node.label
        stack.append(iter(node.children))

    open_node(tree, score)
    while len(stack) > 0:
        child = next(stack[-1], None)
        if child is None:
            stack.pop()
            proto_tree.nodes.add().closeNode = True
        elif child.is_leaf():
            proto_tree.nodes.add().value = child.label
        else:
            open_node(child)

def build_tree(tree, score):
    """
    Builds a FlattenedParseTree from CoreNLP.proto

    Populates the value field from tree.label and iterates through the
    children via tree.children.  Should work on any tree structure
    which follows that layout

    The score will be added to the top node (if it is not None)
    """
    proto_tree = FlattenedParseTree()
    add_tree_nodes(proto_tree, tree, score)
    return proto_tree

def from_tree(proto_tree):
    """
    Convert a FlattenedParseTree back into a Tree

    returns Tree, score
      (score might be None if it is missing)
    """
    score = None
    stack = deque()
    for node in proto_tree.nodes:
        if node.HasField("score") and score is None:
            score = node.score

        if node.openNode:
            if len(stack) > 0 and isinstance(stack[-1], FlattenedParseTree.Node) and stack[-1].openNode:
                raise ValueError("Got a proto with no label on a node: {}".format(proto_tree))
            stack.append(node)
            continue
        if not node.closeNode:
            child = Tree(label=node.value)
            # TODO: do something with the score
            stack.append(child)
            continue

        # must be a close operation...
        if len(stack) <= 1:
            raise ValueError("Got a proto with too many close operations: {}".format(proto_tree))
        # on a close operation, pop until we hit the open
        # then turn everything in that span into a new node
        children = []
        nextNode = stack.pop()
        while not isinstance(nextNode, FlattenedParseTree.Node):
            children.append(nextNode)
            nextNode = stack.pop()
        if len(children) == 0:
            raise ValueError("Got a proto with an open immediately followed by a close: {}".format(proto_tree))
        children.reverse()
        label = children[0]
        children = children[1:]
        subtree = Tree(label=label.label, children=children)
        stack.append(subtree)

    if len(stack) > 1:
        raise ValueError("Got a proto which does not close all of the nodes: {}".format(proto_tree))
    tree = stack.pop()
    if not isinstance(tree, Tree):
        raise ValueError("Got a proto which was just one Open operation: {}".format(proto_tree))
    return tree, score

def add_features(features_proto, feats):
    """
    Add a CoNLL-U feature string such as Gender=Masc|Typo=Yes to a MapStringString

    Nothing is added for an empty feature string, so the field stays unset
    """
    if not feats or feats == "_":
        return
    for feature in feats.split("|"):
        key, value = feature.split("=", maxsplit=1)
        features_proto.key.append(key)
        features_proto.value.append(value)

def add_token(token_list, word, token):
    """
    Add a token to a proto request.

    CoreNLP tokens have components of both word and token from stanza.

    We pass along "after" but not "before"
    """
    if token is None and isinstance(word.id, int):
        raise AssertionError("Only expected word w/o token for 'extra' words")

    query_token = token_list.add()
    query_token.word = word.text
    query_token.value = word.text
    if word.lemma is not None:
        query_token.lemma = word.lemma
    if word.xpos is not None:
        query_token.pos = word.xpos
    if word.upos is not None:
        query_token.coarseTag = word.upos
    add_features(query_token.conllUFeatures, word.feats)
    if token is not None:
        if token.ner is not None:
            query_token.ner = token.ner
        if token is not None and len(token.id) > 1:
            query_token.mwtText = token.text
            query_token.isMWT = True
            query_token.isFirstMWT = token.id[0] == word.id
        if token.id[-1] != word.id:
            # if we are not the last word of an MWT token
            # we are absolutely not followed by space
            pass
        else:
            query_token.after = token.spaces_after

        query_token.index = word.id
    else:
        # presumably empty words won't really be written this way,
        # but we can still keep track of it
        query_token.after = misc_to_space_after(word.misc)

        query_token.index = word.id[0]
        query_token.emptyIndex = word.id[1]

    if word.misc and word.misc != "_":
        query_token.conllUMisc = word.misc
    if token is not None and token.misc and token.misc != "_":
        query_token.mwtMisc = token.misc
    if token is not None and len(token.id) > 1:
        add_features(query_token.mwtFeatures, token.feats)

def add_sentence(request_sentences, sentence, num_tokens):
    """
    Add the tokens for this stanza sentence to a list of protobuf sentences
    """
    request_sentence = request_sentences.add()
    request_sentence.tokenOffsetBegin = num_tokens
    request_sentence.tokenOffsetEnd = num_tokens + sum(len(token.words) for token in sentence.tokens)
    for token in sentence.tokens:
        for word in token.words:
            add_token(request_sentence.token, word, token)
    return request_sentence

def add_word_to_graph(graph, word, sent_idx):
    """
    Add a node and possibly an edge for a word in a basic dependency graph.
    """
    node = graph.node.add()
    node.sentenceIndex = sent_idx+1
    if isinstance(word.id, int):
        node.index = word.id
    else:
        node.index = word.id[0]
        node.emptyIndex = word.id[1]

    if word.head != 0 and word.head is not None:
        edge = graph.edge.add()
        edge.source = word.head
        if isinstance(word.id, int):
            edge.target = word.id
        else:
            edge.target = word.id[0]
            edge.targetEmpty = word.id[1]
        if word.deprel is not None:
            edge.dep = word.deprel
        else:
            # the receiving side doesn't like null as a dependency
            edge.dep = "_"

def convert_networkx_graph(graph_proto, sentence, sent_idx, add_tokens=True):
    """
    Turns a networkx graph into a DependencyGraph from the proto file

    If add_tokens is True, the words and empty words of the sentence
    are added to the graph's own token list.  Set it to False when the
    tokens are sent somewhere else, such as the token list a
    SemgrexRequest shares between its basic and enhanced graphs
    """
    if add_tokens:
        for token in sentence.tokens:
            for word in token.words:
                add_token(graph_proto.token, word, token)
        for word in sentence.empty_words:
            add_token(graph_proto.token, word, None)

    dependencies = sentence._enhanced_dependencies
    for target in dependencies:
        if target == 0:
            # don't need to send the explicit root
            continue
        for source in dependencies.predecessors(target):
            if source == 0:
                # unlike with basic, we need to send over the roots,
                # as the enhanced can have loops
                graph_proto.rootNode.append(len(graph_proto.node))
                continue
            for deprel in dependencies.get_edge_data(source, target):
                edge = graph_proto.edge.add()
                if isinstance(source, int):
                    edge.source = source
                else:
                    edge.source = source[0]
                    if source[1] != 0:
                        edge.sourceEmpty = source[1]
                if isinstance(target, int):
                    edge.target = target
                else:
                    edge.target = target[0]
                    if target[1] != 0:
                        edge.targetEmpty = target[1]
                edge.dep = deprel
        node = graph_proto.node.add()
        node.sentenceIndex = sent_idx + 1
        # the nodes in the networkx graph are indexed from 1, not counting the root
        if isinstance(target, int):
            node.index = target
        else:
            node.index = target[0]
            if target[1] != 0:
                node.emptyIndex = target[1]
    return graph_proto

def add_dependencies(query, sentence, sent_idx, enhanced=True):
    """
    Fill in a SemgrexRequest.Dependencies with one stanza sentence

    This is the form both a SemgrexRequest and an SsurgeonRequest use
    for a sentence: its sent_id, so an error from CoreNLP about the
    sentence can name it, its words as tokens, and its basic
    dependencies.  If enhanced is True and the sentence has enhanced
    dependencies, they are sent as well, and its empty words go in the
    token list the two graphs share.

    A sentence without enhanced dependencies sends no enhanced graph,
    rather than an empty one.

    Raises ValueError if the enhanced dependencies refer to an empty
    word the sentence does not have, as happens when a CoNLL-U file
    is read with ignore_gapping=True: the empty word lines are dropped
    but the DEPS which point at them are kept.
    """
    if sentence.sent_id is not None:
        query.sentenceID = str(sentence.sent_id)
    for token in sentence.tokens:
        for word in token.words:
            add_token(query.token, word, token)
            add_word_to_graph(query.graph, word, sent_idx)

    if enhanced and sentence.has_enhanced_dependencies():
        empty_ids = set(word.id for word in sentence.empty_words)
        for node in sentence.enhanced_dependencies:
            if isinstance(node, tuple) and node[1] != 0 and node not in empty_ids:
                raise ValueError("Sentence %s has enhanced dependencies on the empty word %d.%d, but no such empty word.  "
                                 "Perhaps it was read with ignore_gapping=True, which drops the empty words" %
                                 (sentence.sent_id if sentence.sent_id is not None else sent_idx, node[0], node[1]))
        for word in sentence.empty_words:
            add_token(query.token, word, None)
        convert_networkx_graph(query.enhancedGraph, sentence, sent_idx, add_tokens=False)

def features_to_string(features):
    if not features:
        return None
    if len(features.key) == 0:
        return None
    return "|".join("%s=%s" % (key, value) for key, value in zip(features.key, features.value))

def misc_space_pieces(misc):
    """
    Return only the space-related misc pieces
    """
    if misc is None or misc == "" or misc == "_":
        return misc
    pieces = misc.split("|")
    pieces = [x for x in pieces if x.split("=", maxsplit=1)[0] in ("SpaceAfter", "SpacesAfter", "SpacesBefore")]
    if len(pieces) > 0:
        return "|".join(pieces)
    return None

def remove_space_misc(misc):
    """
    Remove any pieces from misc which are space-related
    """
    if misc is None or misc == "" or misc == "_":
        return misc
    pieces = misc.split("|")
    pieces = [x for x in pieces if x.split("=", maxsplit=1)[0] not in ("SpaceAfter", "SpacesAfter", "SpacesBefore")]
    if len(pieces) > 0:
        return "|".join(pieces)
    return None

def substitute_space_misc(misc, space_misc):
    space_misc_pieces = space_misc.split("|") if space_misc else []
    space_misc_after = None
    space_misc_before = None
    for piece in space_misc_pieces:
        if piece.startswith("SpaceBefore"):
            space_misc_before = piece
        elif piece.startswith("SpaceAfter") or piece.startswith("SpacesAfter"):
            space_misc_after = piece
        else:
            raise AssertionError("An unknown piece wound up in the misc space fields: %s" % piece)

    pieces = misc.split("|")
    new_pieces = []
    for piece in pieces:
        if piece.startswith("SpaceBefore"):
            if space_misc_before:
                new_pieces.append(space_misc_before)
                space_misc_before = None
        elif piece.startswith("SpaceAfter") or piece.startswith("SpacesAfter"):
            if space_misc_after:
                new_pieces.append(space_misc_after)
                space_misc_after = None
        else:
            new_pieces.append(piece)
    if space_misc_after:
        new_pieces.append(space_misc_after)
    if space_misc_before:
        new_pieces.append(space_misc_before)
    if len(new_pieces) == 0:
        return None
    return "|".join(new_pieces)

# Java exceptions and stack traces, along with the WARN and ERROR
# lines from CoreNLP's logging, are logged at those levels.  Anything
# else the java process writes to stderr is logged at INFO
JAVA_ERROR_RE = re.compile(r"^(?:\[[^]]*\] ERROR\b|Exception in thread|Caused by:|Error:|\s+at |\s+\.\.\. [0-9]+ more|[\w.$]+(?:Exception|Error)\b)")
JAVA_WARN_RE = re.compile(r"^\[[^]]*\] WARN\b")

# how long to wait for the java process to exit when closing the pipe,
# so that its last lines of stderr can be logged
CLOSE_TIMEOUT = 5

def log_java_lines(text, logger):
    """
    Log lines of text which a java process wrote to stderr
    """
    for line in text.split("\n"):
        line = line.rstrip()
        if not line:
            continue
        if JAVA_ERROR_RE.match(line):
            level = logging.ERROR
        elif JAVA_WARN_RE.match(line):
            level = logging.WARNING
        else:
            level = logging.INFO
        logger.log(level, "%s", line)

class JavaProtobufContext(object):
    """
    A generic context for sending requests to a java program using protobufs in a subprocess

    If stderr_logger is given, the java process writes its stderr to a
    temp file.  After each response, and when the pipe is closed, the
    new lines in that file are logged to stderr_logger, so the java
    output is shown or hidden along with the rest of that logger's
    output.  Otherwise, the java process writes to the same stderr as
    python.
    """
    def __init__(self, classpath, build_response, java_main, extra_args=None, stderr_logger=None):
        self.classpath = resolve_classpath(classpath)
        self.build_response = build_response
        self.java_main = java_main

        if extra_args is None:
            extra_args = []
        self.extra_args = extra_args
        self.stderr_logger = stderr_logger
        self.pipe = None
        self.stderr_path = None
        self.stderr_file = None
        self.stderr_partial = b""

    def open_pipe(self):
        command = ["java", "-cp", self.classpath, self.java_main, "-multiple"] + self.extra_args
        if self.stderr_logger is None:
            self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            return

        # the java process writes to one handle and we read from
        # another, so reading never moves the position java writes at
        stderr_fd, self.stderr_path = tempfile.mkstemp(prefix="stanza_java_stderr_")
        try:
            self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_fd)
        finally:
            os.close(stderr_fd)
        self.stderr_file = open(self.stderr_path, "rb")
        self.stderr_partial = b""

    def log_stderr(self, final=False):
        """
        Log any complete lines the java process has written to stderr since the last call

        If final, also log the last line even if it has no newline
        """
        if self.stderr_file is None:
            return
        data = self.stderr_partial + self.stderr_file.read()
        if final:
            complete, self.stderr_partial = data, b""
        else:
            split = data.rfind(b"\n") + 1
            complete, self.stderr_partial = data[:split], data[split:]
        if complete:
            log_java_lines(complete.decode("utf-8", errors="replace"), self.stderr_logger)

    def close_pipe(self):
        if self.pipe.poll() is None:
            self.pipe.stdin.write((0).to_bytes(4, 'big'))
            self.pipe.stdin.flush()
            if self.stderr_file is not None:
                try:
                    self.pipe.wait(timeout=CLOSE_TIMEOUT)
                except subprocess.TimeoutExpired:
                    pass
        self.pipe = None
        if self.stderr_file is not None:
            self.log_stderr(final=True)
            self.stderr_file.close()
            self.stderr_file = None
            try:
                os.unlink(self.stderr_path)
            except OSError:
                # on Windows, a java process which has not exited yet
                # keeps the file from being deleted
                pass
            self.stderr_path = None

    def __enter__(self):
        self.open_pipe()
        return self

    def __exit__(self, type, value, traceback):
        self.close_pipe()

    def process_request(self, request):
        if self.pipe is None:
            raise RuntimeError("Pipe to java process is not open or was closed")

        try:
            text = request.SerializeToString()
            self.pipe.stdin.write(len(text).to_bytes(4, 'big'))
            self.pipe.stdin.write(text)
            self.pipe.stdin.flush()
            response_length = self.pipe.stdout.read(4)
            if len(response_length) < 4:
                raise BrokenPipeError("Could not communicate with java process!")
            response_length = int.from_bytes(response_length, "big")
            response_text = self.pipe.stdout.read(response_length)
        finally:
            # java writes its output for a request before the response,
            # so this logs it ahead of anything python logs about the
            # response.  if java crashed, this logs the exception
            self.log_stderr()
        response = self.build_response()
        response.ParseFromString(response_text)
        return response
