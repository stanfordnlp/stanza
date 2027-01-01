"""Convert NXT Switchboard syntax files to PTB-style constituency trees.

The NXT Switchboard Annotations (LDC2009T26) keep each conversation side
in stand-off XML: xml/syntax/swNNNN.X.syntax.xml holds the constituents,
as nested nt elements, and their leaves point into
xml/terminals/swNNNN.X.terminals.xml, which holds the words,
punctuation, pauses, and traces.  This script joins the two and writes
one bracketed tree per line.

  - A constituent's label is its cat, plus its subcat function tags, so
    cat="NP" subcat="PRD,UNF" becomes NP-PRD-UNF.
  - A word is (pos orth).  The Switchboard tags BES and HVS, the "is"
    and "has" readings of 's, become VBZ unless --keep-swbd-tags is given.
  - Punctuation gets its PTB tag: (. ?) for a question mark, for example.
  - Pauses (sil) are dropped.  Traces are dropped too, unless
    --keep-traces is given, in which case they become (-NONE- *).  A
    constituent left with nothing in it is dropped as well.
  - Each tree is wrapped in ROOT.
  - A pointer to a terminal which is not in the terminals file is
    skipped with a warning.  The corpus has at least one of these.

usage:
  python3 -m stanza.utils.datasets.constituency.convert_nxt_swbd \\
      FILE_OR_DIR [...] [-o trees.mrg] [--sample N] [--seed S]
      [--edited-only] [--ids ids.txt]

Each argument is a syntax file or a directory of them.  The matching
terminals file is found in the terminals directory next to the syntax
directory, or in the directory given with --terminals-dir.

For example, 50 random conversation sides, keeping only the trees with
a disfluency:
  python3 -m stanza.utils.datasets.constituency.convert_nxt_swbd \\
      LDC2009T26/xml/syntax --sample 50 --edited-only \\
      -o swbd_edited.mrg --ids swbd_edited.ids

This is not part of prepare_con_dataset, since it has no train, dev,
and test split.
"""

import argparse
import glob
import os
import random
import re
import sys
import xml.etree.ElementTree as ET

NITE = "{http://nite.sourceforge.net/}"
NITE_ID = NITE + "id"

# a pointer such as sw2477.A.terminals.xml#id(s2_3)
# or a range such as sw2477.A.terminals.xml#id(s2_3)..id(s2_8)
HREF_RE = re.compile(r"^([^#]*)#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?$")

PUNCT_TAGS = {
    ".": ".", "?": ".", "!": ".",
    ",": ",",
    ":": ":", ";": ":", "-": ":", "--": ":", "...": ":",
    "``": "``", "''": "''", "\"": "''",
    "(": "-LRB-", ")": "-RRB-",
}

SWBD_TAGS = {"BES": "VBZ", "HVS": "VBZ"}

BRACKETS = {"(": "-LRB-", ")": "-RRB-"}


def escape(text):
    """Keep parens and spaces from breaking the bracketed format."""
    text = BRACKETS.get(text, text)
    return text.replace("(", "-LRB-").replace(")", "-RRB-").replace(" ", "_")


class Terminals:
    """The elements of one terminals file, by id and in document order."""

    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.elements = {}
        self.order = []
        for elem in root:
            node_id = elem.get(NITE_ID)
            if node_id is None:
                continue
            self.elements[node_id] = elem
            self.order.append(node_id)
        self.position = {node_id: i for i, node_id in enumerate(self.order)}

    def resolve(self, first, last):
        """The terminals a pointer names, or None if it names one that
        is not in the file."""
        if first not in self.elements or (last is not None and last not in self.elements):
            return None
        if last is None:
            return [self.elements[first]]
        start, end = self.position[first], self.position[last]
        return [self.elements[i] for i in self.order[start:end + 1]]


def leaf(elem, args):
    """The bracketed form of one terminal, or None to drop it."""
    kind = elem.tag
    if kind == "word":
        tag = elem.get("pos")
        if not args.keep_swbd_tags:
            tag = SWBD_TAGS.get(tag, tag)
        word = elem.get("orth") or elem.get("swWord")
        return "(%s %s)" % (escape(tag), escape(word))
    if kind == "punc":
        text = (elem.text or "").strip()
        return "(%s %s)" % (PUNCT_TAGS.get(text, escape(text)), escape(text))
    if kind == "trace":
        return "(-NONE- *)" if args.keep_traces else None
    # sil, and anything else which is not a word
    return None


def convert(node, terminals, terminals_name, args):
    """The bracketed form of an nt element, or None if nothing is left in it."""
    children = []
    for child in node:
        if child.tag == "nt":
            converted = convert(child, terminals, terminals_name, args)
            if converted is not None:
                children.append(converted)
        elif child.tag == NITE + "child":
            href = child.get("href")
            match = HREF_RE.match(href)
            if match is None:
                raise ValueError("Cannot read pointer %s" % href)
            target_file, first, last = match.groups()
            if target_file and os.path.basename(target_file) != terminals_name:
                raise ValueError("Pointer %s is not into %s" % (href, terminals_name))
            elems = terminals.resolve(first, last)
            if elems is None:
                # the corpus has a few pointers to terminals which are
                # not in the terminals file
                print("Skipping %s: no such terminal in %s" % (href, terminals_name), file=sys.stderr)
                continue
            for elem in elems:
                converted = leaf(elem, args)
                if converted is not None:
                    children.append(converted)
    if not children:
        return None
    label = node.get("cat")
    subcat = node.get("subcat")
    if subcat and not args.no_function_tags:
        label = label + "-" + subcat.replace(",", "-")
    return "(%s %s)" % (escape(label), " ".join(children))


def terminals_path(syntax_path, terminals_dir):
    name = os.path.basename(syntax_path).replace(".syntax.xml", ".terminals.xml")
    if terminals_dir is None:
        terminals_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(syntax_path))), "terminals")
    return os.path.join(terminals_dir, name)


def convert_file(syntax_path, args):
    """Yield (parse id, tree) for each parse in one syntax file."""
    term_path = terminals_path(syntax_path, args.terminals_dir)
    terminals = Terminals(term_path)
    terminals_name = os.path.basename(term_path)
    root = ET.parse(syntax_path).getroot()
    for parse in root:
        parts = [convert(nt, terminals, terminals_name, args) for nt in parse if nt.tag == "nt"]
        parts = [p for p in parts if p is not None]
        if not parts:
            continue
        yield parse.get(NITE_ID), "(ROOT %s)" % " ".join(parts)


def find_syntax_files(paths):
    files = []
    for path in paths:
        if os.path.isdir(path):
            files.extend(sorted(glob.glob(os.path.join(path, "*.syntax.xml"))))
        else:
            files.append(path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Syntax files, or directories of them")
    parser.add_argument("-o", "--output", default=None, help="Where to write the trees.  Default: stdout")
    parser.add_argument("--ids", default=None, help="Also write the file and parse id of each tree here, one per line, in the same order")
    parser.add_argument("--terminals-dir", default=None, help="Directory of terminals files.  Default: the terminals directory next to each syntax file's directory")
    parser.add_argument("--sample", type=int, default=None, help="Convert only this many syntax files, picked at random")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for --sample")
    parser.add_argument("--edited-only", action="store_true", help="Only write trees which have an EDITED node")
    parser.add_argument("--keep-traces", action="store_true", help="Write traces as (-NONE- *) instead of dropping them")
    parser.add_argument("--keep-swbd-tags", action="store_true", help="Keep the Switchboard tags BES and HVS instead of using VBZ")
    parser.add_argument("--no-function-tags", action="store_true", help="Leave the subcat function tags off the labels")
    args = parser.parse_args()

    files = find_syntax_files(args.paths)
    if not files:
        sys.exit("No syntax files found in %s" % " ".join(args.paths))
    if args.sample is not None and args.sample < len(files):
        random.seed(args.seed)
        files = sorted(random.sample(files, args.sample))

    fout = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    fids = open(args.ids, "w", encoding="utf-8") if args.ids else None
    num_trees = 0
    for syntax_path in files:
        for parse_id, tree in convert_file(syntax_path, args):
            if args.edited_only and "(EDITED " not in tree:
                continue
            fout.write(tree + "\n")
            if fids:
                fids.write("%s\t%s\n" % (os.path.basename(syntax_path), parse_id))
            num_trees += 1
    if args.output:
        fout.close()
    if fids:
        fids.close()
    print("Wrote %d trees from %d files" % (num_trees, len(files)), file=sys.stderr)


if __name__ == "__main__":
    main()
