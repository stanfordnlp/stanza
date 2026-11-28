from collections import defaultdict
import json
import os
import re
import glob

from stanza.utils.default_paths import get_default_paths
from stanza.utils.get_tqdm import get_tqdm
from stanza.utils.datasets.coref.utils import find_cconj_head

from stanza.utils.conll import CoNLL

import warnings
from random import Random

import argparse

augment_random = Random(7)
split_random = Random(8)

tqdm = get_tqdm()
IS_UDCOREF_FORMAT = True
UDCOREF_ADDN = 0 if not IS_UDCOREF_FORMAT else 1

SPANS = re.compile(r"(\(\w+(?:\[\d+/\d+\])?|[%\w]*(?:\[\d+/\d+\])?\))")
_DISCONTINUOUS_RE = re.compile(r"^(.+)\[(\d+)/(\d+)\]$")


def _parse_sentence_coref_spans(entities):
    """
    Parse CorefUD Entity annotations for one sentence into {entity_id: [(start, end), ...]}.

    Discontinuous mentions such as ``e44523[1/2] ... e44523[2/2]`` are combined
    into a single contiguous span covering all parts within the sentence.
    """
    refs = [SPANS.findall(entity) if entity else [] for entity in entities]
    # refdict[eid] stores stacks of (start_word_idx, discontinuous_part_or_None)
    refdict = defaultdict(list)
    open_stack = []
    final_refs = defaultdict(list)
    # disc_parts[(eid, total_parts)] maps part_idx -> (start_word_idx, end_word_idx)
    disc_parts = defaultdict(dict)

    for indx, word_refs in enumerate(refs):
        for token in word_refs:
            if token[0] == "(":
                raw_id = token[1 + UDCOREF_ADDN:]
                disc_match = _DISCONTINUOUS_RE.match(raw_id)
                if disc_match:
                    entity_id = disc_match.group(1)
                    disc = (int(disc_match.group(2)), int(disc_match.group(3)))
                else:
                    entity_id = raw_id
                    disc = None
                refdict[entity_id].append((indx, disc))
                open_stack.append((entity_id, disc))
            elif token[-1] == ")":
                body = token[:-1]
                disc_match = _DISCONTINUOUS_RE.match(body)
                if disc_match:
                    base = disc_match.group(1)
                    close_disc = (int(disc_match.group(2)), int(disc_match.group(3)))
                else:
                    base = body
                    close_disc = None

                if base[UDCOREF_ADDN:].isnumeric() and ((not UDCOREF_ADDN) or base.startswith("e")):
                    entity_id = base[UDCOREF_ADDN:]
                    stack = refdict[entity_id]
                    if not stack:
                        # likely zero anaphora
                        continue
                    if close_disc is not None:
                        match_pos = next(
                            (k for k in range(len(stack) - 1, -1, -1) if stack[k][1] == close_disc),
                            len(stack) - 1,
                        )
                        start_idx, open_disc = stack.pop(match_pos)
                    else:
                        start_idx, open_disc = stack.pop(-1)
                    for k in range(len(open_stack) - 1, -1, -1):
                        if open_stack[k] == (entity_id, open_disc):
                            open_stack.pop(k)
                            break
                else:
                    if not open_stack:
                        continue
                    entity_id, open_disc = open_stack.pop()
                    start_idx, _ = refdict[entity_id].pop(-1)

                disc = close_disc or open_disc
                if disc is None:
                    final_refs[entity_id].append((start_idx, indx))
                else:
                    part_idx, total_parts = disc
                    parts = disc_parts[(entity_id, total_parts)]
                    parts[part_idx] = (start_idx, indx)
                    if len(parts) == total_parts:
                        combined_start = min(s for s, _ in parts.values())
                        combined_end = max(e for _, e in parts.values())
                        final_refs[entity_id].append((combined_start, combined_end))
                        del disc_parts[(entity_id, total_parts)]

    return dict(final_refs)


def process_documents(docs, augment=False):
    # docs = sections
    processed_section = []

    for idx, (doc, doc_id, lang) in enumerate(tqdm(docs)):
        # drop the last token 10% of the time
        if augment:
            for i in doc.sentences:
                if len(i.words) > 1:
                    if augment_random.random() < 0.1:
                        i.tokens = i.tokens[:-1]
                        i.words = i.words[:-1]

        # extract the entities
        # get sentence words and lengths
        sent_speakers = [i.speaker for i in doc.sentences]
        sentences = [[j.text for j in i.all_words]
                    for i in doc.sentences]
        sentence_lens = [len(x.all_words) for x in doc.sentences]

        cased_words = [] 
        speakers = []
        for sent_idx, x in enumerate(sentences):
            if augment:
                # modify case of the first word with 50% chance
                if augment_random.random() < 0.5:
                    x[0] = x[0].lower()

            for y in x:
                cased_words.append(y)
                speakers.append(sent_speakers[sent_idx])

        sent_id = [y for idx, sent_len in enumerate(sentence_lens) for y in [idx] * sent_len]

        word_total = 0
        heads = []
        # TODO: does SD vs UD matter?
        deprel = []
        for sentence in doc.sentences:
            for word in sentence.all_words:
                deprel.append(word.deprel)
                if not word.head or word.head == 0:
                    heads.append("null")
                else:
                    heads.append(word.head - 1 + word_total)
            word_total += len(sentence.all_words)

        span_clusters = defaultdict(list)
        word_clusters = defaultdict(list)
        head2span = []
        is_zero = []
        word_total = 0
        word_total = 0
        do_ctn = False # if we broke in the loop
        for parsed_sentence in doc.sentences:
            # parse the misc column, leaving only "Entity" entries
            misc = [[k.split("=")
                    for k in j
                    if k.split("=")[0] == "Entity"]
                    for i in parsed_sentence.all_words
                    for j in [i.misc.split("|") if i.misc else []]]
            # and extract the Entity entry values
            entities = [i[0][1] if len(i) > 0 else None for i in misc]
            final_refs = _parse_sentence_coref_spans(entities)
            # convert it to the right format (specifically, in (ref, start, end) tuples)
            coref_spans = []
            for k, v in final_refs.items():
                for i in v:
                    coref_spans.append([int(k), i[0], i[1]])
            sentence_upos = [x.upos for x in parsed_sentence.all_words]
            sentence_heads = [x.head - 1 if x.head and x.head > 0 else None for x in parsed_sentence.all_words]
            sentence_text = [x.text for x in parsed_sentence.all_words]

            # if "_" in sentence_text and sentence_text.index("_") in [j for i in coref_spans for j in i]:
            #     import ipdb
            #     ipdb.set_trace()

            for span in coref_spans:
                zero = False
                if sentence_text[span[1]] == "_" and span[1] == span[2]:
                    is_zero.append([span[0], True])
                    zero = True
                    # oo! that's a zero coref, we should merge it forwards
                    # i.e. we pick the next word as the head!
                    span = [span[0], span[1]+1, span[2]+1]
                    # crap! there's two zeros right next to each other
                    # we are sad and confused so we give up in this case
                    if len(sentence_text) > span[1] and sentence_text[span[1]] == "_":
                        warnings.warn("Found two zeros next to each other in sequence; we are confused and therefore giving up.")
                        do_ctn = True
                        break
                else:
                    is_zero.append([span[0], False])

                # input is expected to be start word, end word + 1
                # counting from 0
                # whereas the OntoNotes coref_span is [start_word, end_word] inclusive
                span_start = span[1] + word_total
                span_end = span[2] + word_total + 1
                # if its a zero coref (i.e. coref, but the head in None), we call
                # the beginning of the span (i.e. the zero itself) the head

                if zero:
                    candidate_head = span[1]
                else:
                    try:
                        candidate_head = find_cconj_head(sentence_heads, sentence_upos, span[1], span[2]+1)
                    except RecursionError:
                        candidate_head = span[1]
                    
                if candidate_head is None:
                    for candidate_head in range(span[1], span[2] + 1):
                        # stanza uses 0 to mark the head, whereas OntoNotes is counting
                        # words from 0, so we have to subtract 1 from the stanza heads
                        #print(span, candidate_head, parsed_sentence.words[candidate_head].head - 1)
                        # treat the head of the phrase as the first word that has a head outside the phrase
                        if (parsed_sentence.all_words[candidate_head].head is not None) and (
                                parsed_sentence.all_words[candidate_head].head - 1 < span[1] or
                                parsed_sentence.all_words[candidate_head].head - 1 > span[2]
                        ):
                            break
                    else:
                        # if none have a head outside the phrase (circular??)
                        # then just take the first word
                        candidate_head = span[1]
                #print("----> %d" % candidate_head)
                candidate_head += word_total
                span_clusters[span[0]].append((span_start, span_end))
                word_clusters[span[0]].append(candidate_head)
                head2span.append((candidate_head, span_start, span_end))
            if do_ctn:
                break
            word_total += len(parsed_sentence.all_words)
        if do_ctn:
            continue
        span_clusters = sorted([sorted(values) for _, values in span_clusters.items()])
        word_clusters = sorted([sorted(values) for _, values in word_clusters.items()])
        head2span = sorted(head2span)
        is_zero = [i for _,i in sorted(is_zero)]

        # remove zero tokens "_" from cased_words and adjust indices accordingly
        zero_positions = [i for i, w in enumerate(cased_words) if w == "_"]
        if zero_positions:
            old_to_new = {}
            new_idx = 0
            for old_idx, w in enumerate(cased_words):
                if w != "_":
                    old_to_new[old_idx] = new_idx
                    new_idx += 1
            cased_words = [w for w in cased_words if w != "_"]
            sent_id = [sent_id[i] for i in sorted(old_to_new.keys())]
            deprel = [deprel[i] for i in sorted(old_to_new.keys())]
            heads = [heads[i] for i in sorted(old_to_new.keys())]
            speakers = [speakers[i] for i in sorted(old_to_new.keys())]
            try:
                span_clusters = [
                    [(old_to_new[start], old_to_new[end - 1] + 1) for start, end in cluster]
                    for cluster in span_clusters
                ]
            except (KeyError, TypeError) as _: # two errors, either end-1 = -1, or start/end is None
                warnings.warn("Somehow, we are still coreffering to a zero. This is likely due to multiple zeros on top of each other. We are giving up.")
                continue
            word_clusters = [
                [old_to_new[h] for h in cluster]
                for cluster in word_clusters
            ]
            head2span = [
                (old_to_new[h], old_to_new[s], old_to_new[e - 1] + 1)
                for h, s, e in head2span
            ]

        processed = {
            "document_id": doc_id,
            "cased_words": cased_words,
            "sent_id": sent_id,
            "part_id": idx,
            # "pos": pos,
            "deprel": deprel,
            "head": heads,
            "span_clusters": span_clusters,
            "word_clusters": word_clusters,
            "head2span": head2span,
            "lang": lang,
            "is_zero": is_zero
        }
        if any(speakers):
            processed.update({"speaker": speakers})
        processed_section.append(processed)
    return processed_section

def process_dataset(short_name, coref_output_path, split_test, train_files, dev_files):
    section_names = ('train', 'dev')
    section_filenames = [train_files, dev_files]
    sections = []

    test_sections = []

    for section, filenames in zip(section_names, section_filenames):
        input_file = []
        for load in filenames:
            lang = load.split("/")[-1].split("_")[0]
            print("Ingesting %s from %s of lang %s" % (section, load, lang))
            docs = CoNLL.conll2multi_docs(load, ignore_gapping=False)
            # sections = docs[:10]
            print("  Ingested %d documents" % len(docs))
            if split_test and section == 'train':
                test_section = []
                train_section = []
                for i in docs:
                    # reseed for each doc so that we can attempt to keep things stable in the event
                    # of different file orderings or some change to the number of documents
                    split_random = Random(i.sentences[0].doc_id + i.sentences[0].text)
                    if split_random.random() < split_test:
                        test_section.append((i, i.sentences[0].doc_id, lang))
                    else:
                        train_section.append((i, i.sentences[0].doc_id, lang))
                if len(test_section) == 0 and len(train_section) >= 2:
                    idx = split_random.randint(0, len(train_section) - 1)
                    test_section = [train_section[idx]]
                    train_section = train_section[:idx] + train_section[idx+1:]
                print("  Splitting %d documents from %s for test" % (len(test_section), load))
                input_file.extend(train_section)
                test_sections.append(test_section)
            else:
                for i in docs:
                    input_file.append((i, i.sentences[0].doc_id, lang))
        print("Ingested %d total documents" % len(input_file))
        sections.append(input_file)

    if split_test:
        section_names = ('train', 'dev', 'test')
        full_test_section = []
        for filename, test_section in zip(filenames, test_sections):
            # TODO: could write dataset-specific test sections as well
            full_test_section.extend(test_section)
        sections.append(full_test_section)


    output_filenames = []
    for section_data, section_name in zip(sections, section_names):
        converted_section = process_documents(section_data, augment=(section_name=="train"))

        os.makedirs(coref_output_path, exist_ok=True)
        output_filenames.append("%s.%s.json" % (short_name, section_name))
        output_filename = os.path.join(coref_output_path, output_filenames[-1])
        with open(output_filename, "w", encoding="utf-8") as fout:
            json.dump(converted_section, fout, indent=2)
    return output_filenames

def get_dataset_by_language(coref_input_path, langs):
    conll_path = os.path.join(coref_input_path, "CorefUD-1.3-public", "data")
    train_filenames = []
    dev_filenames = []
    for lang in langs:
        train_filenames.extend(glob.glob(os.path.join(conll_path, "*%s*" % lang, "*train.conllu")))
        dev_filenames.extend(glob.glob(os.path.join(conll_path, "*%s*" % lang, "*dev.conllu")))
    train_filenames = sorted(train_filenames)
    dev_filenames = sorted(dev_filenames)
    return train_filenames, dev_filenames

def main(args=None):
    paths = get_default_paths()
    parser = argparse.ArgumentParser(
        prog='Convert UDCoref Data',
    )
    parser.add_argument('--split_test', default=None, type=float, help='How much of the data to randomly split from train to make a test set')
    parser.add_argument('--output_directory', default=None, type=str, help='Where to output the data (defaults to %s)' % paths['COREF_DATA_DIR'])

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--directory', type=str, help="the name of the subfolder for data conversion")
    group.add_argument('--project', type=str, help="Look for and use a set of datasets for data conversion - Slavic or Hungarian")
    group.add_argument('--languages', type=str, help="Only use these specific languages from the coref directory")

    args = parser.parse_args(args=args)
    coref_input_path = paths['COREF_BASE']
    coref_output_path = args.output_directory if args.output_directory else paths['COREF_DATA_DIR']

    if args.languages:
        langs = args.languages.split(",")
        project = "_".join(langs)
        train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
    elif args.project:
        if args.project == 'baltoslavic':
            project = "baltoslavic_udcoref"
            langs = ('Polish', 'Russian', 'Czech', 'Old_Church_Slavonic', 'Lithuanian')
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'hungarian':
            project = "hu_udcoref"
            langs = ('Hungarian',)
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'gerrom':
            project = "gerrom_udcoref"
            langs = ('Catalan', 'English', 'French', 'German', 'Norwegian', 'Spanish')
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'germanic':
            project = "germanic_udcoref"
            langs = ('English', 'German', 'Norwegian')
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'norwegian':
            project = "norwegian_udcoref"
            langs = ('Norwegian',)
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'turkish':
            project = "turkish_udcoref"
            langs = ('Turkish',)
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'korean':
            project = "korean_udcoref"
            langs = ('Korean',)
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'hindi':
            project = "hindi_udcoref"
            langs = ('Hindi',)
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'ancient_greek':
            project = "ancient_greek_udcoref"
            langs = ('Ancient_Greek',)
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
        elif args.project == 'ancient_hebrew':
            project = "ancient_hebrew_udcoref"
            langs = ('Ancient_Hebrew',)
            train_filenames, dev_filenames = get_dataset_by_language(coref_input_path, langs)
    else:
        project = args.directory
        conll_path = os.path.join(coref_input_path, project)
        if not os.path.exists(conll_path) and os.path.exists(project):
            conll_path = args.directory
        train_filenames = sorted(glob.glob(os.path.join(conll_path, f"*train.conllu")))
        dev_filenames = sorted(glob.glob(os.path.join(conll_path, f"*dev.conllu")))
    return process_dataset(project, coref_output_path, args.split_test, train_filenames, dev_filenames)

if __name__ == '__main__':
    main()
