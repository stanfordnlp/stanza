"""
Keep track of which words have a space after them in the original text

In most languages, there is a space between almost all of the words.
In languages such as Thai, there is only a space between phrases or
sentences, so where the spaces are is useful information for a model.
"""

class SpacedWord(str):
    """
    A word which knows if there is a space after it

    Otherwise the same as the str, so a sentence with these can be used
    anywhere the text of a sentence is used, and removing words from a
    sentence keeps the spaces of the remaining words.
    """
    def __new__(cls, text, space_after):
        word = super().__new__(cls, text)
        word.space_after = space_after
        return word

def has_real_spaces(doc):
    """
    Whether the tokens of this Document know where the spaces were in the text

    If there is no SpaceAfter=No, such as in pretokenized text or most
    NER datasets, each token looks as if there is a space after it.
    The last token of a sentence is not checked, as it does not have a
    space after it if it is at the end of the text.
    """
    return any(not token.spaces_after for sentence in doc.sentences for token in sentence.tokens[:-1])

def add_real_spaces(doc, data, from_token=False, will_reverse=False):
    """
    Turn the text of each word in data into a SpacedWord, if the doc knows where the spaces were

    data: a list of sentences, each a list of words, each a list of fields with the text first.
      The sentences and words are the same as in doc.
    from_token: data has the tokens of each sentence instead of the words, as in NER
    will_reverse: the caller will reverse the words of each sentence after this.
      Each space goes on the word after it instead of the word before it,
      so that it is between the same two words once the sentence is reversed.

    Only the last word of a token can have a space after it, as there are no spaces inside an MWT.
    """
    if not has_real_spaces(doc):
        return
    for sentence, sentence_data in zip(doc.sentences, data):
        if from_token:
            spaces = [bool(token.spaces_after) for token in sentence.tokens]
        else:
            spaces = [word is token.words[-1] and bool(token.spaces_after)
                      for token in sentence.tokens for word in token.words]
        assert len(spaces) == len(sentence_data)
        if will_reverse:
            spaces = [False] + spaces[:-1]
        for word, space_after in zip(sentence_data, spaces):
            word[0] = SpacedWord(word[0], space_after)
