import random
import pytest

from collections import Counter

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

from stanza.models.depparse.transition import dynamic_oracle
from stanza.models.depparse.transition.transitions import ProjectiveRight, NonprojectiveRight, ProjectiveLeft, NonprojectiveLeft, Shift, Finalize
from stanza.models.depparse.transition.state import describe_state, states_from_heads

def test_fix_left_shift():
    # test the result of rearranging a ProjectiveLeft with a single incorrect node
    gold_sequence = [Shift(), Shift(), Shift(), ProjectiveRight("nsubj"), ProjectiveRight("nsubj"), Finalize()]
    result = dynamic_oracle.fix_left_instead_of_shift_right_head(gold_sequence, 2, Shift(), ProjectiveLeft("nsubj"))
    expected = [Shift(), Shift(), ProjectiveLeft("nsubj"), Shift(), ProjectiveRight("nsubj"), Finalize()]
    assert result == expected

    # test when a whole subtree was expected
    # in this case, the 3rd and 4th shift are combined with a dobj
    # after that, word 2 was supposed to be connected with nsubj
    # however, we accidentally connected word 2 to the left earlier instead
    gold_sequence = [Shift(), Shift(), Shift(), Shift(), ProjectiveLeft("dobj"), ProjectiveRight("nsubj"), ProjectiveRight("iobj"), Finalize()]
    result = dynamic_oracle.fix_left_instead_of_shift_right_head(gold_sequence, 2, Shift(), ProjectiveLeft("csubj"))
    expected = [Shift(), Shift(), ProjectiveLeft("csubj"), Shift(), Shift(), ProjectiveLeft("dobj"), ProjectiveRight("iobj"), Finalize()]
    assert result == expected

def test_fix_right_shift():
    gold_sequence = [Shift(), Shift(), Shift(), ProjectiveRight("nsubj"), ProjectiveRight("dobj"), Finalize()]
    result = dynamic_oracle.fix_right_instead_of_shift_right_head(gold_sequence, 2, Shift(), ProjectiveRight("csubj"))
    # if we attach the first node to the wrong head, we can still finish the parse
    # without making any further errors
    # the PR(nsubj) is attaching node 2 to node 3
    expected = [Shift(), Shift(), ProjectiveRight("csubj"), Shift(), ProjectiveRight("nsubj"), Finalize()]
    assert result == expected

def test_fix_shift_right():
    gold_sequence = [Shift(), Shift(), ProjectiveRight("nsubj"), Shift(), ProjectiveLeft("dobj"), Finalize()]
    result = dynamic_oracle.fix_shift_instead_of_right(gold_sequence, 2, ProjectiveRight("nsubj"), Shift())
    expected = [Shift(), Shift(), Shift(), ProjectiveLeft("dobj"), ProjectiveRight("nsubj"), Finalize()]
    assert result == expected

def build_state(heads, words=None):
    """
    A state with gold heads for a sentence, using the 1-indexed heads of each word
    """
    if words is None:
        words = ["w%d" % idx for idx in range(len(heads))]
    return states_from_heads([heads], [["dep"] * len(heads)], [words], [len(heads)])[0]

def apply_gold(state, num_transitions):
    for _ in range(num_transitions):
        state = state.gold_sequence[len(state.transitions)].apply(state)
    return state

# 1 <- 4, 2 <- 3, 3 <- 6, 4 <- 2, 5 <- 3, 6 is the root
CYCLE_HEADS = [4, 3, 6, 2, 3, 0]

# the sequence fix_left_instead_of_shift_right_head would build for
# CYCLE_HEADS after attaching 2 to 1 instead of shifting 3.
# the NPL(dep, 2) would make the cycle 2 -> 1 -> 4 -> 2
CIRCULAR_SEQUENCE = [Shift(), Shift(), NonprojectiveLeft("dep", 1), Shift(), Shift(), NonprojectiveRight("dep", 1),
                     NonprojectiveLeft("dep", 2), Shift(), ProjectiveLeft("dep"), Shift(), ProjectiveRight("dep"), Finalize()]

def test_sequence_is_legal():
    gold_sequence = build_state(CYCLE_HEADS).gold_sequence
    assert dynamic_oracle.sequence_is_legal(gold_sequence)
    assert not dynamic_oracle.sequence_is_legal(CIRCULAR_SEQUENCE)

def test_circular_repair():
    """
    A wrong left attachment moves a subtree, which can make a later NonprojectiveLeft circular

    The gold sequence attaches 2 to 3, 1 to 4, then 4 to 2.  If 2 is
    attached to 1 instead, and the sequence continues with 1 under 4,
    attaching 4 to 2 is a cycle 2 -> 1 -> 4 -> 2.  One of those edges
    can't be built, and which one is ambiguous, so this is not repaired
    """
    state = apply_gold(build_state(CYCLE_HEADS), 2)
    gold_transition = state.gold_sequence[2]
    assert gold_transition == Shift()
    chosen_transition = NonprojectiveLeft("dep", 1)
    assert chosen_transition.is_legal(state)

    assert dynamic_oracle.fix_left_instead_of_shift_right_head(state.gold_sequence, 2, gold_transition, chosen_transition) == (dynamic_oracle.RepairType.CIRCULAR_REPAIR, None)
    repair_type, new_sequence = dynamic_oracle.repair(state, gold_transition, chosen_transition)
    assert repair_type is dynamic_oracle.RepairType.CIRCULAR_REPAIR
    assert new_sequence is None

def test_circular_wrong_head():
    """
    The example in the docstring of fix_left_wrong_relation_wrong_head

    Attaching 3 to 1 instead of 2 puts 3 under 5 by the end of the
    sequence, so attaching 5 to 3 would be the cycle 3 -> 1 -> 4 -> 5 -> 3
    """
    state = build_state([4, 0, 2, 5, 3])
    assert state.gold_sequence == [Shift(), Shift(), Shift(), ProjectiveLeft("dep"), Shift(), NonprojectiveRight("dep", 1),
                                   Shift(), ProjectiveRight("dep"), NonprojectiveLeft("dep", 3), Finalize()]
    state = apply_gold(state, 3)
    assert state.current_heads == [1, 2, 3]
    gold_transition = state.gold_sequence[3]
    chosen_transition = NonprojectiveLeft("dep", 1)
    assert chosen_transition.is_legal(state)

    assert dynamic_oracle.fix_left_wrong_relation_wrong_head(state.gold_sequence, 3, gold_transition, chosen_transition) == (dynamic_oracle.RepairType.CIRCULAR_REPAIR, None)
    circular = state.gold_sequence[:3] + [chosen_transition] + state.gold_sequence[4:]
    with pytest.raises(AssertionError, match=r"circular graph applying NPL\(dep, 3\): 3 -> 1 -> 4 -> 5 -> 3"):
        for transition in circular[3:]:
            state = transition.apply(state)

    # so the mistake is not repaired, and training uses the gold transition
    state = apply_gold(build_state([4, 0, 2, 5, 3]), 3)
    repair_type, new_sequence = dynamic_oracle.repair(state, gold_transition, chosen_transition)
    assert repair_type is dynamic_oracle.RepairType.CIRCULAR_REPAIR
    assert new_sequence is None

def test_circular_error_message():
    """
    Applying a circular NonprojectiveLeft reports the cycle and the sentence
    """
    state = build_state(CYCLE_HEADS, ["a", "b", "c", "d", "e", "f"])
    with pytest.raises(AssertionError, match=r"circular graph applying NPL\(dep, 2\): 2 -> 1 -> 4 -> 2\n.*'a', 'b'"):
        for transition in CIRCULAR_SEQUENCE:
            state = transition.apply(state)

def test_describe_state():
    words = ["a", "b", "c", "d", "e", "f"]
    state = apply_gold(build_state(CYCLE_HEADS, words), 4)
    description = describe_state(state)
    assert "1:a 2:b 3:c 4:d 5:e 6:f" in description
    assert "gold heads: [4, 3, 6, 2, 3, 0]" in description
    assert "transitions applied: [Shift, Shift, Shift, PR(dep)]" in description
    assert "parsed edges (dependent, head): [(2, 3)]" in description

def legal_transitions(state):
    transitions = [Shift(), Finalize(), ProjectiveLeft("dep"), ProjectiveRight("dep")]
    transitions += [NonprojectiveLeft("dep", word) for word in range(1, state.word_position+1)]
    transitions += [NonprojectiveRight("dep", head) for head in state.current_heads[:-1]]
    return [transition for transition in transitions if transition.is_legal(state)]

def random_heads(rng, num_words):
    """
    Random 1-indexed heads for num_words words, forming a tree with one root
    """
    order = list(range(1, num_words+1))
    rng.shuffle(order)
    heads = [0] * (num_words + 1)
    # each word after the first attaches to a word earlier in the order, so there are no cycles
    for idx, word in enumerate(order[1:], start=1):
        heads[word] = order[rng.randrange(idx)]
    return heads[1:]

def test_random_mistakes():
    """
    Make random mistakes while following the oracle, and check every transition applied is legal
    """
    rng = random.Random(1234)
    repairs = Counter()
    for _ in range(2000):
        state = build_state(random_heads(rng, rng.randint(3, 12)))
        while len(state.transitions) == 0 or not isinstance(state.transitions[-1], Finalize):
            gold_transition = state.gold_sequence[len(state.transitions)]
            chosen_transition = rng.choice(legal_transitions(state)) if rng.random() < 0.3 else gold_transition
            repair_type, new_sequence = dynamic_oracle.repair(state, gold_transition, chosen_transition)
            repairs[repair_type] += 1
            if new_sequence is not None:
                state = state._replace(gold_sequence=new_sequence)
                transition = chosen_transition
            else:
                transition = gold_transition
            assert transition.is_legal(state), describe_state(state)
            state = transition.apply(state)
    # the random mistakes should exercise the repairs which can be circular,
    # including some which are
    assert repairs[dynamic_oracle.RepairType.LEFT_WRONG_RELATION_WRONG_HEAD] > 0
    assert repairs[dynamic_oracle.RepairType.LEFT_INSTEAD_OF_SHIFT_RIGHT_HEAD] > 0
    assert repairs[dynamic_oracle.RepairType.CIRCULAR_REPAIR] > 0
