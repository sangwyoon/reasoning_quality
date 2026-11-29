"""Fix-pass X2b: clean_response keeps content lead-ins and rejects editor meta-text."""
import pytest

import semantic_edits as S


@pytest.mark.parametrize("text,source", [
    ("Rewritten as a product:\n$$x(x+1)$$", "Expand the expression."),
    ("OK, the two cases are:\nx>0 and x<0", "Split into cases."),
    ("The revised statement is:\nP does not imply Q", "We negate the claim."),
    ("Inverted, the matrix becomes:\n$$M$$", "Take the matrix."),
    ("Here are the two scenarios to consider:\nCase A gives 3 and Case B gives 4.", "Consider two."),
])
def test_content_lead_ins_are_kept(text, source):
    assert S.clean_response(text, source=source) == text
    assert S.clean_response(text) == text


@pytest.mark.parametrize("text", [
    "Here is the paraphrased sentence: Therefore x equals 2.",
    "**Paraphrased:**\nTherefore x equals 2.",
    "Paraphrase: Therefore x equals 2.",
    "Therefore x equals 2.\n\nNote: I changed the operator.",
    "Therefore x equals 2.\n\nI replaced the plus with a minus.",
])
def test_editor_meta_text_raises_edit_error(text):
    with pytest.raises(S.EditError):
        S.clean_response(text, source="So x is 2.")
    with pytest.raises(S.EditError):
        S.clean_response(text)


def test_meta_shapes_present_in_the_source_are_not_rejected():
    source = "Note: the sum is 3."
    assert S.clean_response("Paraphrase: the sum is 3.", source="Paraphrase: sum is 3.") \
        == "Paraphrase: the sum is 3."
    para = "Step one.\n\nNote: this holds."
    assert S.clean_response(para, source=para) == para


def test_make_llm_edit_surfaces_meta_text_as_edit_error():
    edit = S.make_llm_edit(lambda prompt: "Paraphrase: Therefore x equals 2.", "Rewrite:")
    with pytest.raises(S.EditError):
        edit("So x is 2.")


def test_plain_label_with_newline_is_still_a_stripped_preamble():
    assert S.clean_response("Paraphrased:\nTherefore x equals 2.", source="So x is 2.") == "Therefore x equals 2."
