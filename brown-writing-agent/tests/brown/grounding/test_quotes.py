"""Tests for the deterministic quote check that guards the LLM judge."""

from brown.grounding.quotes import normalise, quote_in_research

RESEARCH = """ReAct interleaves reasoning traces with task-specific actions. It was introduced by Yao et al. in 2022,
and it improved success rates on ALFWorld by 34% over imitation-learning baselines.
The model’s “thoughts” are written in plain text."""


def test_exact_quote_is_found() -> None:
    assert quote_in_research("It was introduced by Yao et al. in 2022", RESEARCH)


def test_quote_survives_whitespace_case_and_smart_quotes() -> None:
    assert quote_in_research("the MODEL'S \"thoughts\"   are written in plain text", RESEARCH)


def test_near_verbatim_quote_is_found() -> None:
    # One word dropped from a long span still matches.
    assert quote_in_research("improved success rates on ALFWorld by 34% over imitation baselines", RESEARCH)


def test_invented_quote_is_rejected() -> None:
    assert not quote_in_research("ReAct was introduced by Google DeepMind in 2020", RESEARCH)


def test_changed_number_is_rejected_when_rest_is_short() -> None:
    assert not quote_in_research("success rates on ALFWorld by 12%", RESEARCH)


def test_too_short_quote_is_rejected() -> None:
    assert not quote_in_research("ReAct", RESEARCH)


def test_normalise() -> None:
    assert normalise("  A  “B”\n c ") == 'a b c'


def test_long_quote_with_changed_number_is_rejected() -> None:
    # 13 of 14 words match, but the number differs: never accept that as evidence.
    assert not quote_in_research(
        "and it improved success rates on ALFWorld by 43% over imitation-learning baselines", RESEARCH
    )
