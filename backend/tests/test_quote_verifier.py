"""Unit tests for verbatim quote verification and excerpt offset recomputation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.checker_agent import build_text_excerpt, verify_quote_in_text
from app.schemas.models import VerifiedQuote


def test_exact_quote_verification():
    source = (
        "Heat stress during grain filling significantly reduced wheat grain weight by 18% "
        "across irrigated field trials in Punjab."
    )
    ok, start, end, matched = verify_quote_in_text(
        "Heat stress during grain filling significantly reduced wheat grain weight by 18%",
        source,
    )
    assert ok is True
    assert start == 0
    assert matched == source[start:end]


def test_fuzzy_whitespace_and_smart_quote_verification():
    source = (
        "In this randomized controlled trial, “vitamin D supplementation”\n"
        "did not   significantly lower type 2 diabetes incidence (HR 0.88, p = 0.12)."
    )
    quote = 'In this randomized controlled trial, "vitamin D supplementation" did not significantly lower type 2 diabetes incidence'
    ok, start, end, matched = verify_quote_in_text(quote, source)
    assert ok is True
    assert start is not None and end is not None
    assert "vitamin D supplementation" in matched


def test_fabricated_quote_rejected():
    source = "Wolbachia-infected mosquitoes reduced dengue hospitalizations by 77% in Yogyakarta."
    ok, start, end, _ = verify_quote_in_text(
        "Wolbachia completely eradicated malaria across South Asia.",
        source,
    )
    assert ok is False
    assert start is None
    assert end is None


def test_build_text_excerpt_recomputes_offsets():
    prefix = "A" * 500 + " "
    target = "Daily vitamin D3 reduced progression to diabetes in prediabetic adults."
    suffix = " " + "B" * 500
    source = prefix + target + suffix

    ok, start, end, matched = verify_quote_in_text(target, source)
    assert ok is True

    q = VerifiedQuote(
        text=matched,
        verified=True,
        status="verified",
        match_start=start,
        match_end=end,
        matched_in="full_text",
        retries_used=0,
    )
    excerpt, updated = build_text_excerpt(source, [q], matched_in="full_text", window_chars=300)
    u = updated[0]
    assert u.match_start is not None and u.match_end is not None
    assert excerpt[u.match_start : u.match_end] == matched
