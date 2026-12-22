"""Unit tests for text chunking and email quote/forward stripping."""

from __future__ import annotations

from emorank.chunking import split_into_chunks, strip_email_quotes


def test_split_paragraphs_and_sentences_with_abbreviations() -> None:
    text = (
        "Hi Dr. Smith, thanks for sending v1.2 of the report. "
        "We reviewed e.g. the latency charts and everything looks solid!\n\n"
        "Could you also check the Q4 forecast? Let me know when you have time."
    )
    chunks = split_into_chunks(text)
    assert chunks == [
        "Hi Dr. Smith, thanks for sending v1.2 of the report.",
        "We reviewed e.g. the latency charts and everything looks solid!",
        "Could you also check the Q4 forecast?",
        "Let me know when you have time.",
    ]


def test_strip_quoted_replies_and_attribution() -> None:
    email = (
        "Thanks for the update, I will take care of this today.\n\n"
        "On Mon, Dec 21, 2026 at 10:15 AM Alice <alice@example.com> wrote:\n"
        "> This is completely broken and urgent!\n"
        "> Please fix it right now.\n"
        ">> Older nested quote here.\n"
    )
    cleaned = strip_email_quotes(email)
    assert cleaned == "Thanks for the update, I will take care of this today."

    chunks = split_into_chunks(email, strip_quotes=True)
    assert chunks == ["Thanks for the update, I will take care of this today."]


def test_strip_forwarded_message_banner_and_headers() -> None:
    email = (
        "Passing this along as an FYI—no rush.\n\n"
        "---------- Forwarded message ---------\n"
        "From: Bob <bob@example.com>\n"
        "Date: Tue, Dec 22, 2026 at 9:00 AM\n"
        "Subject: URGENT outage\n"
        "To: Team <team@example.com>\n\n"
        "Everything is on fire!"
    )
    cleaned = strip_email_quotes(email)
    assert cleaned == "Passing this along as an FYI—no rush."


def test_strip_inline_forwarded_header_block() -> None:
    email = (
        "Please see my note above.\n\n"
        "From: Carol <carol@example.com>\n"
        "Sent: Tuesday, December 22, 2026 8:00 AM\n"
        "To: Dan <dan@example.com>\n"
        "Subject: Budget denial\n\n"
        "We must reject your budget request."
    )
    cleaned = strip_email_quotes(email)
    assert cleaned == "Please see my note above."


def test_strip_quotes_only_content_returns_empty() -> None:
    email = "> Only quoted lines here.\n>> Nothing new."
    assert strip_email_quotes(email) == ""
    assert split_into_chunks(email, strip_quotes=True) == []


def test_strip_signatures_and_mobile_footers() -> None:
    email_rfc = (
        "Please find the revised invoice attached for your review.\n\n"
        "-- \n"
        "Sent from my iPhone\n"
        "Alex Rivera | Account Manager"
    )
    assert strip_email_quotes(email_rfc) == "Please find the revised invoice attached for your review."

    email_rule = (
        "The release build passed all checks overnight.\n"
        "_____\n"
        "Confidentiality notice: This email is intended only for the recipient."
    )
    assert strip_email_quotes(email_rule) == "The release build passed all checks overnight."

    email_mobile_only = "Sent from my iPhone"
    assert strip_email_quotes(email_mobile_only) == ""

    email_outlook = "I will follow up with the vendor tomorrow morning.\n\nGet Outlook for iOS"
    assert strip_email_quotes(email_outlook) == "I will follow up with the vendor tomorrow morning."


def test_filter_bare_greetings_and_signoffs_with_tiny_email_fallback() -> None:
    email = (
        "Hi Jordan,\n\n"
        "The updated lease renewal paperwork is ready for your signature.\n\n"
        "Best,\n"
        "Morgan\n\n"
        "Kind regards,\n"
        "Leasing Office"
    )
    chunks = split_into_chunks(email)
    assert chunks == ["The updated lease renewal paperwork is ready for your signature."]

    # Tiny emails with no >=4-word chunks fall back cleanly to all chunks
    assert split_into_chunks("Thanks!") == ["Thanks!"]
    assert split_into_chunks("Approved.") == ["Approved."]
    assert split_into_chunks("Hi Jordan,\n\nThanks!") == ["Hi Jordan,", "Thanks!"]
