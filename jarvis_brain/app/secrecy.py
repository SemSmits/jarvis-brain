"""Recognizes secrets, which are never stored. When in doubt it says yes."""

import re

_WORDS = (
    r"(?:pin(?:code)?|wachtwoord|passwoord|password|passcode|toegangscode|beveiligingscode|"
    r"cvc|cvv|bsn|burgerservicenummer|api[- ]?key|api[- ]?sleutel|rekeningnummer|creditcardnummer)"
)
_PATTERNS = [
    # "mijn pincode is ...", "wachtwoord van de wifi: ..."
    re.compile(rf"\b{_WORDS}\b[^.?!\n]{{0,60}}(?:\bis\b|\bwordt\b|:|=)\s*\S", re.IGNORECASE),
    # "1234 is mijn pincode"
    re.compile(rf"\S\s+is\s+(?:mijn|de|het|m'n|onze)\s+(?:\w+\s+)?{_WORDS}\b", re.IGNORECASE),
    # "pincode 1234"
    re.compile(rf"\b{_WORDS}\b\D{{0,30}}\d{{3,}}", re.IGNORECASE),
    re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\b(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{28,}\b"),
]
_NUMBER = re.compile(r"\b\d(?:[ .-]?\d){7,18}\b")


def _is_bsn(digits: str) -> bool:
    if len(digits) != 9 or digits == "0" * 9:
        return False
    weights = (9, 8, 7, 6, 5, 4, 3, 2, -1)
    return sum(int(d) * w for d, w in zip(digits, weights, strict=True)) % 11 == 0


def _is_card(digits: str) -> bool:
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char) * (2 if position % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def contains_secret(text: str) -> bool:
    if any(pattern.search(text) for pattern in _PATTERNS):
        return True
    numbers = (re.sub(r"\D", "", match.group()) for match in _NUMBER.finditer(text))
    return any(_is_bsn(number) or _is_card(number) for number in numbers)
