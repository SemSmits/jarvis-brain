import pytest
from app.secrecy import contains_secret


@pytest.mark.parametrize(
    "text",
    [
        "Mijn pincode is 1234",
        "mijn pincode is een twee drie vier",
        "Onthoud dit: het wachtwoord van de wifi is zonnebloem",
        "Wachtwoord: hallo123",
        "4821 is mijn pincode",
        "pincode 4821",
        "Mijn rekening is NL91 ABNA 0417 1643 00",
        "NL91ABNA0417164300",
        "111222333",
        "kaart 4111 1111 1111 1111",
        "sk-ant-api03-abcdefgh",
    ],
)
def test_secrets(text):
    assert contains_secret(text)


@pytest.mark.parametrize(
    "text",
    [
        "Drinkt liever thee dan koffie",
        "Zet de lamp op 40 procent",
        "De trein van 07:38 naar Amersfoort Schothorst",
        "De maan staat op 384.400 kilometer",
        "Hij is geboren op 12-04-2003",
        "Hoe onthoud ik een goed wachtwoord?",
        "Bel me op 06 12345678",
        "Morgen van 09.00 tot 17.30 uur naar stage",
    ],
)
def test_ordinary(text):
    assert not contains_secret(text)
