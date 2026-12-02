"""Tokenizer, stopwords (FR + EN, since the test set mixes both) and a rough language guess."""
from __future__ import annotations

import re
import unicodedata

STOP_FR = set(
    """
    a au aux avec ce ces cet cette dans de des du elle elles en est et eux il ils je la le les leur leurs lui ma mais
    me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une
    vos votre vous y c d j l m n s t etait etre ont sont sont fait comme plus tout tous aussi selon quel quelle quels
    quelles comment pourquoi quoi dont ou cela ca si
    """.split()
)
STOP_EN = set(
    """
    a an and are as at be but by for from has have he her his i in into is it its of on or our she so that the their
    them they this to was we were what when where which who why will with you your does did do say says said about how
    """.split()
)
STOPWORDS = STOP_FR | STOP_EN

_TOKEN = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    # "Détection" and "detection" should be the same token
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def stem(tok: str) -> str:
    # only handles plurals (bridges -> bridge). Tried nothing fancier, it was enough
    return tok[:-1] if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss") else tok


def tokens(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = _TOKEN.findall(fold(text))
    if drop_stopwords:
        toks = [stem(t) for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks


# Function words only, and none that exist in both languages ("a", "on", "son"...).
_FR_MARKERS = set("le la les de des une un est et du au aux que qui dans pour avec pas sur selon elle il ils cette ces sont".split())
_EN_MARKERS = set("the is are and of to in that what does how with for this they he she was by it his her an".split())


def language(text: str) -> str:
    """Counts FR vs EN function words. Very rough (short answers come out 'unknown')
    but it catches Q11, which is what I needed."""
    # first version flagged Q08 because of the English book title, so strip titles/quotes/citations
    text = re.sub(r"\[[^\]]*\]|\*[^*]+\*|«[^»]*»|\"[^\"]*\"|“[^”]*”", " ", text)
    words = _TOKEN.findall(fold(text))
    fr = sum(w in _FR_MARKERS for w in words)
    en = sum(w in _EN_MARKERS for w in words)
    if fr == en:
        return "unknown"
    return "fr" if fr > en else "en"
