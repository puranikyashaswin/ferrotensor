"""Writes ferrotensor-cli/src/dataprep/english_tables.rs, the rules of English word splitting.

DataTrove 0.11.0 splits English text into words with spaCy's blank English
tokenizer (`spacy.blank("en")`). Its rules are data: prefix, suffix and infix
patterns built from character classes, and special cases. This script takes
them from the spaCy that DataTrove runs on, checks that they have the shape the
Rust side assumes, and writes them out:

    python -I scripts/gen_english_words.py > ferrotensor-cli/src/dataprep/english_tables.rs

with Python 3.14.11 and spaCy 3.8.21 (MIT licence).
"""

import platform
import re

import spacy
from spacy.lang import char_classes as cc
from spacy.lang.en.punctuation import TOKENIZER_INFIXES as INFIXES
from spacy.lang.punctuation import TOKENIZER_PREFIXES as PREFIXES
from spacy.lang.punctuation import TOKENIZER_SUFFIXES as SUFFIXES
from spacy.symbols import ORTH

NLP = spacy.blank("en")
TOK = NLP.tokenizer
CHARS = [chr(i) for i in range(0x110000) if not 0xD800 <= i <= 0xDFFF]
ICON_RULE = "[" + cc._other_symbols + "]"


def literal(rule):
    """The string a rule matches when it is a plain string, else None."""
    out, i = [], 0
    while i < len(rule):
        if rule[i] == "\\":
            assert not rule[i + 1].isalnum(), rule
            out.append(rule[i + 1])
            i += 2
        elif rule[i] in "[](){}*+?|^$.":
            return None
        else:
            out.append(rule[i])
            i += 1
    text = "".join(out)
    assert re.fullmatch(rule, text), rule
    return text


def rust_str(s):
    out = []
    for c in s:
        if c in '"\\':
            out.append("\\" + c)
        elif c.isprintable() and not c.isspace() or c == " ":
            out.append(c)
        else:
            out.append(f"\\u{{{ord(c):x}}}")
    return '"' + "".join(out) + '"'


def ranges(codes):
    out = []
    for c in sorted(codes):
        if out and out[-1][1] + 1 == c:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


def emit(name, doc, kind, items, per_line):
    print(f"/// {doc}")
    print(f"pub(super) static {name}: &[{kind}] = &[")
    for i in range(0, len(items), per_line):
        print("    " + " ".join(items[i : i + per_line]))
    print("];")
    print()


def emit_class(name, doc, member):
    codes = [ord(c) for c in CHARS if member(c)]
    emit(name, doc, "(u32, u32)", [f"(0x{a:x}, 0x{b:x})," for a, b in ranges(codes)], 6)


def affix(rule):
    if rule == ICON_RULE:
        return "Affix::Icon"
    if rule == r"\.\.+":
        return "Affix::Dots"
    if rule == r"\+(?![0-9])":
        return "Affix::PlusNotDigit"
    text = literal(rule)
    assert text, rule
    return f"Affix::Lit({rust_str(text)})"


def main():
    # The compiled patterns are the joined lists, so the lists are the rules.
    assert TOK.prefix_search.__self__.pattern == "|".join("^" + p for p in PREFIXES if p.strip())
    assert TOK.suffix_search.__self__.pattern == "|".join(p + "$" for p in SUFFIXES if p.strip())
    assert TOK.infix_finditer.__self__.pattern == "|".join(p for p in INFIXES if p.strip())
    assert TOK.token_match is None and TOK.url_match is not None and TOK.faster_heuristics
    prefixes = [affix(p) for p in PREFIXES if p.strip()]

    # Suffixes: the plain ones, then those that look behind, which the Rust side spells out.
    *plain, s_plus, s_degree, s_currency, s_units, s_dot, s_upper = [p for p in SUFFIXES if p.strip()]
    assert s_plus == r"(?<=[0-9])\+" and s_degree == r"(?<=°[FfCcKk])\."
    assert s_currency == r"(?<=[0-9])(?:" + cc.CURRENCY + ")"
    assert s_units == r"(?<=[0-9])(?:" + cc.UNITS + ")"
    assert s_upper == r"(?<=[" + cc.ALPHA_UPPER + "][" + cc.ALPHA_UPPER + r"])\."
    suffix_literals = []
    for rule in plain:
        if rule in (ICON_RULE, r"\.\.+"):
            continue
        text = literal(rule)
        assert text, rule
        suffix_literals.append(text)

    i_dots, i_ellipsis, i_icon, i_ops, i_dot, i_comma, i_hyphen, i_colon = [p for p in INFIXES if p.strip()]
    assert (i_dots, i_ellipsis, i_icon) == (r"\.\.+", "…", ICON_RULE)
    assert i_ops == r"(?<=[0-9])[+\-\*^](?=[0-9-])"
    assert i_comma == r"(?<=[{a}]),(?=[{a}])".format(a=cc.ALPHA)
    assert i_hyphen == r"(?<=[{a}0-9])(?:{h})(?=[{a}])".format(a=cc.ALPHA, h=cc.HYPHENS)
    assert i_colon == r"(?<=[{a}0-9])[:<>=/](?=[{a}])".format(a=cc.ALPHA)
    assert i_dot == r"(?<=[{al}{q}])\.(?=[{au}{q}])".format(
        al=cc.ALPHA_LOWER, au=cc.ALPHA_UPPER, q=cc.CONCAT_QUOTES
    )

    rules = {k: [d[ORTH] for d in v] for k, v in TOK.rules.items()}
    for key, parts in rules.items():
        assert "".join(parts) == key, key
    plain_tok = spacy.tokenizer.Tokenizer(
        NLP.vocab,
        rules=None,
        prefix_search=TOK.prefix_search,
        suffix_search=TOK.suffix_search,
        infix_finditer=TOK.infix_finditer,
        url_match=TOK.url_match,
    )
    matcher = []
    for key in sorted(rules):
        if TOK.find_prefix(key) or TOK.find_infix(key) or TOK.find_suffix(key) or " " in key:
            matcher.append((key, [t.text for t in plain_tok(key)]))

    currency = [literal(x) for x in cc.LIST_CURRENCY]
    units = [literal(x) for x in cc.LIST_UNITS]
    hyphens = [literal(x) for x in cc.LIST_HYPHENS]
    print("// Generated by scripts/gen_english_words.py; do not edit.")
    print(f"// Python {platform.python_version()}, spaCy {spacy.__version__} (Copyright ExplosionAI GmbH, MIT).")
    print()
    print("use super::english::Affix;")
    print()
    emit("PREFIXES", "Prefix rules in order; the first that fits at the start is taken.", "Affix", [a + "," for a in prefixes], 6)
    emit("SUFFIX_LITERALS", "Suffixes that are plain strings.", "&str", [rust_str(s) + "," for s in suffix_literals], 10)
    emit("CURRENCY", "Currency signs, a suffix after a digit.", "&str", [rust_str(s) + "," for s in currency], 10)
    emit("UNITS", "Units, a suffix after a digit.", "&str", [rust_str(s) + "," for s in units], 10)
    emit("HYPHENS", "The hyphens of the infix rule, in the order they are tried.", "&str", [rust_str(s) + "," for s in hyphens], 10)
    emit_class("ICONS", "spaCy's other symbols, each a prefix, suffix and infix.", lambda c: re.fullmatch(ICON_RULE, c))
    emit_class("ALPHA", "spaCy's `ALPHA`.", lambda c: re.fullmatch("[" + cc.ALPHA + "]", c))
    emit_class("ALPHA_LOWER", "spaCy's `ALPHA_LOWER`.", lambda c: re.fullmatch("[" + cc.ALPHA_LOWER + "]", c))
    emit_class("ALPHA_UPPER", "spaCy's `ALPHA_UPPER`.", lambda c: re.fullmatch("[" + cc.ALPHA_UPPER + "]", c))
    emit_class("BEFORE_DOT", "What may stand before a suffix `.`.", lambda c: re.compile(s_dot).match(c + ".", 1))
    emit_class("LOWER_OR_QUOTE", "What may stand before an infix `.`.", lambda c: re.compile(i_dot).match(c + ".A", 1))
    emit_class("UPPER_OR_QUOTE", "What may stand after an infix `.`.", lambda c: re.compile(i_dot).match("a." + c, 1))
    emit_class("WORD", "`\\w` of Python's `re`.", lambda c: re.fullmatch(r"\w", c))
    emit_class("DIGIT", "`\\d` of Python's `re`.", lambda c: re.fullmatch(r"\d", c))
    items = []
    for key in sorted(rules):
        items.append(f"({rust_str(key)}, &[{', '.join(rust_str(p) for p in rules[key])}]),")
    emit("SPECIAL_CASES", "Special cases: a string and its tokens, sorted.", "(&str, &[&str])", items, 1)
    items = [f"({rust_str(k)}, &[{', '.join(rust_str(p) for p in pat)}])," for k, pat in matcher]
    emit(
        "MATCHED_CASES",
        "Special cases that affixes can split, with the tokens they are split into.",
        "(&str, &[&str])",
        items,
        1,
    )


main()
