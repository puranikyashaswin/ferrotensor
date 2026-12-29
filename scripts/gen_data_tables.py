"""Writes ferrotensor-cli/src/dataprep/tables.rs, the Unicode tables of `ferrotensor data`.

The text normalisation of `ferrotensor data` is the one of DataTrove 0.11.0
(`datatrove.utils.text.simplify_text`), which runs Python's `str.lower`,
`str.strip`, `re`'s `\\s`, `unicodedata.normalize("NFD")` and
`unicodedata.category`, and the `regex` module's `\\p{Nd}`. Each of them has its
own Unicode version, so the tables come from the same Python and the same
`regex` that DataTrove runs on, not from Rust's standard library:

    python -I scripts/gen_data_tables.py > ferrotensor-cli/src/dataprep/tables.rs

with Python 3.14.11 (Unicode 16.0.0), regex 2026.12.31 and datatrove 0.11.0
(for its PUNCTUATION string, Apache-2.0).
"""

import platform
import sys
import unicodedata

import regex
from datatrove.utils.text import PUNCTUATION

CHARS = [chr(i) for i in range(0x110000) if not 0xD800 <= i <= 0xDFFF]


def ranges(codes):
    """Sorted code points as inclusive (first, last) runs."""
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


def emit_ranges(name, doc, codes, per_line=6):
    items = [f"(0x{a:x}, 0x{b:x})," for a, b in ranges(codes)]
    emit(name, doc, "(u32, u32)", items, per_line)


def lower_runs():
    """str.lower() of each single character as (first, last, delta, step) runs; U+0130 apart."""
    pairs = []
    for c in CHARS:
        low = c.lower()
        if low != c and len(low) == 1:
            pairs.append((ord(c), ord(low) - ord(c)))
    runs = []
    for code, delta in pairs:
        if runs:
            first, last, d, step = runs[-1]
            if d == delta and (step in (0, code - last)) and code - last in (1, 2):
                runs[-1] = [first, code, d, code - last]
                continue
        runs.append([code, code, delta, 0])
    return [(a, b, d, s or 1) for a, b, d, s in runs]


def final_sigma_sets():
    """Case-ignorable characters, and cased ones that are not, as str.lower() sees them.

    Python lowers U+03A3 to the final sigma when a cased letter comes before it
    (case-ignorable ones skipped) and none comes after it; which property a
    character has shows in how it lowers a sigma next to it.
    """
    ignorable, cased = [], []
    for c in CHARS:
        before = (c + "\u03a3").lower()[-1] == "\u03c2"
        around = ("A" + c + "\u03a3").lower()[-1] == "\u03c2"
        if before:
            cased.append(ord(c))
        elif around:
            ignorable.append(ord(c))
    return ignorable, cased


# In a decomposition, a mark of combining class 0 ends the run of non-starters that canonical
# ordering sorts. The Rust side keeps such a mark as BREAK, a value above every code point.
BREAK = 0x110000


def ordered(items, run):
    """Canonical ordering with Mn left out: (text out, run left), from a run already open."""
    out, run = [], list(run)

    def flush():
        out.extend(y for _, y in sorted(run, key=lambda r: r[0]))
        run.clear()

    for x in items:
        if x == BREAK:
            flush()
        elif unicodedata.category(chr(x)) == "Mn":
            if not unicodedata.combining(chr(x)):
                flush()
        elif unicodedata.combining(chr(x)):
            run.append((unicodedata.combining(chr(x)), x))
        else:
            flush()
            out.append(x)
    return out, run


def kept_items(full):
    """What the Rust side keeps of a decomposition: no Mn, a BREAK where a run could end."""
    items = []
    for x in map(ord, full):
        if unicodedata.category(chr(x)) != "Mn":
            items.append(x)
        elif not unicodedata.combining(chr(x)):
            # After a starter the run is empty and the break changes nothing.
            if not (items and items[-1] != BREAK and not unicodedata.combining(chr(items[-1]))):
                items.append(BREAK)
    return items


def decompositions():
    """NFD of each character with its nonspacing marks (Mn) left out, Hangul syllables apart."""
    starts = [[], [(6, 0x16FF0)], [(216, 0x1D165)], [(226, 0x1D16D)]]
    out = []
    for c in CHARS:
        if 0xAC00 <= ord(c) <= 0xD7A3:
            continue
        d = unicodedata.normalize("NFD", c)
        if d == c:
            continue
        kept = kept_items(d)
        assert len(kept) <= 3, hex(ord(c))
        full = [ord(x) for x in d]
        assert all(ordered(full, r) == ordered(kept, r) for r in starts), hex(ord(c))
        packed = 0
        for i, x in enumerate(kept):
            packed |= x << (21 * i)
        out.append((ord(c), packed))
    return out


def main():
    special = [c for c in CHARS if len(c.lower()) != 1]
    assert special == ["\u0130"] and "\u0130".lower() == "i\u0307", special
    ignorable, cased = final_sigma_sets()
    decimal = [ord(c) for c in CHARS if regex.match(r"\p{Nd}", c)]
    space = [ord(c) for c in CHARS if c.isspace()]
    mn = [ord(c) for c in CHARS if unicodedata.category(c) == "Mn"]
    non_starter = [ord(c) for c in CHARS if unicodedata.combining(c)]
    spacing = [
        (ord(c), unicodedata.combining(c))
        for c in CHARS
        if unicodedata.combining(c) and unicodedata.category(c) != "Mn"
    ]
    print("// Generated by scripts/gen_data_tables.py; do not edit.")
    print(
        f"// Python {platform.python_version()} (Unicode {unicodedata.unidata_version}), "
        f"regex {regex.__version__}, PUNCTUATION of datatrove 0.11.0 "
        "(Copyright The HuggingFace Team, Apache-2.0)."
    )
    print()
    items = [f"(0x{a:x}, 0x{b:x}, {d}, {s})," for a, b, d, s in lower_runs()]
    emit(
        "LOWER",
        "`str.lower` of one character: `(first, last, delta, step)`, every `step`-th code point from `first` to `last` moves by `delta`.",
        "(u32, u32, i32, u32)",
        items,
        4,
    )
    emit_ranges("CASE_IGNORABLE", "Characters that the final-sigma rule of `str.lower` skips.", ignorable)
    emit_ranges("CASED", "Cased characters that are not case-ignorable.", cased)
    emit_ranges("DECIMAL", "`\\p{Nd}` of the `regex` module.", decimal)
    emit_ranges("PUNCTUATION", "DataTrove's `PUNCTUATION`: each becomes a space.", [ord(c) for c in set(PUNCTUATION)])
    emit_ranges("WHITESPACE", "`str.isspace`, also `\\s` of `re`.", space)
    emit_ranges("NONSPACING", "General category Mn: left out after NFD.", mn)
    emit_ranges("NON_STARTER", "Canonical combining class above 0: what canonical ordering sorts.", non_starter)
    emit(
        "SPACING_NON_STARTER",
        "Non-starters outside Mn, the ones that stay, with their combining class.",
        "(u32, u8)",
        [f"(0x{a:x}, {b})," for a, b in spacing],
        6,
    )
    emit(
        "DECOMPOSE",
        "NFD without Mn of every character it changes, Hangul syllables apart: up to three code points, 21 bits each, 0 for none and 0x110000 where a mark of class 0 ends a run.",
        "(u32, u64)",
        [f"(0x{a:x}, 0x{b:x})," for a, b in decompositions()],
        5,
    )
    assert sys.version_info >= (3, 14)


main()
