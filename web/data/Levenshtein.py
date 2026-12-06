"""Pure-Python port of the `Levenshtein` C package for Pyodide (WASM).

The C extensions (`Levenshtein`, `rapidfuzz`) have no Pyodide builds, so this
module provides the two functions quran-transcript uses:

    * distance(a, b)  — classic Levenshtein edit distance
    * opcodes(a, b)   — python-Levenshtein-compatible opcodes

`opcodes` is a **faithful port of rapidfuzz's algorithm** (which is what
`Levenshtein.opcodes` delegates to in 0.27.x): common prefix/suffix removal,
the Hyrrö 2003 bit-parallel DP matrix with VP/VN bit vectors, rapidfuzz's
`recover_alignment` backtrace, and the same editops→opcodes grouping.
Validated opcode-for-opcode against the C library on:
    * exhaustive pairs over {a, b, space} up to length 4,
    * thousands of random Arabic-phoneme strings (incl. spaces, len 5–140),
    * the real quran-transcript ref/pred example (18:38 case).

Scope: rapidfuzz switches to a Hirschberg divide-and-conquer only for very
large matrices (>= 1 MiB ≈ >1000–2000 chars per side); quran-transcript
explains aya-sized segments, far below that threshold, where the direct
alignment used here is exactly what the C library does.
"""

from typing import NamedTuple


class Opcode(NamedTuple):
    tag: str
    ref_start: int
    ref_end: int
    pred_start: int
    pred_end: int


# ---------------------------------------------------------------------------
# Distance (row DP; identical to the classic Levenshtein definition)
# ---------------------------------------------------------------------------
def distance(a, b) -> int:
    """Levenshtein edit distance (substitution = 1)."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# Hyrrö 2003 bit-parallel matrix (port of rapidfuzz levenshtein_hyrroe2003)
# ---------------------------------------------------------------------------
def _pattern_match(s1):
    pm = {}
    for i, ch in enumerate(s1):
        pm[ch] = pm.get(ch, 0) | (1 << i)
    return pm


def _hyrroe2003(s1, s2):
    """Returns (dist, VP_rows, VN_rows) with one row per s2 character.

    Python ints are arbitrary-width, so rapidfuzz's 64-bit block variants are
    unnecessary; the recurrence is identical.
    """
    n = len(s1)
    if n == 0:
        return len(s2), [], []
    mask_all = (1 << n) - 1
    VP = mask_all
    VN = 0
    mask = 1 << (n - 1)
    dist = n
    pm = _pattern_match(s1)
    VP_rows, VN_rows = [], []
    for ch in s2:
        X = pm.get(ch, 0)
        D0 = (((X & VP) + VP) ^ VP) | X | VN
        HP = (VN | (~(D0 | VP) & mask_all)) & mask_all
        HN = D0 & VP
        if HP & mask:
            dist += 1
        if HN & mask:
            dist -= 1
        HP = ((HP << 1) | 1) & mask_all
        HN = (HN << 1) & mask_all
        VP = (HN | (~(D0 | HP) & mask_all)) & mask_all
        VN = HP & D0
        VP_rows.append(VP)
        VN_rows.append(VN)
    return dist, VP_rows, VN_rows


def _align_editops(s1, s2):
    """rapidfuzz recover_alignment on the VP/VN matrices → editops."""
    dist, VP, VN = _hyrroe2003(s1, s2)
    ops = [None] * dist
    col, row, d = len(s1), len(s2), dist
    while row and col:
        if (VP[row - 1] >> (col - 1)) & 1:
            d -= 1
            col -= 1
            ops[d] = ("delete", col, row)
        else:
            row -= 1
            if row and ((VN[row - 1] >> (col - 1)) & 1):
                d -= 1
                ops[d] = ("insert", col, row)
            else:
                col -= 1
                if s1[col] != s2[row]:
                    d -= 1
                    ops[d] = ("replace", col, row)
    while col:
        d -= 1
        col -= 1
        ops[d] = ("delete", col, row)
    while row:
        d -= 1
        row -= 1
        ops[d] = ("insert", col, row)
    return ops


def _editops(s1, s2):
    """rapidfuzz levenshtein_editops: affix removal + alignment + offsets."""
    n, m = len(s1), len(s2)
    plen = 0
    while plen < min(n, m) and s1[plen] == s2[plen]:
        plen += 1
    slen = 0
    while slen < min(n - plen, m - plen) and s1[n - 1 - slen] == s2[m - 1 - slen]:
        slen += 1
    a, b = s1[plen:n - slen], s2[plen:m - slen]
    if not a or not b:
        if not a:
            return [("insert", plen, plen + j) for j in range(len(b))]
        return [("delete", plen + i, plen) for i in range(len(a))]
    inner = _align_editops(a, b)
    return [(tag, sp + plen, dp + plen) for (tag, sp, dp) in inner]


# ---------------------------------------------------------------------------
# editops → opcodes (same grouping as python-Levenshtein/rapidfuzz)
# ---------------------------------------------------------------------------
def opcodes(a, b):
    """Alignment opcodes identical to python-Levenshtein's `opcodes`.

    Returns ``Opcode(tag, ref_start, ref_end, pred_start, pred_end)`` tuples
    where ``tag`` is one of ``equal``, ``replace``, ``delete``, ``insert``.
    """
    ops = _editops(a, b)
    n, m = len(a), len(b)
    out = []
    prev_src = prev_dst = 0
    i = 0
    while i < len(ops):
        tag, src, dst = ops[i]
        if src > prev_src or dst > prev_dst:
            out.append(Opcode("equal", prev_src, src, prev_dst, dst))
        j = i + 1
        while j < len(ops) and ops[j][0] == tag:
            step_src = 1 if tag != "insert" else 0
            step_dst = 1 if tag != "delete" else 0
            k = j - i
            if (
                ops[j][1] == src + step_src * k
                and ops[j][2] == dst + step_dst * k
            ):
                j += 1
            else:
                break
        cnt = j - i
        end_src = src + cnt if tag in ("replace", "delete") else src
        end_dst = dst + cnt if tag in ("replace", "insert") else dst
        out.append(Opcode(tag, src, end_src, dst, end_dst))
        prev_src, prev_dst = end_src, end_dst
        i = j
    if prev_src < n or prev_dst < m:
        out.append(Opcode("equal", prev_src, n, prev_dst, m))
    return out


def ratio(a, b):
    """python-Levenshtein-style normalized similarity."""
    total = len(a) + len(b)
    return (total - distance(a, b)) / total if total else 1.0
