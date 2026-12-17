#!/usr/bin/env python3
"""n4-v6 (tekken) tokenizer: C++ port vs Python reference cross-check.

Truth hierarchy
  1. tiktoken (what mistral-common actually runs)  -- used when importable
  2. RefTekken below: a minimal, independent Python reference (regex module +
     the tiktoken BPE loop, written from scratch) -- always used
  3. the C++ port (src/tokenizer/nemo_tokenizer.*) via the tests/tok_cli.cpp
     driver, which must agree with (2) and, when available, (1).

Run:   make test        (builds build/tok_cli, then runs this file)
  or:  .venv/bin/python tests/test_tokenizer.py
Works under pytest too (test_* functions).  Synthetic text only; the only file
read is tekken.json (path via $NEMO_TEKKEN).
"""
import base64
import json
import os
import random
import struct
import subprocess
import sys
import time
import unicodedata

import regex  # third-party `regex` (needed for \p{..} classes); test-only

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEKKEN = os.environ.get(
    "NEMO_TEKKEN",
    os.path.expanduser(
        "~/Downloads/NemoChonkNano/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL/tekken.json"
    ),
)
CLI = os.path.join(ROOT, "build", "tok_cli")
EXPECTED_VOCAB = 262144


# --------------------------------------------------------------------------
# Reference tokenizer (test oracle)
# --------------------------------------------------------------------------
class RefTekken:
    """Minimal tekken reference: ids [0, n_special) are special tokens, ids
    >= n_special are vocab rank + n_special (mistral-common convention)."""

    def __init__(self, path):
        with open(path, "rb") as f:
            d = json.load(f)
        cfg = d["config"]
        self.pattern = cfg["pattern"]
        self.n_special = cfg["default_num_special_tokens"]
        self.vocab_size = cfg["default_vocab_size"]
        inner = self.vocab_size - self.n_special
        vocab = d["vocab"][:inner]
        assert [v["rank"] for v in vocab] == list(range(len(vocab)))
        self.id2bytes = [base64.b64decode(v["token_bytes"]) for v in vocab]
        self.ranks = {b: i for i, b in enumerate(self.id2bytes)}
        assert len(self.ranks) == len(self.id2bytes)
        self.specials = [s["token_str"] for s in d["special_tokens"]][: self.n_special]
        self.pat = regex.compile(self.pattern)

    def bpe(self, piece: bytes):
        """tiktoken's byte_pair_merge: repeatedly merge the adjacent pair whose
        concatenation has the lowest rank (leftmost on ties)."""
        INF = float("inf")
        parts = list(range(len(piece) + 1))  # boundaries

        def rank_at(i):  # rank of parts[i]..parts[i+2]
            if i + 2 >= len(parts):
                return INF
            return self.ranks.get(piece[parts[i] : parts[i + 2]], INF)

        r = [rank_at(i) for i in range(len(parts) - 1)]
        while True:
            m = min(range(len(r)), key=lambda i: (r[i], i), default=None)
            if m is None or r[m] == INF:
                break
            del parts[m + 1]
            del r[m + 1]
            r[m] = rank_at(m)
            if m > 0:
                r[m - 1] = rank_at(m - 1)
        return [self.ranks[piece[parts[i] : parts[i + 1]]] for i in range(len(parts) - 1)]

    def pieces(self, text):
        return self.pat.findall(text)

    def encode(self, text, add_special=False):
        out = [1] if add_special else []  # <s>
        for p in self.pieces(text):
            b = p.encode("utf-8")
            if b in self.ranks:  # whole-piece fast path (tiktoken does this too)
                out.append(self.ranks[b] + self.n_special)
            else:
                out.extend(r + self.n_special for r in self.bpe(b))
        return out

    def decode_bytes(self, ids, keep_special=False):
        out = bytearray()
        for i in ids:
            if i < self.n_special:
                if keep_special:
                    out += self.specials[i].encode()
            else:
                out += self.id2bytes[i - self.n_special]
        return bytes(out)


_REF = None
_TIK = None


def ref():
    global _REF
    if _REF is None:
        _REF = RefTekken(TEKKEN)
    return _REF


def tik():
    """tiktoken Encoding built exactly like mistral-common's Tekkenizer, or None."""
    global _TIK
    if _TIK is None:
        try:
            import tiktoken
        except ImportError:
            _TIK = False
            return None
        r = ref()
        _TIK = tiktoken.Encoding(
            name="tekken-n4v6",
            pat_str=r.pattern,
            mergeable_ranks=r.ranks,
            special_tokens={},
        )
    return _TIK or None


def tik_encode(text):
    t = tik()
    return [i + ref().n_special for i in t.encode_ordinary(text)]


# --------------------------------------------------------------------------
# C++ driver
# --------------------------------------------------------------------------
def build_cli():
    subprocess.run(["make", "-s", "build/tok_cli"], cwd=ROOT, check=True)


def run_cli(inputs):
    """inputs: list[bytes]. Returns (header dict, list of per-input dicts)."""
    payload = b"".join(struct.pack("<I", len(b)) + b for b in inputs)
    p = subprocess.run([CLI, TEKKEN], input=payload, capture_output=True, check=True)
    lines = p.stdout.decode("ascii").split("\n")
    hdr = dict(kv.split("=") for kv in lines[0].split())
    hdr = {k: int(v) for k, v in hdr.items()}
    res = []
    for ln in lines[1 : 1 + len(inputs)]:
        ids_s, dec_hex, det, first_special = ln.split("\t")
        res.append(
            {
                "ids": [int(x) for x in ids_s.split()] if ids_s else [],
                "dec": bytes.fromhex(dec_hex),
                "det": det == "1",
                "first_special": int(first_special),
            }
        )
    assert len(res) == len(inputs)
    return hdr, res, p.stderr.decode()


# --------------------------------------------------------------------------
# Corpora (all synthetic)
# --------------------------------------------------------------------------
FIXED = {
    "empty": "",
    "english": (
        "The quick brown fox jumps over the lazy dog. It's a well-known pangram; "
        "they're used to test fonts, keyboards, and (apparently) tokenizers!\n\n"
        "Section 2.1 -- \"Quotes\", 'apostrophes', e-mail: someone@example.com, "
        "URL https://example.org/a/b?c=d&e=f#g.\nI'M SHOUTING. CamelCaseWords "
        "and snake_case_words, HTTPServerError, iPhone, McDonald's."
    ),
    "romanian": (
        "Știința și tehnologia în România: învățământul superior, cercetarea "
        "și inovarea. Țara are o istorie bogată; mâine vom vizita Brașovul, "
        "Iașiul și Timișoara. ĂÂÎȘȚ ăâîșț. Variante cu sedilă: ş ţ Ş Ţ. "
        "„Ghilimele românești” și «altele»."
    ),
    "cjk": (
        "人工智能正在改变世界。我们今天学习自然语言处理。\n"
        "東京は日本の首都です。ひらがな、カタカナ、漢字を混ぜた文章。\n"
        "한국어 문장도 테스트합니다. 안녕하세요!\n全角数字１２３４５と全角英字ＡＢＣ。"
    ),
    "digits": (
        "1 12 123 1234 12345 123456 1234567 12345678901234567890 "
        "3.14159 -42 +7 1,000,000 1e10 0x1F 2026-12-17 10:30:59 "
        "٣٤٥٦ ०१२३ ⅫⅣ ²³ ½ 1st 2nd 3rd 4th v1.2.3 $100.00 50%"
    ),
    "emoji": (
        "Hello 👋 world 🌍! Family: 👨‍👩‍👧‍👦, flags: 🇷🇴🇯🇵🇺🇸, skin: 👍🏽👍🏿, "
        "keycap: 1️⃣ #️⃣, heart: ❤️‍🔥, 🤖🦀🐍 and text-after😀😀😀."
    ),
    "whitespace": (
        "a  b   c\t\td\n\ne\r\nf \n g  \n\n  h\u00a0i\u3000j\u2028k   \n"
        "trailing spaces   \n\n\n   \t \r\n\r\n  "
    ),
    "code": (
        "def f(x: int) -> int:\n    return x ** 2  # square\n\n"
        "for (int i = 0; i < n; ++i) { a[i] = b[i] + c[i]; }\n"
        "<html><body class=\"x\">&nbsp;</body></html>\n"
        "    \n\t\tif (a && b || !c) {/* comment */}\n//path/to/file.cpp\r\n"
    ),
    "marks": (
        "e\u0301 cafe\u0301 \u0301start \u0301\u0302\u0303x A\u0308B "
        "नमस्ते दुनिया ภาษาไทย العربية مرحبا עברית ελληνικά Ελληνικά ПРИВЕТ мир Ǆǅǆ ǅungla"
    ),
    "specials_as_text": "[INST] hello [/INST] <s> </s> [THINK]x[/THINK]",
    "punct_newlines": "!!!\n\n???///\r\n...\n- item\n- item2\n:-)\n",
    "long_letters": "a" * 3000,
    "long_spaces": " " * 2000 + "x" + "\n" * 500,
    "long_digits": "9" * 1000,
    "long_cjk": "的" * 800,
}


def vocab_alphabet():
    """Characters occurring in the vocab's decodable tokens (sorted list)."""
    chars = set()
    for b in ref().id2bytes:
        try:
            chars.update(b.decode("utf-8"))
        except UnicodeDecodeError:
            pass
    return sorted(chars)


def unicode_version_split():
    """Code points where Python `regex` (newer Unicode) and tiktoken disagree on
    any class used by the pattern."""
    t = tik()
    if t is None:
        return set()
    allc = "".join(chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000)
    diff = set()
    for cls in [r"\p{L}", r"\p{N}", r"\p{M}", r"\p{Lu}", r"\p{Ll}", r"\p{Lt}", r"\p{Lm}", r"\p{Lo}", r"\s"]:
        import tiktoken

        e = tiktoken.Encoding(name="probe", pat_str=cls,
                              mergeable_ranks={bytes([i]): i for i in range(256)}, special_tokens={})
        a = set(e.decode_bytes(e.encode_ordinary(allc)).decode("utf-8"))
        b = set(regex.findall(cls, allc))
        diff |= a ^ b
    return diff


def random_strings(n=200, seed=1234):
    rng = random.Random(seed)
    alpha = vocab_alphabet()
    excluded = unicode_version_split()
    alpha = [c for c in alpha if c not in excluded and not 0xD800 <= ord(c) < 0xE000]
    toks = []
    for b in ref().id2bytes:
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not (set(s) & excluded):
            toks.append(s)
    ws = [" ", "  ", "\n", "\r\n", "\t", " \n", "\n\n", "\u00a0", "\u3000"]
    out = []
    for k in range(n):
        parts = []
        for _ in range(rng.randint(1, 40)):
            mode = rng.random()
            if mode < 0.45:
                parts.append(rng.choice(toks))
            elif mode < 0.8:
                parts.append("".join(rng.choice(alpha) for _ in range(rng.randint(1, 6))))
            elif mode < 0.9:
                parts.append(rng.choice(ws))
            else:
                parts.append(str(rng.randint(0, 10 ** rng.randint(1, 12))))
        out.append("".join(parts))
    return out, len(alpha), len(excluded)


# --------------------------------------------------------------------------
# Shared run (one CLI invocation for everything)
# --------------------------------------------------------------------------
_RUN = None


def all_cases():
    global _RUN
    if _RUN is None:
        build_cli()
        rnd, n_alpha, n_excl = random_strings()
        cases = [(f"fixed:{k}", v) for k, v in FIXED.items()]
        cases += [(f"random:{i}", s) for i, s in enumerate(rnd)]
        t0 = time.time()
        hdr, res, err = run_cli([s.encode("utf-8") for _, s in cases])
        _RUN = dict(cases=cases, hdr=hdr, res=res, stderr=err, cli_s=time.time() - t0,
                    n_alpha=n_alpha, n_excl=n_excl)
    return _RUN


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_vocab_size():
    r = ref()
    assert r.vocab_size == EXPECTED_VOCAB
    assert r.n_special + len(r.id2bytes) == EXPECTED_VOCAB
    hdr = all_cases()["hdr"]
    assert hdr["vocab"] == EXPECTED_VOCAB, hdr
    assert hdr["nspecial"] == r.n_special
    assert hdr["bos"] == r.specials.index("<s>") == 1
    assert hdr["eos"] == r.specials.index("</s>") == 2
    assert hdr["unk"] == r.specials.index("<unk>") == 0
    assert hdr["pad"] == r.specials.index("<pad>")


def test_oracle_matches_tiktoken():
    if tik() is None:
        print("  (tiktoken not installed: skipped)")
        return
    for name, s in all_cases()["cases"]:
        assert ref().encode(s) == tik_encode(s), name


def test_cpp_matches_reference():
    run = all_cases()
    bad = []
    for (name, s), res in zip(run["cases"], run["res"]):
        exp = ref().encode(s)
        if res["ids"] != exp:
            bad.append(name)
    assert not bad, f"{len(bad)} mismatches: {bad[:10]}"


def test_cpp_matches_tiktoken():
    if tik() is None:
        print("  (tiktoken not installed: skipped)")
        return
    run = all_cases()
    for (name, s), res in zip(run["cases"], run["res"]):
        assert res["ids"] == tik_encode(s), name


def test_roundtrip():
    run = all_cases()
    for (name, s), res in zip(run["cases"], run["res"]):
        assert res["dec"] == s.encode("utf-8"), name  # C++ decode(encode(x)) == x
        assert ref().decode_bytes(ref().encode(s)) == s.encode("utf-8"), name


def test_determinism():
    run = all_cases()
    assert all(r["det"] for r in run["res"])  # in-process: encode twice, same ids
    sub = [s.encode() for _, s in run["cases"][:40]]
    _, a, _ = run_cli(sub)
    _, b, _ = run_cli(sub)
    assert [x["ids"] for x in a] == [x["ids"] for x in b]  # across processes


def test_add_special():
    run = all_cases()
    for res in run["res"]:
        assert res["first_special"] == 1  # encode(x, add_special=true)[0] == <s>


def test_specials_not_parsed_from_text():
    # mistral-common encodes user text with special_tokens={} -> "[INST]" is plain text
    res = all_cases()["res"][list(FIXED).index("specials_as_text")]
    assert all(i >= ref().n_special for i in res["ids"])


def test_unicode_version_edge():
    """On code points newer than tiktoken's Unicode tables the C++ port follows
    tiktoken (production truth), not Python's `regex` module."""
    if tik() is None:
        print("  (tiktoken not installed: skipped)")
        return
    excl = sorted(unicode_version_split())
    rng = random.Random(7)
    sample = rng.sample(excl, min(300, len(excl)))
    texts = ["x" + "".join(sample[i : i + 5]) + " 1" for i in range(0, len(sample), 5)]
    # also each split code point in a letter/space/digit context
    texts += [f"ab{c}cd {c}1{c} {c}{c}" for c in sample[:100]]
    assert all(ord(c) > 0x7F for c in sample)
    _, res, _ = run_cli([t.encode() for t in texts])
    for t, r in zip(texts, res):
        assert r["ids"] == tik_encode(t), [hex(ord(c)) for c in t]


TRICKY = [
    " ", " ", "  ", "\t", "\n", "\r", "\r\n", "\u00a0", "\u3000", "\u2028", "\x0b", "\x1c",
    "a", "z", "B", "Q", "\u01c5", "\u02b0", "\u4e2d", "\u0103", "\u0218",  # Ll Lu Lt Lm Lo Romanian
    "\u0301", "\u0903", "\u20dd",  # Mn Mc Me
    "1", "7", "\u0663", "\u00bd", "\u216b", "\uff11",  # Nd No Nl fullwidth
    ".", "/", "!", "'", "_", "-", "\u2014", "\U0001F600", "\u200d", "\ufe0f", "$", "\x00",
]


def test_adversarial_fuzz():
    """3000 short strings over a dense alphabet of the pattern's class
    boundaries (prefix chars, marks, case classes, CR/LF/space mixes, digit
    runs) -- the matcher's backtracking corner cases."""
    rng = random.Random(4242)
    texts = ["".join(rng.choice(TRICKY) for _ in range(rng.randint(1, 24))) for _ in range(3000)]
    _, res, _ = run_cli([t.encode() for t in texts])
    bad = [t for t, r in zip(texts, res) if r["ids"] != ref().encode(t) or r["dec"] != t.encode()]
    assert not bad, f"{len(bad)} mismatches, e.g. {bad[:3]!r}"
    if tik() is not None:
        bad = [t for t, r in zip(texts, res) if r["ids"] != tik_encode(t)]
        assert not bad, f"{len(bad)} tiktoken mismatches, e.g. {bad[:3]!r}"


def test_invalid_utf8_roundtrip():
    """Arbitrary bytes (not valid UTF-8) must not crash and must round-trip."""
    rng = random.Random(99)
    blobs = [bytes(rng.randrange(256) for _ in range(rng.randint(0, 64))) for _ in range(100)]
    blobs += [b"\xff\xfe", b"abc\xc3", b"\xe2\x82", b"\xed\xa0\x80", b"\xc0\xaf", b"ok \xf4\x90\x80\x80 ok"]
    _, res, _ = run_cli(blobs)
    for b, r in zip(blobs, res):
        assert r["dec"] == b and r["det"]


TESTS = [
    test_vocab_size,
    test_oracle_matches_tiktoken,
    test_cpp_matches_reference,
    test_cpp_matches_tiktoken,
    test_roundtrip,
    test_determinism,
    test_add_special,
    test_specials_not_parsed_from_text,
    test_unicode_version_edge,
    test_adversarial_fuzz,
    test_invalid_utf8_roundtrip,
]


def main():
    print(f"tekken.json: {TEKKEN}")
    print(f"python {sys.version.split()[0]}, unicodedata {unicodedata.unidata_version}, "
          f"regex {regex.__version__}, tiktoken {'yes' if tik() else 'NO'}")
    run = all_cases()
    n_tok = sum(len(r["ids"]) for r in run["res"])
    print(f"cases: {len(run['cases'])} ({len(FIXED)} fixed + 200 random); tokens: {n_tok}; "
          f"random alphabet: {run['n_alpha']} chars ({run['n_excl']} Unicode-version-split cps excluded)")
    print("cpp:", run["stderr"].strip().replace("\n", " | "))
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001 -- report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
