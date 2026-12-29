#!/usr/bin/env python3
"""Constrained decoding: GBNF and JSON Schema grammars as token masks. Standard library only.

    /usr/bin/python3 tools/nabi_grammar.py --bench TOKENIZER_DIR    # latency on a real vocabulary
    /usr/bin/python3 tools/nabi_grammar.py --schema schema.json     # print the GBNF

A grammar becomes a byte-level pushdown automaton. Its states (sets of stacks) are interned and
their transitions memoised, so the part of the grammar a text has visited behaves like a DFA:
checking or accepting a token costs a few dictionary lookups per byte.

Two ways to constrain a sampler, both used by tools/nabi_serve.py:

  Matcher.allows(token)   test the sampled token; no vocabulary-sized work at all
  Matcher.mask()          every allowed token of the vocabulary, memoised per state

A mask is computed by walking a trie of the vocabulary. Subtrees that cannot leave a state (most
of the vocabulary inside a JSON string) are taken whole. The first mask of a state can still
take milliseconds; --bench reports first and repeated masks separately.

JSON Schema: generated objects list properties in schema order, and objects that declare
properties are closed unless additionalProperties says otherwise. Both only narrow what the
schema allows. A keyword that cannot be enforced raises SchemaError in strict mode; otherwise it
is dropped and listed in `relaxed`.
"""
import argparse
import gc
import json
import math
import re
import statistics
import sys
import time
from array import array
from pathlib import Path

ALL_BYTES = (1 << 256) - 1
MAX_POSITIONS = 400_000
MAX_REPEAT = 4096
MAX_STATES = 50_000


class GrammarError(ValueError):
    pass


class SchemaError(GrammarError):
    pass


# ---- code points to UTF-8 ----------------------------------------------------------------------

def byte_range(a, b):
    return ((1 << (b - a + 1)) - 1) << a


def utf8_sequences(lo, hi):
    """Sequences of byte ranges that together encode the code points lo..hi, without surrogates."""
    out, todo = [], [(lo, hi)]
    while todo:
        lo, hi = todo.pop()
        if lo > hi:
            continue
        if lo <= 0xDFFF and hi >= 0xD800:
            todo += [(0xE000, hi), (lo, 0xD7FF)]
            continue
        for limit in (0x7F, 0x7FF, 0xFFFF):
            if lo <= limit < hi:
                todo += [(limit + 1, hi), (lo, limit)]
                break
        else:
            for bits in (6, 12, 18):  # align so that each byte's range is independent of the others
                m = (1 << bits) - 1
                if hi > 0x7F and lo & ~m != hi & ~m:
                    if lo & m:
                        todo += [((lo | m) + 1, hi), (lo, lo | m)]
                        break
                    if hi & m != m:
                        todo += [(hi & ~m, hi), (lo, (hi & ~m) - 1)]
                        break
            else:
                a, b = chr(lo).encode(), chr(hi).encode()
                out.append([byte_range(x, y) for x, y in zip(a, b)])
    return out


def negate(ranges):
    out, at = [], 0
    for lo, hi in sorted(ranges):
        if lo > at:
            out.append((at, lo - 1))
        at = max(at, hi + 1)
    if at <= 0x10FFFF:
        out.append((at, 0x10FFFF))
    return out


# ---- GBNF ------------------------------------------------------------------------------------------

LEX = re.compile(r"""(?P<skip>(?:\s|\#[^\n]*)+)|(?P<define>(?P<name>[A-Za-z_][\w-]*)\s*::=)|(?P<ref>[A-Za-z_][\w-]*)
 |(?P<str>"(?:[^"\\\n]|\\.)*")|(?P<cls>\[(?:[^\]\\]|\\.)*\])|(?P<rep>\{\s*\d+\s*(?:,\s*\d*\s*)?\})|(?P<op>[|()*+?.])""",
                 re.X | re.S)
ESCAPE = re.compile(r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|(.))", re.S)


def unescape(text):
    """[(character, was escaped)]"""
    out, i = [], 0
    while i < len(text):
        if text[i] != "\\":
            out.append((text[i], False))
            i += 1
            continue
        m = ESCAPE.match(text, i)
        if not m:
            raise GrammarError(f"bad escape in {text!r}")
        code = m[1] or m[2] or m[3]
        if code:
            if int(code, 16) > 0x10FFFF:
                raise GrammarError(f"bad code point in {text!r}")
            out.append((chr(int(code, 16)), True))
        else:
            out.append(({"n": "\n", "r": "\r", "t": "\t"}.get(m[4], m[4]), True))
        i = m.end()
    return out


def class_ranges(text):
    """The inside of [...] as code point ranges."""
    negated = text.startswith("^")
    chars, ranges, i = unescape(text[negated:]), [], 0
    while i < len(chars):
        lo = hi = ord(chars[i][0])
        if i + 2 < len(chars) and chars[i + 1] == ("-", False):
            hi = ord(chars[i + 2][0])
            i += 2
        if hi < lo:
            raise GrammarError(f"reversed range in [{text}]")
        ranges.append((lo, hi))
        i += 1
    return negate(ranges) if negated else ranges


class Compiler:
    """Rules as positions: kind[p] is END, a byte mask to match, or a rule to call; p + 1 follows."""

    END, BYTES, CALL = range(3)

    def __init__(self, text):
        self.kind, self.arg, self.rules, self.names = [], [], [], {}
        self.classes = {}
        self.tokens = []
        at = 0
        while at < len(text):
            m = LEX.match(text, at)
            if not m:
                raise GrammarError(f"GBNF syntax error at {text[at:at + 30]!r}")
            if m.lastgroup != "skip" and not m["skip"]:
                kind = next(k for k in ("define", "ref", "str", "cls", "rep", "op") if m[k])
                self.tokens.append((kind, m["name"] if kind == "define" else m[kind]))
            at = m.end()
        self.i, defined = 0, set()
        while self.i < len(self.tokens):
            kind, name = self.next()
            if kind != "define":
                raise GrammarError(f"expected 'rule ::=' before {name!r}")
            if name in defined:
                raise GrammarError(f"rule {name!r} is defined twice")
            defined.add(name)
            self.define(self.rule(name), self.alternatives(0))
        missing = set(self.names) - defined
        if "root" not in defined or missing:
            raise GrammarError("undefined rule " + ", ".join(sorted(missing) or ["root"]))
        self.root = self.names["root"]
        self.drop_endless()
        self.check_left_recursion()

    def next(self):
        self.i += 1
        return self.tokens[self.i - 1]

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else ("define", "")

    def rule(self, name=None):
        if name is None or name not in self.names:
            self.rules.append([])
            if name is None:
                return len(self.rules) - 1
            self.names[name] = len(self.rules) - 1
        return self.names[name]

    def define(self, rule, alternatives):
        for seq in alternatives:
            self.rules[rule].append(len(self.kind))
            for kind, arg in seq:
                self.kind.append(kind)
                self.arg.append(arg)
            self.kind.append(self.END)
            self.arg.append(0)
        if len(self.kind) > MAX_POSITIONS:
            raise GrammarError("the grammar is too large")

    def group(self, alternatives):
        if len(alternatives) == 1:
            return alternatives[0]
        r = self.rule()
        self.define(r, alternatives)
        return [(self.CALL, r)]

    def alternatives(self, depth):
        if depth > 200:
            raise GrammarError("groups are nested too deeply")
        out = [[]]
        while True:
            kind, text = self.peek()
            if kind == "define" or text == ")" and kind == "op":
                return out
            self.i += 1
            if kind == "op" and text == "|":
                out.append([])
                continue
            if kind == "str":
                item = [(self.BYTES, 1 << b) for c, _ in unescape(text[1:-1]) for b in self.encode(c)]
            elif kind == "ref":
                item = [(self.CALL, self.rule(text))]
            elif kind == "cls" or text == ".":
                item = self.char_class(text[1:-1] if kind == "cls" else "^")
            elif kind == "op" and text == "(":
                item = self.group(self.alternatives(depth + 1))
                if self.i >= len(self.tokens) or self.next() != ("op", ")"):
                    raise GrammarError("missing )")
            else:
                raise GrammarError(f"nothing to repeat before {text!r}")
            while True:
                kind, text = self.peek()
                if kind == "rep":
                    lo, comma, hi = text[1:-1].replace(" ", "").partition(",")
                    lo, hi = int(lo), int(hi) if hi else None if comma else int(lo)
                elif kind == "op" and text in "*+?":
                    lo, hi = {"*": (0, None), "+": (1, None), "?": (0, 1)}[text]
                else:
                    break
                self.i += 1
                item = self.repeat(item, lo, hi)
            out[-1] += item

    @staticmethod
    def encode(c):
        try:
            return c.encode()
        except UnicodeEncodeError:
            raise GrammarError("surrogates cannot be matched") from None

    def char_class(self, text):
        if text not in self.classes:
            single, alternatives = 0, []
            for lo, hi in class_ranges(text):
                for seq in utf8_sequences(lo, hi):
                    if len(seq) == 1:
                        single |= seq[0]
                    else:
                        alternatives.append([(self.BYTES, m) for m in seq])
            if single:
                alternatives.insert(0, [(self.BYTES, single)])
            if not alternatives:
                raise GrammarError(f"[{text}] matches nothing")
            self.classes[text] = self.group(alternatives)
        return list(self.classes[text])

    def repeat(self, item, lo, hi):
        if hi is not None and hi < lo or max(lo, hi or 0) > MAX_REPEAT:
            raise GrammarError(f"repetition {{{lo},{hi}}} is reversed or above {MAX_REPEAT}")
        if len(item) > 1:
            r = self.rule()
            self.define(r, [item])
            item = [(self.CALL, r)]
        out = item * lo
        if hi is None:
            r = self.rule()
            self.define(r, [item + [(self.CALL, r)], []])
            return out + [(self.CALL, r)]
        tail = []
        for _ in range(hi - lo):  # x{0,n} ::= x x{0,n-1} | nothing
            r = self.rule()
            self.define(r, [item + tail, []])
            tail = [(self.CALL, r)]
        return out + tail

    def drop_endless(self):
        """Remove alternatives that can never be completed, such as an object that requires itself."""
        callers, waiting, done, todo = {}, {}, set(), []
        for r, alts in enumerate(self.rules):
            for start in alts:
                p, calls = start, set()
                while self.kind[p] != self.END:
                    if self.kind[p] == self.CALL:
                        calls.add(self.arg[p])
                    p += 1
                waiting[start] = len(calls)
                for c in calls:
                    callers.setdefault(c, []).append((r, start))
                if not calls:
                    todo.append(r)
        while todo:
            r = todo.pop()
            if r not in done:
                done.add(r)
                for caller, start in callers.get(r, ()):
                    waiting[start] -= 1
                    if not waiting[start]:
                        todo.append(caller)
        if self.root not in done:
            raise GrammarError("the grammar matches no finite text")
        self.rules = [[p for p in alts if not waiting[p]] for alts in self.rules]

    def check_left_recursion(self):
        """A rule that reaches itself without consuming a byte and leaves work behind would grow
        the stack for ever. Plain tail calls are harmless: they push nothing."""
        nullable = set()
        callers = {}
        for r, alts in enumerate(self.rules):
            for p in alts:
                while self.kind[p] == self.CALL:
                    callers.setdefault(self.arg[p], set()).add(r)
                    p += 1
        todo = list(range(len(self.rules)))
        while todo:
            r = todo.pop()
            if r in nullable:
                continue
            for p in self.rules[r]:
                while self.kind[p] == self.CALL and self.arg[p] in nullable:
                    p += 1
                if self.kind[p] == self.END:
                    nullable.add(r)
                    todo += callers.get(r, ())
                    break
        edges, pushing = [[] for _ in self.rules], []
        for r, alts in enumerate(self.rules):
            for p in alts:
                while self.kind[p] == self.CALL:
                    edges[r].append(self.arg[p])
                    if self.kind[p + 1] != self.END:
                        pushing.append((r, self.arg[p]))
                    if self.arg[p] not in nullable:
                        break
                    p += 1
        component = self.components(edges)
        for a, b in pushing:
            if component[a] == component[b]:
                name = next((n for n, r in self.names.items() if component[r] == component[a]), "?")
                raise GrammarError(f"rule {name!r} is left-recursive")

    @staticmethod
    def components(edges):
        """Strongly connected components, Tarjan without recursion."""
        n, order, low, comp, stack, count = len(edges), {}, {}, {}, [], 0
        for start in range(n):
            if start in order:
                continue
            work = [(start, iter(edges[start]))]
            order[start] = low[start] = len(order)
            stack.append(start)
            while work:
                v, it = work[-1]
                for w in it:
                    if w not in order:
                        order[w] = low[w] = len(order)
                        stack.append(w)
                        work.append((w, iter(edges[w])))
                        break
                    if w not in comp:
                        low[v] = min(low[v], order[w])
                else:
                    work.pop()
                    if work:
                        low[work[-1][0]] = min(low[work[-1][0]], low[v])
                    if low[v] == order[v]:
                        while True:
                            w = stack.pop()
                            comp[w] = count
                            if w == v:
                                break
                        count += 1
        return comp


# ---- automaton ------------------------------------------------------------------------------------

class Stack:
    __slots__ = ("pos", "below")

    def __init__(self, pos, below):
        self.pos, self.below = pos, below


class State:
    """accepts: the text so far is complete. next: byte -> State or None, filled when needed."""
    __slots__ = ("stacks", "accepts", "next", "loops", "mask")

    def __init__(self, stacks, accepts):
        self.stacks, self.accepts = stacks, accepts
        self.next, self.loops, self.mask = {}, None, None

    @property
    def finished(self):
        """Nothing can follow."""
        return not self.stacks


class Grammar:
    """A compiled grammar. States cache masks for the most recently used vocabulary."""

    def __init__(self, gbnf):
        c = Compiler(gbnf)
        self.kind, self.arg, self.rules = c.kind, c.arg, c.rules
        self.stacks, self.states = {}, {}
        self.start = self.closure([(p, None) for p in self.rules[c.root]])

    def push(self, pos, below):
        key = pos, id(below)  # `below` stays alive through the value
        s = self.stacks.get(key)
        if s is None:
            s = self.stacks[key] = Stack(pos, below)
        return s

    def closure(self, todo):
        kind, arg, seen, stacks, accepts = self.kind, self.arg, set(), set(), False
        while todo:
            pos, below = todo.pop()
            if (pos, below) in seen:
                continue
            seen.add((pos, below))
            k = kind[pos]
            if k == Compiler.BYTES:
                stacks.add(self.push(pos, below))
            elif k == Compiler.CALL:
                back = below if kind[pos + 1] == Compiler.END else self.push(pos + 1, below)
                todo += [(p, back) for p in self.rules[arg[pos]]]
            elif below is None:
                accepts = True
            else:
                todo.append((below.pos, below.below))
        key = frozenset(stacks), accepts
        state = self.states.get(key)
        if state is None:
            if len(self.states) >= MAX_STATES:  # live states keep what they need
                self.states.clear()
                self.stacks.clear()
                self.start.next.clear()
            state = self.states[key] = State(tuple(stacks), accepts)
        return state

    def step(self, state, byte):
        try:
            return state.next[byte]
        except KeyError:
            todo = [(s.pos + 1, s.below) for s in state.stacks if self.arg[s.pos] >> byte & 1]
            state.next[byte] = new = self.closure(todo) if todo else None
            return new

    def walk(self, state, data):
        for b in data:
            state = self.step(state, b)
            if state is None:
                return None
        return state

    def loops(self, state):
        """Bytes that lead from the state to itself, as a mask."""
        if state.loops is None:
            state.loops = sum(1 << b for b in range(256) if self.step(state, b) is state)
        return state.loops

    def matches(self, data):
        state = self.walk(self.start, data.encode() if isinstance(data, str) else data)
        return state is not None and state.accepts


class Vocab:
    """tokens[id]: the bytes of a token, or None or b"" for one that no grammar may produce.
    eos: ids that end the text; they are allowed where the grammar accepts."""

    def __init__(self, tokens, eos=()):
        self.tokens = [t or None for t in tokens]
        self.eos = tuple(dict.fromkeys(i for i in eos if 0 <= i < len(self.tokens)))
        for i in self.eos:
            self.tokens[i] = None
        order = sorted((t, i) for i, t in enumerate(self.tokens) if t)
        self.ids = array("I", (i for _, i in order))
        # nodes in depth-first order: the last byte, its depth, first token, first token after the subtree
        self.byte, self.depth, self.first, self.own = bytearray(), array("H"), array("I"), array("I")
        path, last = [], b""
        n_tokens = len(order)
        self.end, self.last, self.bytes = array("I"), array("I"), []
        for k, (t, _) in enumerate(order):
            if t == last:
                self.own[path[-1]] += 1
                continue
            common = 0
            for x, y in zip(t, last):
                if x != y:
                    break
                common += 1
            self.close(path, common, k)
            for d in range(common, len(t)):
                path.append(len(self.byte))
                self.byte.append(t[d])
                self.depth.append(d)
                self.first.append(k)
                self.own.append(0)
                self.end.append(0)
                self.last.append(0)
                self.bytes.append(0)
            self.own[path[-1]] = 1
            last = t
        self.close(path, 0, n_tokens)
        self.max_depth = max(self.depth, default=0)

    def close(self, path, keep, k):
        while len(path) > keep:
            n = path.pop()
            self.end[n], self.last[n] = len(self.byte), k
            self.bytes[n] |= 1 << self.byte[n]
            if path:
                self.bytes[path[-1]] |= self.bytes[n]


class Mask:
    """allowed: sorted ids."""
    __slots__ = ("allowed", "set", "others", "vocab")

    def __init__(self, allowed, vocab=None):
        self.vocab = vocab
        self.allowed = array("I", sorted(allowed))
        self.set, self.others = frozenset(self.allowed), None

    def __contains__(self, token):
        return token in self.set

    def __len__(self):
        return len(self.allowed)


    def refused(self, size):
        """The ids below size that are not allowed."""
        if self.others is None:
            self.others = array("I", sorted(set(range(size)) - self.set))
        return self.others


def compute_mask(grammar, vocab, state):
    if state.mask is None or state.mask.vocab is not vocab:
        out = array("I", vocab.eos if state.accepts else ())
        ids, byte, depth, first, own = vocab.ids, vocab.byte, vocab.depth, vocab.first, vocab.own
        end, last, below, step = vocab.end, vocab.last, vocab.bytes, grammar.step
        at, i, n = [state] * (vocab.max_depth + 2), 0, len(byte)
        while i < n:
            d = depth[i]
            here = at[d]
            if not below[i] & ~(here.loops or grammar.loops(here)):  # the subtree never leaves this state
                out += ids[first[i]:last[i]]
                i = end[i]
                continue
            new = here.next[byte[i]] if byte[i] in here.next else step(here, byte[i])
            if new is None:
                i = end[i]
                continue
            at[d + 1] = new
            if own[i]:
                out += ids[first[i]:first[i] + own[i]]
            i += 1
        state.mask = Mask(out, vocab)
    return state.mask


class Matcher:
    """The position of one generated text in a grammar."""

    def __init__(self, grammar, vocab):
        self.grammar, self.vocab, self.state = grammar, vocab, grammar.start

    @property
    def accepts(self):
        return self.state.accepts

    @property
    def finished(self):
        return self.state.finished

    def allows(self, token):
        if self.state.mask is not None and self.state.mask.vocab is self.vocab:
            return token in self.state.mask.set
        if token in self.vocab.eos:
            return self.state.accepts
        data = self.vocab.tokens[token] if 0 <= token < len(self.vocab.tokens) else None
        return bool(data) and self.grammar.walk(self.state, data) is not None

    def accept(self, token):
        """Advance. False, without a change, if the token is not allowed."""
        if token in self.vocab.eos:
            return self.state.accepts
        data = self.vocab.tokens[token] if 0 <= token < len(self.vocab.tokens) else None
        return bool(data) and self.accept_bytes(data)

    def accept_bytes(self, data):
        new = self.grammar.walk(self.state, data)
        if new is None:
            return False
        self.state = new
        return True

    def mask(self):
        return compute_mask(self.grammar, self.vocab, self.state)


class Constraint:
    """A whole reply: free text and grammars in turn. Used for "think first, then JSON" and for tool
    calls that the model may or may not start.

    phases: ("free", trigger, next phase, may end here) and ("grammar", Grammar, next phase or None).
    A free phase ends right after its trigger. A grammar phase that follows one first skips up to 4 line
    breaks. When its text is complete and nothing can follow, the next phase starts, or the reply is finished."""

    def __init__(self, vocab, phases):
        self.vocab, self.phases = vocab, phases
        phase, at, _ = self.enter(0)
        self.state = phase, at, 4  # (phase, bytes of the trigger seen | State, line breaks skipped)

    def enter(self, phase):
        kind, what, *_ = self.phases[phase]
        return phase, 0 if kind == "free" else what.start, 0

    def walk(self, state, data):
        phase, at, skipped = state
        for b in data:
            kind, what, after, *_ = self.phases[phase]
            if kind == "free":
                while at and what[at] != b:  # KMP; triggers are short, so the border is searched for
                    at = next(k for k in range(at - 1, -1, -1) if what[:k] == what[at - k:at])
                at += what[at] == b
                if at == len(what):
                    phase, at, skipped = self.enter(after)
                continue
            new = what.step(at, b)
            if new is None:
                if b != 10 or at is not what.start or skipped >= 4:
                    return None
                skipped += 1
                continue
            at = new
            if at.finished and after is not None:
                phase, at, skipped = self.enter(after)
        return phase, at, skipped

    @property
    def accepts(self):
        phase, at, _ = self.state
        p = self.phases[phase]
        return p[3] if p[0] == "free" else at.accepts

    @property
    def finished(self):
        phase, at, _ = self.state
        return self.phases[phase][0] == "grammar" and at.finished

    def after(self, token):
        """The state after a token, or None if the token is not allowed."""
        if token in self.vocab.eos:
            return self.state if self.accepts else None
        data = self.vocab.tokens[token] if 0 <= token < len(self.vocab.tokens) else None
        if not data:  # control tokens and unused ids
            return None
        return self.walk(self.state, data)

    def allows(self, token):
        return self.after(token) is not None

    def accept(self, token):
        new = self.after(token)
        if new is None:
            return False
        self.state = new
        return True

    def mask(self):
        """Use the cached grammar mask unless a token can span phases or skip line breaks."""
        phase, at, skipped = self.state
        kind, what, after, *_ = self.phases[phase]
        if kind == "free":
            return None
        if after is None and (skipped >= 4 or at is not what.start):
            return compute_mask(what, self.vocab, at)

        # Walk shared prefixes once, retaining the phase and newline budget at each depth.
        v = self.vocab
        states = [self.state] * (v.max_depth + 2)
        out = array("I", v.eos if self.accepts else ())
        i = 0
        while i < len(v.byte):
            d = v.depth[i]
            new = self.walk(states[d], (v.byte[i],))
            if new is None:
                i = v.end[i]
                continue
            states[d + 1] = new
            if v.own[i]:
                out += v.ids[v.first[i]:v.first[i] + v.own[i]]
            i += 1
        return Mask(out)


# ---- JSON Schema to GBNF -----------------------------------------------------------------------------

def literal(text):
    out = []
    for c in text:
        n = ord(c)
        out.append("\\" + c if c in '"\\' else c if 32 <= n < 127 else f"\\u{n:04x}" if n < 0x10000 else f"\\U{n:08x}")
    return '"' + "".join(out) + '"'


def class_text(ranges):
    esc = lambda n: f"\\U{n:08x}"
    return "[" + "".join(esc(a) if a == b else f"{esc(a)}-{esc(b)}" for a, b in ranges) + "]"


def dumps(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except ValueError as e:
        raise SchemaError(f"invalid JSON literal: {e}") from None


WS = r'''ws ::= (" " | "\n" [ \t]{0,20})?'''
BASE = {
    "ws": WS,
    "hex": "hex ::= [0-9a-fA-F]",
    "escape": r'''escape ::= "\\" (["\\/bfnrt] | "u" ([0-9a-cA-CefEF] hex{3} | [dD] [0-7] hex{2} | [dD] [89aAbB] hex{2} "\\u" [dD] [c-fC-F] hex{2}))''',
    "char": r'''char ::= [^"\\\x00-\x1f] | escape''',
    "string": r'''string ::= "\"" char* "\""''',
    "integer": 'integer ::= "-"? ("0" | [1-9] [0-9]{0,17})',
    "number": 'number ::= integer ("." [0-9]{1,17})? ([eE] [-+]? [0-9]{1,2})?',
    "positive": 'positive ::= ("0" | [1-9] [0-9]{0,17}) ("." [0-9]{1,17})? ([eE] [-+]? [0-9]{1,2})?',
    "boolean": 'boolean ::= "true" | "false"',
    "null": 'null ::= "null"',
    "object": 'object ::= "{" ws (string ws ":" ws value ws ("," ws string ws ":" ws value ws)*)? "}"',
    "array": 'array ::= "[" ws (value ws ("," ws value ws)*)? "]"',
    "value": "value ::= object | array | string | number | boolean | null",
    "date": 'date ::= [0-9]{4} "-" ("0" [1-9] | "1" [0-2]) "-" ("0" [1-9] | "1" [0-9] | "2" [0-8])',
    "time": 'time ::= ([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9] ":" [0-5] [0-9] ("." [0-9]{1,6})? '
            '("Z" | [-+] ([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9])',
}
NEEDS = {"escape": ["hex"], "char": ["escape"], "string": ["char"], "number": ["integer"],
         "object": ["ws", "string", "value"], "array": ["ws", "value"],
         "value": ["object", "array", "string", "number", "boolean", "null"]}
TYPES = ("object", "array", "string", "number", "integer", "boolean", "null")
FORMATS = {
    "date": (["date"], "date"), "time": (["time"], "time"), "date-time": (["date", "time"], 'date "T" time'),
    "uuid": (["hex"], 'hex{8} "-" hex{4} "-" hex{4} "-" hex{4} "-" hex{12}'),
}
ANNOTATIONS = {"title", "description", "default", "examples", "example", "deprecated", "readOnly", "writeOnly",
               "$schema", "$id", "$comment", "$defs", "definitions", "$anchor", "discriminator"}
KEYWORDS = {
    "object": {"properties", "required", "additionalProperties"},
    "array": {"items", "prefixItems", "minItems", "maxItems"},
    "string": {"minLength", "maxLength", "pattern", "format"},
    "number": {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"},
    "integer": {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"},
    "boolean": set(), "null": set(),
}
TYPED = {k: t for t, ks in KEYWORDS.items() for k in ks if t != "integer"}


def digits(lo, hi):
    """GBNF for the integers 0 <= lo..hi without leading zeros."""
    alternatives = []

    def same_length(a, b, prefix):
        if not a:
            alternatives.append(prefix)
        elif set(a) == {"0"} and set(b) == {"9"}:
            alternatives.append(f"{prefix} [0-9]{{{len(a)}}}")
        elif a[0] == b[0]:
            same_length(a[1:], b[1:], f'{prefix} "{a[0]}"')
        else:
            n = len(a) - 1
            x, y = int(a[0]), int(b[0])
            if n and a[1:] != "0" * n:
                same_length(a[1:], "9" * n, f'{prefix} "{a[0]}"')
                x += 1
            upper = n and b[1:] != "9" * n
            if x <= y - bool(upper):
                alternatives.append(f"{prefix} [{x}-{y - bool(upper)}]" + (f" [0-9]{{{n}}}" if n else ""))
            if upper:
                same_length("0" * n, b[1:], f'{prefix} "{b[0]}"')
    for n in range(len(str(lo)), len(str(hi)) + 1):
        same_length(str(max(lo, 10 ** (n - 1) if n > 1 else 0)), str(min(hi, 10 ** n - 1)), "")
    return " | ".join(a.strip() for a in alternatives)


def integers(lo, hi):
    top = 10 ** 18 - 1
    lo, hi = max(-top, -top if lo is None else lo), min(top, top if hi is None else hi)
    if lo > hi:
        raise SchemaError("no integer lies within the bounds")
    parts = []
    if lo < 0:
        parts.append(f'"-" ({digits(max(1, -hi), -lo)})')
    if hi >= 0:
        parts.append(digits(max(0, lo), hi))
    return " | ".join(parts)


class SchemaCompiler:
    def __init__(self, schema, strict=True):
        self.schema, self.strict, self.relaxed = schema, strict, []
        self.rules, self.refs, self.used = {}, {}, set()

    # rules

    def base(self, *names):
        for n in names:
            if n not in self.used:
                self.used.add(n)
                self.base(*NEEDS.get(n, ()))
        return names[0] if names else None

    def add(self, body):
        """The name of a rule with this body; equal bodies share one."""
        if body not in self.rules:
            self.rules[body] = f"r{len(self.rules)}"
        return self.rules[body]

    def text(self, root):
        lines = [f"root ::= {root}"] + [f"{n} ::= {b}" for b, n in self.rules.items()]
        lines += [f"{n} ::= {b}" for n, b in self.refs.values()]
        return "\n".join(lines + [BASE[n] for n in BASE if n in self.used]) + "\n"

    def drop(self, path, what):
        if self.strict:
            raise SchemaError(f"{path or '#'}: {what} cannot be enforced")
        self.relaxed.append(f"{path or '#'}: {what}")

    # schemas

    def resolve(self, ref):
        if not isinstance(ref, str) or not ref.startswith("#"):
            raise SchemaError(f"$ref {ref!r}: only references within the schema are supported")
        node = self.schema
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                raise SchemaError(f"$ref {ref!r} does not exist")
        return node

    def visit(self, s, path=""):
        """GBNF expression, safe to use inside a sequence."""
        if path.count("/") > 120:
            raise SchemaError("the schema is nested too deeply")
        if s is True or s == {}:
            return self.base("value")
        if not isinstance(s, dict):
            raise SchemaError(f"{path or '#'}: {'matches nothing' if s is False else 'not a schema'}")
        keys = set(s) - ANNOTATIONS
        if "$ref" in keys:
            self.siblings(keys - {"$ref"}, path)
            ref = s["$ref"]
            if ref not in self.refs:
                target = self.resolve(ref)
                self.refs[ref] = f"ref{len(self.refs)}", None
                self.refs[ref] = self.refs[ref][0], self.visit(target, "")
            return self.refs[ref][0]
        if "allOf" in keys:
            return self.visit(self.merge(s, path), path)
        if "enum" in keys or "const" in keys:
            values = [s["const"]] if "const" in keys else s["enum"]
            if not isinstance(values, list):
                raise SchemaError(f"{path}/enum: not a list")
            if "const" in keys and "enum" in keys:
                values = [v for v in values if any(same(v, e) for e in s["enum"])]
            self.siblings(keys - {"enum", "const", "type"}, path)
            if "type" in keys:
                values = [v for v in values if any(has_type(v, t) for t in self.types(s, path))]
            if not values:
                raise SchemaError(f"{path or '#'}: no value is possible")
            return self.add(" | ".join(literal(dumps(v)) for v in values))
        for key in ("anyOf", "oneOf"):
            if key in keys:
                options = s[key]
                if not isinstance(options, list) or not options:
                    raise SchemaError(f"{path}/{key}: not a list of schemas")
                rest = keys - {key}
                if rest == {"type"}:  # redundant in practice: {"type": "object", "anyOf": [...]}
                    kinds = set(self.types(s, path))
                    if all(self.kinds(o) <= kinds for o in options):
                        rest = set()
                self.siblings(rest, path)
                if key == "oneOf" and not self.disjoint(options):
                    self.drop(path, "oneOf with overlapping branches")
                return self.add(" | ".join(self.visit(o, f"{path}/{key}/{i}") for i, o in enumerate(options)))
        types = self.types(s, path)
        for k in sorted(keys - {"type"}):
            if k not in TYPED:
                self.drop(path, k)
            elif "type" not in keys:
                types = [TYPED[k]] if TYPED[k] in types else types  # {"properties": ...} means an object
        out = [getattr(self, "visit_" + t)(s, path) for t in types]
        return out[0] if len(out) == 1 else self.add(" | ".join(out))

    def siblings(self, keys, path):
        for k in sorted(keys):
            self.drop(path, f"{k} next to $ref, enum or anyOf")

    def types(self, s, path):
        t = s.get("type", list(TYPES))
        t = [t] if isinstance(t, str) else t
        if not isinstance(t, list) or not t or any(x not in TYPES for x in t):
            raise SchemaError(f"{path}/type: {s.get('type')!r}")
        return [x for x in t if not (x == "integer" and "number" in t)]

    def kinds(self, s, depth=0):
        """The JSON types a schema can produce; integers count as numbers."""
        if isinstance(s, dict) and depth < 20:
            if "$ref" in s:
                return self.kinds(self.resolve(s["$ref"]), depth + 1)
            if "const" in s or "enum" in s:
                return {t for v in s.get("enum", [s.get("const")]) for t in TYPES if t != "integer" and has_type(v, t)}
            if "type" in s:
                return {"number" if t == "integer" else t for t in self.types(s, "")}
            for key in ("anyOf", "oneOf"):
                if key in s:
                    return set().union(*(self.kinds(o, depth + 1) for o in s[key]))
            if "properties" in s:
                return {"object"}
        return set(TYPES) - {"integer"}

    def disjoint(self, options):
        def tags(s):
            """{required property: its possible values}"""
            for _ in range(20):
                if not (isinstance(s, dict) and "$ref" in s):
                    break
                s = self.resolve(s["$ref"])
            out = {}
            if isinstance(s, dict) and self.kinds(s) == {"object"}:
                for k, p in (s.get("properties") or {}).items():
                    if k in s.get("required", ()) and isinstance(p, dict) and ("const" in p or "enum" in p):
                        out[k] = {dumps(v) for v in ([p["const"]] if "const" in p else p["enum"])}
            return out
        for i, a in enumerate(options):
            for b in options[:i]:
                if self.kinds(a) & self.kinds(b):
                    x, y = tags(a), tags(b)
                    if not any(k in y and not x[k] & y[k] for k in x):
                        return False
        return True

    def merge(self, s, path):
        """allOf as one schema, if its parts do not constrain the same thing twice."""
        out = {k: v for k, v in s.items() if k != "allOf"}
        if not isinstance(s["allOf"], list):
            raise SchemaError(f"{path}/allOf: not a list of schemas")
        for part in s["allOf"]:
            for _ in range(20):
                if isinstance(part, dict) and "$ref" in part and len(s["allOf"]) + len(set(s) - ANNOTATIONS) > 2:
                    part = self.resolve(part["$ref"])
            if part is True:
                continue
            if not isinstance(part, dict):
                raise SchemaError(f"{path}/allOf: not a list of schemas")
            if "allOf" in part:
                part = self.merge(part, path)
            for k, v in part.items():
                if k in ANNOTATIONS or k not in out or same(out[k], v):
                    out.setdefault(k, v)
                elif k == "required":
                    out[k] = out[k] + [x for x in v if x not in out[k]]
                elif k == "properties" and not any(p in out[k] and not same(out[k][p], v[p]) for p in v):
                    out[k] = {**out[k], **v}
                else:
                    self.drop(path, f"{k} in several branches of allOf")
        return out

    # types

    def visit_boolean(self, s, path):
        return self.base("boolean")

    def visit_null(self, s, path):
        return self.base("null")

    def bounds(self, s, path):
        for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if k in s and (isinstance(s[k], bool) or not isinstance(s[k], (int, float))):
                raise SchemaError(f"{path}/{k}: not a number")
        return tuple(s.get(k) for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"))

    def visit_integer(self, s, path):
        low, high, above, below = self.bounds(s, path)
        lows = [math.ceil(x) for x in (low,) if x is not None] + [math.floor(x) + 1 for x in (above,) if x is not None]
        highs = [math.floor(x) for x in (high,) if x is not None] + [math.ceil(x) - 1 for x in (below,) if x is not None]
        if not lows and not highs:
            return self.base("integer")
        return self.add(integers(max(lows, default=None), min(highs, default=None)))

    def visit_number(self, s, path):
        low, high, above, below = self.bounds(s, path)
        if low == 0 and high is above is below is None:
            return self.base("positive")
        for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if k in s:
                self.drop(path, f"{k} of a number")
        return self.base("number")

    def count(self, s, key, path, default):
        n = s.get(key, default)
        if n is default:
            return n
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise SchemaError(f"{path}/{key}: {n!r}")
        if n > MAX_REPEAT:
            self.drop(path, f"{key} above {MAX_REPEAT}")
            return MAX_REPEAT if key.startswith("min") else default
        return n

    def visit_string(self, s, path):
        lo, hi = self.count(s, "minLength", path, 0), self.count(s, "maxLength", path, None)
        if "pattern" in s:
            try:
                body = PatternCompiler(self).compile(s["pattern"])
            except (GrammarError, re.error, RecursionError) as e:
                self.drop(path, f"pattern {s['pattern']!r} ({e})")
            else:
                if lo or hi is not None or s.get("format") in FORMATS:
                    self.drop(path, "a length or format next to a pattern")
                return self.add(f'"\\"" {body} "\\""')
        if s.get("format") in FORMATS:
            if lo or hi is not None:
                self.drop(path, "a length next to a format")
            names, body = FORMATS[s["format"]]
            self.base(*names)
            return self.add(f'"\\"" {body} "\\""')
        if not lo and hi is None:
            return self.base("string")
        if hi is not None and hi < lo:
            raise SchemaError(f"{path or '#'}: maxLength is below minLength")
        self.base("char")
        return self.add(f'"\\"" char{{{lo},{"" if hi is None else hi}}} "\\""')

    def visit_array(self, s, path):
        self.base("ws")
        lo, hi = self.count(s, "minItems", path, 0), self.count(s, "maxItems", path, None)
        prefix, items = s.get("prefixItems", []), s.get("items", True)
        if not isinstance(prefix, list):
            raise SchemaError(f"{path}/prefixItems: not a list")
        if items is False:
            hi = len(prefix) if hi is None else min(hi, len(prefix))
        if hi is not None and hi < lo:
            raise SchemaError(f"{path or '#'}: maxItems is below minItems")
        if hi == 0:
            return self.add('"[" ws "]"')
        first = [self.visit(p, f"{path}/prefixItems/{i}") for i, p in enumerate(prefix)]
        first = first if hi is None else first[:hi]
        rest = ""
        if hi is None or hi > len(first):
            item = self.visit(items, f"{path}/items")
            if not first:
                more = f'("," ws {item} ws){{{max(0, lo - 1)},{"" if hi is None else hi - 1}}}'
                body = f"{item} ws {more}"
                return self.add(f'"[" ws {body} "]"' if lo else f'"[" ws ({body})? "]"')
            rest = f'("," ws {item} ws){{{max(0, lo - len(first))},{"" if hi is None else hi - len(first)}}}'
        for i in reversed(range(len(first))):
            here = f'{chr(34) + "," + chr(34) + " ws " if i else ""}{first[i]} ws {rest}'
            rest = here if i < lo else f"({here})?"
        return self.add(f'"[" ws {rest} "]"')

    def visit_object(self, s, path):
        self.base("ws")
        properties, required = s.get("properties", {}), s.get("required", [])
        extra = s.get("additionalProperties", not properties and not required)
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise SchemaError(f"{path or '#'}: properties or required has the wrong type")
        properties = {**properties, **{k: True for k in required if k not in properties}}
        if not properties and extra is True:
            return self.base("object")
        pair = lambda key, value: f'{key} ws ":" ws {value} ws'
        # tail[c]: what may follow; c says whether a comma must come first
        tail = {False: "", True: ""}
        if extra is not False:
            key = self.other_key([k for k in properties])
            item = pair(key, self.visit(extra, f"{path}/additionalProperties"))
            tail = {True: self.add(f'("," ws {item})*'), False: self.add(f'({item} ("," ws {item})*)?')}
        for name, sub in reversed(properties.items()):
            item = pair(literal(dumps(name)), self.visit(sub, f"{path}/properties/{name}"))
            skip = lambda c: "" if name in required else f' | {tail[c] or chr(34) * 2}'
            tail = {True: self.add(f'"," ws {item} {tail[True]}{skip(True)}'),
                    False: self.add(f"{item} {tail[True]}{skip(False)}")}
        return self.add(f'"{{" ws {tail[False]} "}}"')

    def other_key(self, names):
        """A string that is none of `names`. It has no escapes, so it cannot spell one of them either."""
        if not names:
            return self.base("string")
        plain = [n for n in names if not re.search(r'["\\\x00-\x1f]', n)]

        def node(group):
            branches, heads = [], {}
            for n in group:
                if n:
                    heads.setdefault(n[0], []).append(n[1:])
            taken = [(ord(c), ord(c)) for c in heads] + [(0, 31), (34, 34), (92, 92)]
            branches.append(f'{class_text(negate(taken))} [^"\\\\\\x00-\\x1f]* "\\""')
            branches += [f"{literal(c)} {node(g)}" for c, g in sorted(heads.items())]
            if "" not in group:
                branches.append('"\\""')
            return self.add(" | ".join(branches))
        return self.add(f'"\\"" {node(plain)}')


def same(a, b):
    """Equality in JSON, where 1 and true differ."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def has_type(v, t):
    if isinstance(v, bool):
        return t == "boolean"
    return {"object": isinstance(v, dict), "array": isinstance(v, list), "string": isinstance(v, str),
            "number": isinstance(v, (int, float)), "integer": isinstance(v, int) or isinstance(v, float) and v == int(v),
            "null": v is None, "boolean": False}[t]


class PatternCompiler:
    """A regular expression without look-around and back-references, for text inside a JSON string."""

    SPECIAL = [(0, 31), (34, 34), (92, 92)]
    SETS = {"DIGIT": [(48, 57)], "WORD": [(48, 57), (65, 90), (95, 95), (97, 122)], "SPACE": [(9, 13), (32, 32)]}

    def __init__(self, schema):
        self.schema = schema

    def compile(self, pattern):
        import re._parser as parser
        tree = list(parser.parse(pattern))
        self.schema.base("char")
        # like re.search: text may come before and after unless anchored
        name = lambda item: str(item[1]) if str(item[0]) == "AT" else ""
        before = "" if tree and name(tree[0]) in ("AT_BEGINNING", "AT_BEGINNING_STRING") else "char*"
        after = "" if tree and name(tree[-1]) in ("AT_END", "AT_END_STRING") else "char*"
        tree = tree[not before:len(tree) - (not after)] if tree else tree
        return f"{before} {self.sequence(tree)} {after}"

    def sequence(self, items):
        return " ".join(self.item(str(op), arg) for op, arg in items) or '""'

    def chars(self, ranges):
        """Characters as they are spelled in JSON."""
        merged = negate(negate(ranges))
        plain = negate(negate(merged) + self.SPECIAL)
        out = [class_text(plain)] if plain else []
        escapes = {8: "b", 9: "t", 10: "n", 12: "f", 13: "r", 34: '"', 92: "\\"}
        for c in [*range(32), 34, 92]:
            if any(a <= c <= b for a, b in merged):
                out.append(literal("\\" + escapes[c] if c in escapes else f"\\u{c:04x}"))
        if not out:
            raise GrammarError("an empty character class")
        return "(" + " | ".join(out) + ")"

    def item(self, op, arg):
        if op == "LITERAL":
            return self.chars([(arg, arg)])
        if op == "NOT_LITERAL":
            return self.chars(negate([(arg, arg)]))
        if op == "ANY":
            return self.chars(negate([(10, 10)]))
        if op == "IN":
            ranges, negated = [], False
            for kind, a in arg:
                kind = str(kind)
                if kind == "NEGATE":
                    negated = True
                elif kind == "LITERAL":
                    ranges.append((a, a))
                elif kind == "RANGE":
                    ranges.append(a)
                elif kind == "CATEGORY":
                    _, *no, name = str(a).split("_")
                    ranges += negate(self.SETS[name]) if no else self.SETS[name]
                else:
                    raise GrammarError(kind.lower())
            return self.chars(negate(ranges) if negated else ranges)
        if op == "BRANCH":
            return "(" + " | ".join(self.sequence(b) for b in arg[1]) + ")"
        if op == "SUBPATTERN" and not arg[1] and not arg[2]:
            return f"({self.sequence(arg[3])})"
        if op in ("MAX_REPEAT", "MIN_REPEAT"):
            lo, hi, sub = arg
            hi = None if str(hi) == "MAXREPEAT" else hi
            if max(lo, hi or 0) > MAX_REPEAT:
                raise GrammarError(f"more than {MAX_REPEAT} repetitions")
            return f"({self.sequence(sub)}){{{lo},{'' if hi is None else hi}}}"
        raise GrammarError(f"unsupported: {op.lower()}")


def schema_to_gbnf(schema, strict=True):
    """(GBNF text, list of dropped keywords)"""
    c = SchemaCompiler(schema, strict)
    try:
        root = c.visit(schema)
    except RecursionError:
        raise SchemaError("the schema is nested too deeply") from None
    except (TypeError, AttributeError) as e:
        raise SchemaError(f"malformed schema: {e}") from None
    return c.text(root), c.relaxed


JSON_OBJECT = {"type": "object"}


# ---- tool calls ------------------------------------------------------------------------------------------

def tools_to_gbnf(tools, parallel=True, opened=False):
    """Qwen's format: <tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call>, once or more.
    opened: <tool_call> has been written already; one call.
    A tool whose function has "strict": true raises SchemaError where others are relaxed."""
    calls, rules, relaxed = [], [], []
    for i, tool in enumerate(tools):
        f = tool["function"]
        parameters = f.get("parameters") or {"type": "object", "properties": {}, "additionalProperties": False}
        c = SchemaCompiler(parameters, bool(f.get("strict")))
        if c.kinds(parameters) != {"object"}:
            parameters = c.schema = {**parameters, "type": "object"} if "type" not in parameters else parameters
            if c.kinds(parameters) != {"object"}:
                raise SchemaError(f"the parameters of {f['name']} are not an object")
        try:
            text = c.text(c.visit(parameters))
        except (RecursionError, TypeError, AttributeError) as e:
            raise SchemaError(f"malformed parameters of {f['name']}: {e}") from None
        relaxed += [f"{f['name']}{x}" for x in c.relaxed]
        # each tool's rules get a prefix; names never occur inside literals unescaped by the lexer
        rules.append(prefix_rules(text, f"t{i}-"))
        calls.append(f'{literal(dumps(f["name"]))} ", \\"arguments\\": " t{i}-root')
    body = '"\\n{\\"name\\": " (' + " | ".join(calls) + ') "}\\n</tool_call>"'
    root = body if opened else f'"<tool_call>" {body}' + (f' ("\\n<tool_call>" {body})*' if parallel else "")
    return f"root ::= {root}\n" + "".join(rules), relaxed


def prefix_rules(text, prefix):
    out, at = [], 0
    while at < len(text):
        m = LEX.match(text, at)
        out.append(prefix + m[0] if m["define"] or m["ref"] else m[0])
        at = m.end()
    return "".join(out)


# ---- latency ------------------------------------------------------------------------------------------------

BENCH_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["name", "email", "age", "tags", "address", "status"],
    "properties": {
        "name": {"type": "string"}, "email": {"type": "string"}, "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 8}, "status": {"enum": ["active", "retired"]},
        "address": {"type": "object", "additionalProperties": False, "required": ["street", "zip"],
                    "properties": {"street": {"type": "string"}, "zip": {"type": "string", "pattern": "^[0-9]{5}$"}}}}}
BENCH_VALUE = {"name": "Ada Lovelace", "email": "ada@example.org", "age": 36, "status": "active",
               "tags": ["mathematics", "analytical engine", "größte Übersicht", "数学"],
               "address": {"street": "12 St James's Square, London", "zip": "10115"}}


def bench(tokenizer, rounds=200):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import nabi_run
    tok = nabi_run.Tokenizer(tokenizer)
    now = time.perf_counter_ns
    size = max([*tok.names, *tok.names_special]) + 1
    control = [i for i, s in tok.names_special.items() if s.startswith("<|") or i in tok.control]
    table = [b"" if i in control else tok.decode_bytes(i) for i in range(size)]
    t = now()
    vocab = Vocab(table, tok.eos[:1])
    result = {"vocab": size, "trie_nodes": len(vocab.byte), "vocab_setup_ms": (now() - t) / 1e6}
    order = list(BENCH_SCHEMA["properties"])
    text = dumps({k: BENCH_VALUE[k] for k in order})
    ids = tok.encode(text)
    t = now()
    gbnf, _ = schema_to_gbnf(BENCH_SCHEMA)
    grammar = Grammar(gbnf)
    gc.collect()
    gc.freeze()  # as the server does: the vocabulary is not worth scanning again
    result["schema_compile_ms"] = (now() - t) / 1e6

    def replay(use_mask):
        times, m = [], Matcher(grammar, vocab)
        for i in ids:
            t = now()
            ok = i in m.mask() if use_mask else m.allows(i)
            ok = ok and m.accept(i)
            times.append((now() - t) / 1e3)
            assert ok, (text, i)
        assert m.accepts
        return times
    first_check = replay(False)
    check = [x for _ in range(rounds) for x in replay(False)]
    first_mask = replay(True)
    mask = [x for _ in range(rounds) for x in replay(True)]
    result["tokens_in_text"] = len(ids)
    for name, times in (("check_first_visit_us", first_check), ("check_us", check),
                        ("mask_first_visit_us", first_mask), ("mask_us", mask)):
        times.sort()
        result[name] = {"p50": round(statistics.median(times), 2), "p99": round(times[int(len(times) * 0.99)], 2),
                        "max": round(times[-1], 2), "mean": round(statistics.fmean(times), 2)}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bench", metavar="TOKENIZER", help="tokenizer.json or its directory")
    g.add_argument("--schema", help="JSON Schema file; prints GBNF")
    ap.add_argument("--relaxed", action="store_true", help="with --schema: drop keywords that cannot be enforced")
    a = ap.parse_args()
    if a.bench:
        print(json.dumps(bench(a.bench), indent=1))
        return
    try:
        text, relaxed = schema_to_gbnf(json.loads(Path(a.schema).read_text()), not a.relaxed)
    except GrammarError as e:
        sys.exit(f"error: {e}")
    for r in relaxed:
        print(f"dropped: {r}", file=sys.stderr)
    print(text, end="")


if __name__ == "__main__":
    main()
