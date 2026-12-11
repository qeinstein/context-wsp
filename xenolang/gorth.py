"""Gorth: a postfix stack language with glyph operators and quotation combinators.

Semantics that differ from what a reader expects (none of this is written anywhere the model can read):
  * operands are pushed right-hand side first: ``b a ⊖`` computes ``a - b``; ``b a ≺`` tests ``a < b``.
  * calls carry their arity: ``x y f↑2`` calls f(x, y); a named argument is ``v ≔name`` and counts in the arity;
    methods: ``obj y .m↑1`` calls obj.m(y); ``obj .a`` reads an attribute.
  * ``a i ⌷`` indexes (from 0); ``a lo hi step ⌷⌷`` slices (``∅`` for a missing part); ``v a i →⌷`` stores.
  * ``→x`` pops into x, ``⧉`` duplicates, ``⌫`` drops; ``v ⊕→x`` updates x in place.
  * control flow: ``c ⟦ … ⟧ ⇒`` (if), ``c ⟦ … ⟧ ⟦ … ⟧ ⇔`` (if/else, also as an expression), ``⟦ c ⟧ ⟦ … ⟧ ⟲``
    (while), ``xs ⟦ →x … ⟧ ∀`` (for), ``⏎`` return, ``⏏`` return nothing, ``↯`` break, ``↻`` continue, ``⍉`` nothing.
  * ``⟪ f a b ⟫ ⟦ … ⟧ ≝`` defines f(a, b); ``⟦ →y →x … ⟧ λ`` is a lambda of x, y (the last parameter is popped first).
  * comprehensions: ``xs ⟦ →x c ⟧ ⊲`` filters, ``⟦ →x e ⟧ ⊳`` maps, ``⟦ →x … ⟧ ⋙`` flat-maps; ``⋯`` makes the
    result lazy, ``⦙`` makes it a set.
  * every builtin, method, module and common keyword-argument name is a made-up word.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from .core import Vocab, mark

NAME = "gorth"
SEED = 9091
ONSETS, NUCLEI, CODAS = "gkqxzrthwjvc", ["o", "u", "a", "oo", "ua", "ix", "ur", "eo"], "gkrthzqx"
RUNTIME = ""
KWARG_TERMS = ("key", "reverse", "start", "default", "maxsplit", "base", "sep", "end", "flags", "count", "initial")

BIN = {ast.Add: "⊕", ast.Sub: "⊖", ast.Mult: "⊗", ast.Div: "⨸", ast.FloorDiv: "⫽", ast.Mod: "⦼", ast.Pow: "⋆",
       ast.BitAnd: "⋒", ast.BitOr: "⋓", ast.BitXor: "⊻", ast.LShift: "≪", ast.RShift: "≫"}
CMP = {ast.Eq: "≡", ast.NotEq: "≢", ast.Lt: "≺", ast.Gt: "≻", ast.LtE: "≼", ast.GtE: "≽", ast.In: "∈",
       ast.NotIn: "∉", ast.Is: "≣", ast.IsNot: "≭"}
RESERVED: set[str] = set()


class Unsupported(Exception):
    pass


def s_escape(s: str) -> str:
    return "‹" + s.encode("unicode_escape").decode("ascii") + "›"


def defined_names(tree: ast.AST) -> set[str]:
    out = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    out |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    out |= {a.arg for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda)) for a in n.args.args}
    return out


# ------------------------------------------------------------------------------------------------------------ print

class Printer:
    def __init__(self, vocab: Vocab, defined: set[str]):
        self.v, self.defined = vocab, defined
        self.lines: list[str] = []
        self.tmp = 0

    def ident(self, n: str) -> str:
        return n + "_" if n in self.v.to_py else n

    def name(self, n: str) -> str:
        return self.ident(n) if n in self.defined else self.v.a(n)

    def e(self, x: ast.expr) -> list[str]:
        """Tokens that leave the value of x on the stack."""
        if isinstance(x, ast.Constant):
            v = x.value
            if v is True:
                return ["⊤"]
            if v is False:
                return ["⊥"]
            if v is None:
                return ["∅"]
            if isinstance(v, str):
                return [s_escape(v)]
            if isinstance(v, (int, float)):
                return [repr(v)] if v >= 0 else [repr(-v), "⁻"]
            raise Unsupported(f"constant {type(v)}")
        if isinstance(x, ast.Name):
            return [self.name(x.id)]
        if isinstance(x, ast.BinOp):
            return self.e(x.right) + self.e(x.left) + [BIN[type(x.op)]]
        if isinstance(x, ast.UnaryOp):
            op = {ast.Not: "¬", ast.USub: "⁻", ast.Invert: "∼"}.get(type(x.op))
            return self.e(x.operand) + ([op] if op else [])
        if isinstance(x, ast.BoolOp):
            op = "∧" if isinstance(x.op, ast.And) else "∨"
            vals = x.values
            out = self.e(vals[-1])
            for v in reversed(vals[:-1]):
                out = out + self.e(v) + [op]
            return out
        if isinstance(x, ast.Compare):
            terms = []
            left = x.left
            for op, c in zip(x.ops, x.comparators):
                terms.append(self.e(c) + self.e(left) + [CMP[type(op)]])
                left = c
            out = terms[-1]
            for t in reversed(terms[:-1]):
                out = out + t + ["∧"]
            return out
        if isinstance(x, ast.Call):
            args = [t for a in x.args for t in (self.e(a.value) + ["⤵"] if isinstance(a, ast.Starred) else self.e(a))]
            for k in x.keywords:
                args += self.e(k.value) + ["≔" + self.v.a(k.arg)]
            n = len(x.args) + len(x.keywords)
            if isinstance(x.func, ast.Name):
                return args + [f"{self.name(x.func.id)}↑{n}"]
            if isinstance(x.func, ast.Attribute):
                return self.e(x.func.value) + args + [f".{self.v.a(x.func.attr)}↑{n}"]
            raise Unsupported("call of an expression")
        if isinstance(x, ast.Attribute):
            return self.e(x.value) + ["." + self.v.a(x.attr)]
        if isinstance(x, ast.Subscript):
            if isinstance(x.slice, ast.Slice):
                s = x.slice
                parts = [self.e(p) if p is not None else ["∅"] for p in (s.lower, s.upper, s.step)]
                return self.e(x.value) + parts[0] + parts[1] + parts[2] + ["⌷⌷"]
            if isinstance(x.slice, ast.Tuple):
                raise Unsupported("tuple index")
            return self.e(x.value) + self.e(x.slice) + ["⌷"]
        if isinstance(x, (ast.List, ast.Tuple, ast.Set)):
            o, c = {"List": ("⟬", "⟭"), "Tuple": ("⦅", "⦆"), "Set": ("⦗", "⦘")}[type(x).__name__]
            return [o] + [t for a in x.elts for t in self.e(a)] + [c]
        if isinstance(x, ast.Dict):
            if any(k is None for k in x.keys):
                raise Unsupported("dict unpacking")
            return ["⦃"] + [t for k, v in zip(x.keys, x.values) for t in self.e(k) + self.e(v)] + ["⦄"]
        if isinstance(x, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            out = self.comp(x.generators, x.elt)
            return out + {"ListComp": [], "GeneratorExp": ["⋯"], "SetComp": ["⦙"]}[type(x).__name__]
        if isinstance(x, ast.Lambda):
            params = [a.arg for a in x.args.args]
            return ["⟦"] + [f"→{self.ident(p)}" for p in reversed(params)] + self.e(x.body) + ["⟧", "λ"]
        if isinstance(x, ast.IfExp):
            return self.e(x.test) + ["⟦"] + self.e(x.body) + ["⟧", "⟦"] + self.e(x.orelse) + ["⟧", "⇔"]
        raise Unsupported(type(x).__name__)

    def store(self, t: ast.expr) -> list[str]:
        if isinstance(t, ast.Name):
            return [f"→{self.ident(t.id)}"]
        if isinstance(t, (ast.Tuple, ast.List)):
            if not all(isinstance(y, ast.Name) for y in t.elts):
                raise Unsupported("nested or indexed tuple target")
            return ["→⟨"] + [self.ident(y.id) for y in t.elts] + ["⟩"]
        raise Unsupported(f"store {type(t).__name__}")

    def comp(self, gens: list[ast.comprehension], elt: ast.expr) -> list[str]:
        g = gens[0]
        if g.is_async:
            raise Unsupported("async")
        st = self.store(g.target)
        out = self.e(g.iter)
        for c in g.ifs:
            out += ["⟦"] + st + self.e(c) + ["⟧", "⊲"]
        if len(gens) == 1:
            return out + ["⟦"] + st + self.e(elt) + ["⟧", "⊳"]
        return out + ["⟦"] + st + self.comp(gens[1:], elt) + ["⟧", "⋙"]

    # statements: each returns a list of token lines (already indented by the caller)
    def body(self, stmts: list[ast.stmt], depth: int) -> None:
        for s in stmts:
            self.stmt(s, depth)

    def emit(self, depth: int, toks: list[str]) -> None:
        self.lines.append("  " * depth + " ".join(toks))

    def stmt(self, s: ast.stmt, d: int) -> None:
        if isinstance(s, ast.FunctionDef):
            self.emit(d, ["⟪", self.ident(s.name)] + [self.ident(a.arg) for a in s.args.args] + ["⟫", "⟦"])
            self.body(s.body, d + 1)
            self.emit(d, ["⟧", "≝"])
        elif isinstance(s, ast.Return):
            self.emit(d, ["⏏"] if s.value is None else self.e(s.value) + ["⏎"])
        elif isinstance(s, ast.Assign):
            toks = self.e(s.value) + ["⧉"] * (len(s.targets) - 1)
            post: list[list[str]] = []
            for t in s.targets:
                if isinstance(t, ast.Subscript) and not isinstance(t.slice, (ast.Slice, ast.Tuple)):
                    toks += self.e(t.value) + self.e(t.slice) + ["→⌷"]
                elif isinstance(t, (ast.Tuple, ast.List)) and any(isinstance(y, ast.Subscript) for y in t.elts):
                    names = []
                    for y in t.elts:
                        if isinstance(y, ast.Name):
                            names.append(self.ident(y.id))
                        elif isinstance(y, ast.Subscript) and not isinstance(y.slice, (ast.Slice, ast.Tuple)):
                            self.tmp += 1
                            tn = f"tmp{self.tmp}"
                            while tn in self.defined:
                                self.tmp += 1
                                tn = f"tmp{self.tmp}"
                            names.append(tn)
                            post.append([tn] + self.e(y.value) + self.e(y.slice) + ["→⌷"])
                        else:
                            raise Unsupported("tuple target")
                    toks += ["→⟨"] + names + ["⟩"]
                else:
                    toks += self.store(t)
            self.emit(d, toks)
            for p in post:
                self.emit(d, p)
        elif isinstance(s, ast.AugAssign):
            if isinstance(s.target, ast.Name):
                self.emit(d, self.e(s.value) + [BIN[type(s.op)] + "→" + self.ident(s.target.id)])
            elif isinstance(s.target, ast.Subscript) and not isinstance(s.target.slice, (ast.Slice, ast.Tuple)):
                t = s.target
                load = ast.Subscript(t.value, t.slice, ast.Load())
                self.emit(d, self.e(ast.BinOp(load, s.op, s.value)) + self.e(t.value) + self.e(t.slice) + ["→⌷"])
            else:
                raise Unsupported("augmented target")
        elif isinstance(s, ast.If):
            self.emit(d, self.e(s.test) + ["⟦"])
            self.body(s.body, d + 1)
            if s.orelse:
                self.emit(d, ["⟧", "⟦"])
                self.body(s.orelse, d + 1)
                self.emit(d, ["⟧", "⇔"])
            else:
                self.emit(d, ["⟧", "⇒"])
        elif isinstance(s, ast.For):
            if s.orelse:
                raise Unsupported("for-else")
            self.emit(d, self.e(s.iter) + ["⟦"] + self.store(s.target))
            self.body(s.body, d + 1)
            self.emit(d, ["⟧", "∀"])
        elif isinstance(s, ast.While):
            if s.orelse:
                raise Unsupported("while-else")
            self.emit(d, ["⟦"] + self.e(s.test) + ["⟧", "⟦"])
            self.body(s.body, d + 1)
            self.emit(d, ["⟧", "⟲"])
        elif isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                for line in s.value.value.strip().splitlines():
                    self.lines.append("  " * d + "※ " + line.strip())
            else:
                self.emit(d, self.e(s.value) + ["⌫"])
        elif isinstance(s, (ast.Break, ast.Continue, ast.Pass)):
            self.emit(d, [{ast.Break: "↯", ast.Continue: "↻", ast.Pass: "⍉"}[type(s)]])
        elif isinstance(s, ast.Import):
            for a in s.names:
                self.emit(d, [self.v.a(a.name), "⇐"])
        elif isinstance(s, ast.ImportFrom):
            for a in s.names:
                self.emit(d, [self.v.a(s.module), "." + self.v.a(a.name), "⇐"])
        elif isinstance(s, ast.Assert):
            self.emit(d, self.e(s.test) + ["⊢"])
        else:
            raise Unsupported(type(s).__name__)


def print_module(tree: ast.Module, vocab: Vocab, sites: dict[int, str] | None = None,
                 defined: set[str] | None = None) -> str:
    p = Printer(vocab, defined_names(tree) if defined is None else defined)
    p.body(tree.body, 0)
    return "\n".join(p.lines) + "\n"


# ------------------------------------------------------------------------------------------------------------ lexer

TOKEN = re.compile(r"""
    (?P<comment>※[^\n]*)
  | (?P<ws>\s+)
  | (?P<str>‹(?:[^›\\]|\\.)*›)
  | (?P<num>\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\d+)
  | (?P<call>\.?[A-Za-z_][A-Za-z_0-9]*↑\d+)
  | (?P<attr>\.[A-Za-z_][A-Za-z_0-9]*)
  | (?P<kwarg>≔[A-Za-z_][A-Za-z_0-9]*)
  | (?P<aug>[⊕⊖⊗⨸⫽⦼⋆⋒⋓⊻≪≫]→[A-Za-z_][A-Za-z_0-9]*)
  | (?P<store>→[A-Za-z_][A-Za-z_0-9]*)
  | (?P<tstore>→⟨)
  | (?P<istore>→⌷)
  | (?P<name>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op>⌷⌷|[⊕⊖⊗⨸⫽⦼⋆⋒⋓⊻≪≫≡≢≺≻≼≽∈∉≣≭∧∨¬⁻∼⌷⟬⟭⦅⦆⦗⦘⦃⦄⟦⟧⟪⟫⟨⟩⇒⇔⟲∀⏎⏏↯↻⍉⌫⊢⇐⧉λ⊲⊳⋙⋯⦙≝⊤⊥∅⤵])
""", re.X)


class GorthSyntaxError(SyntaxError):
    pass


def lex(src: str) -> list[tuple[str, str, int]]:
    out, i, line = [], 0, 1
    while i < len(src):
        m = TOKEN.match(src, i)
        if not m:
            raise GorthSyntaxError(f"line {line}: unexpected character {src[i]!r}")
        kind, text = m.lastgroup, m.group()
        if kind not in ("ws", "comment"):
            out.append((kind, text, line))
        line += text.count("\n")
        i = m.end()
    return out


# ----------------------------------------------------------------------------------------------------------- parser

@dataclass
class Mark:
    kind: str


@dataclass
class Quote:
    params: list[ast.expr]                                  # leading stores of implicit values, in order of popping
    stmts: list[ast.stmt]
    values: list[ast.expr]
    line: int


@dataclass
class Header:
    name: str
    params: list[str]


@dataclass
class KW:
    name: str
    value: ast.expr


@dataclass
class Comp:                                                 # a comprehension under construction
    base: ast.expr
    target: ast.expr | None = None
    ifs: list[ast.expr] = field(default_factory=list)
    gens: list[ast.comprehension] = field(default_factory=list)
    elt: ast.expr | None = None


class Implicit:
    """A value supplied by the combinator that runs a quotation (a loop element, a lambda argument)."""


class Parser:
    def __init__(self, src: str, vocab: Vocab):
        self.toks = lex(src)
        self.i = 0
        self.v = vocab

    def err(self, msg: str, line: int | None = None) -> GorthSyntaxError:
        line = line if line is not None else (self.toks[min(self.i, len(self.toks) - 1)][2] if self.toks else 1)
        return GorthSyntaxError(f"line {line}: {msg}")

    def module(self) -> ast.Module:
        q = self.sequence(top=True)
        if q.values:
            raise self.err("values left on the stack at the end of the program")
        return ast.fix_missing_locations(ast.Module(q.stmts, []))

    def sequence(self, top: bool = False) -> Quote:
        stack: list = []
        stmts: list[ast.stmt] = []
        params: list[ast.expr] = []
        start_line = self.toks[self.i][2] if self.i < len(self.toks) else 0

        def pop(what: str = "a value"):
            if not stack:
                raise self.err(f"stack is empty; expected {what}")
            x = stack.pop()
            if isinstance(x, Comp):
                return self.finish_comp(x, "list")
            if isinstance(x, (Mark, Quote, Header)) or (isinstance(x, KW) and what != "an argument"):
                raise self.err(f"expected {what}, found {type(x).__name__.lower()}")
            return x

        def value(x):
            return self.finish_comp(x, "list") if isinstance(x, Comp) else x

        def pop_quote():
            if not stack or not isinstance(stack[-1], Quote):
                raise self.err("expected a quotation ⟦ … ⟧")
            return stack.pop()

        def flush_check():
            if stack:
                raise self.err("a statement starts while values are still on the stack")

        def store_target(tok_kind: str, text: str) -> ast.expr:
            if tok_kind == "store":
                return ast.Name(self.v.p(text[1:]), ast.Store())
            names = []
            while self.i < len(self.toks) and self.toks[self.i][1] != "⟩":
                k, t, _ = self.toks[self.i]
                if k != "name":
                    raise self.err("a tuple target holds names only")
                names.append(ast.Name(t, ast.Store()))
                self.i += 1
            if self.i >= len(self.toks):
                raise self.err("unterminated →⟨")
            self.i += 1
            return ast.Tuple(names, ast.Store())

        while self.i < len(self.toks):
            kind, text, line = self.toks[self.i]
            self.i += 1
            if text == "⟧":
                if top:
                    raise self.err("unmatched ⟧", line)
                vals = [value(x) for x in stack]
                for x in vals:
                    if not isinstance(x, ast.expr):
                        raise self.err("only values may be left in a quotation", line)
                return Quote(params, stmts, vals, start_line)
            if kind == "num":
                stack.append(ast.Constant(float(text) if any(c in text for c in ".eE") else int(text)))
            elif kind == "str":
                try:
                    stack.append(ast.Constant(text[1:-1].encode("latin-1", "backslashreplace").decode("unicode_escape")))
                except UnicodeDecodeError as e:
                    raise self.err("bad string escape", line) from e
            elif kind == "name":
                stack.append(mark(ast.Name(self.v.p(text), ast.Load()), text, self.v))
            elif kind == "call":
                name, n = text.rsplit("↑", 1)
                n = int(n)
                args = [pop("an argument") for _ in range(n)][::-1]
                pos = [value(a) for a in args if not isinstance(a, KW)]
                kws = [mark(ast.keyword(self.v.p(a.name), a.value), a.name, self.v) for a in args if isinstance(a, KW)]
                for j, a in enumerate(args):
                    if isinstance(a, KW) and any(not isinstance(b, KW) for b in args[j:]):
                        raise self.err("a positional argument follows a named one", line)
                    if isinstance(a, (Mark, Quote, Header)):
                        raise self.err("bad argument", line)
                if name.startswith("."):
                    obj = pop("the object of a method call")
                    func = mark(ast.Attribute(obj, self.v.p(name[1:]), ast.Load()), name[1:], self.v)
                else:
                    func = mark(ast.Name(self.v.p(name), ast.Load()), name, self.v)
                stack.append(ast.Call(func, pos, kws))
            elif kind == "attr":
                stack.append(mark(ast.Attribute(pop("an object"), self.v.p(text[1:]), ast.Load()), text[1:], self.v))
            elif kind == "kwarg":
                stack.append(KW(text[1:], pop()))
            elif kind in ("store", "tstore"):
                tgt = store_target(kind, text)
                if not stack:
                    if stmts:
                        raise self.err("nothing to store", line)
                    params.append(tgt)
                    continue
                v = pop()
                if stack and isinstance(stack[-1], ast.expr) and getattr(stack[-1], "_dup", False):
                    pass
                stmts.append(ast.Assign([tgt], v))
                if stack:
                    raise self.err("a statement leaves values on the stack", line)
            elif kind == "istore":
                idx, obj, v = pop(), pop(), pop()
                if stack:
                    raise self.err("a statement leaves values on the stack", line)
                stmts.append(ast.Assign([ast.Subscript(obj, idx, ast.Store())], v))
            elif kind == "aug":
                op = {g: o for o, g in BIN.items()}[text[0]]
                v = pop()
                flush_check()
                stmts.append(ast.AugAssign(ast.Name(self.v.p(text[2:]), ast.Store()), op(), v))
            elif text == "⧉":
                v = pop()
                # duplicate: a chained assignment `v ⧉ →a →b`; read the stores that follow
                targets = []
                count = 2
                while count:
                    k2, t2, l2 = self.toks[self.i] if self.i < len(self.toks) else ("", "", line)
                    if k2 not in ("store", "tstore") and not (t2 == "⧉"):
                        raise self.err("⧉ must be followed by stores", line)
                    self.i += 1
                    if t2 == "⧉":
                        count += 1
                        continue
                    targets.append(store_target(k2, t2))
                    count -= 1
                flush_check()
                stmts.append(ast.Assign(targets, v))
            elif text in BIN.values() and kind == "op":
                left, right = pop(), pop()
                stack.append(ast.BinOp(left, {g: o for o, g in BIN.items()}[text](), right))
            elif text in CMP.values():
                left, right = pop(), pop()
                stack.append(ast.Compare(left, [{g: o for o, g in CMP.items()}[text]()], [right]))
            elif text in ("∧", "∨"):
                left, right = pop(), pop()
                op = ast.And if text == "∧" else ast.Or
                vals = [left] + (right.values if isinstance(right, ast.BoolOp) and isinstance(right.op, op)
                                 else [right])
                stack.append(ast.BoolOp(op(), vals))
            elif text == "⤵":
                stack.append(ast.Starred(pop(), ast.Load()))
            elif text == "¬":
                stack.append(ast.UnaryOp(ast.Not(), pop()))
            elif text == "⁻":
                x = pop()
                stack.append(ast.UnaryOp(ast.USub(), x))
            elif text == "∼":
                stack.append(ast.UnaryOp(ast.Invert(), pop()))
            elif text == "⌷":
                idx, obj = pop(), pop()
                stack.append(ast.Subscript(obj, idx, ast.Load()))
            elif text == "⌷⌷":
                st, hi, lo, obj = pop(), pop(), pop(), pop()
                none = lambda x: None if isinstance(x, ast.Constant) and x.value is None else x  # noqa: E731
                stack.append(ast.Subscript(obj, ast.Slice(none(lo), none(hi), none(st)), ast.Load()))
            elif text in ("⟬", "⦅", "⦗", "⦃"):
                stack.append(Mark(text))
            elif text in ("⟭", "⦆", "⦘", "⦄"):
                opener = {"⟭": "⟬", "⦆": "⦅", "⦘": "⦗", "⦄": "⦃"}[text]
                items = []
                while stack and not (isinstance(stack[-1], Mark) and stack[-1].kind == opener):
                    items.append(pop())
                if not stack:
                    raise self.err(f"{text} without {opener}", line)
                stack.pop()
                items.reverse()
                if text == "⟭":
                    stack.append(ast.List(items, ast.Load()))
                elif text == "⦆":
                    stack.append(ast.Tuple(items, ast.Load()))
                elif text == "⦘":
                    stack.append(ast.Set(items) if items else ast.Call(ast.Name("set", ast.Load()), [], []))
                else:
                    if len(items) % 2:
                        raise self.err("a mapping needs key/value pairs", line)
                    stack.append(ast.Dict(items[0::2], items[1::2]))
            elif text in ("⊤", "⊥", "∅"):
                stack.append(ast.Constant({"⊤": True, "⊥": False, "∅": None}[text]))
            elif text == "⟦":
                stack.append(self.sequence())
            elif text == "⟪":
                names = []
                while self.i < len(self.toks) and self.toks[self.i][1] != "⟫":
                    if self.toks[self.i][0] != "name":
                        raise self.err("a definition header holds names only")
                    names.append(self.toks[self.i][1])
                    self.i += 1
                self.i += 1
                if not names:
                    raise self.err("empty definition header", line)
                stack.append(Header(names[0], names[1:]))
            elif text == "≝":
                body = pop_quote()
                if not stack or not isinstance(stack[-1], Header):
                    raise self.err("≝ needs ⟪ name params ⟫ ⟦ body ⟧", line)
                h = stack.pop()
                self.require_body(body, line)
                flush_check()
                stmts.append(ast.FunctionDef(h.name, ast.arguments([], [ast.arg(p) for p in h.params], None, [], [],
                                                                    None, []), body.stmts or [ast.Pass()], [], None))
            elif text == "λ":
                body = pop_quote()
                if body.stmts or len(body.values) != 1:
                    raise self.err("a λ quotation must hold one value", line)
                largs = []
                for p in reversed(body.params):
                    if not isinstance(p, ast.Name):
                        raise self.err("λ parameters are names", line)
                    largs.append(ast.arg(p.id))
                stack.append(ast.Lambda(ast.arguments([], largs, None, [], [], None, []), body.values[0]))
            elif text == "⇒":
                body = pop_quote()
                cond = pop("a condition")
                self.require_body(body, line)
                flush_check()
                stmts.append(ast.If(cond, body.stmts or [ast.Pass()], []))
            elif text == "⇔":
                b, a = pop_quote(), pop_quote()
                cond = pop("a condition")
                if not a.stmts and not b.stmts and len(a.values) == 1 and len(b.values) == 1 \
                        and not a.params and not b.params:
                    stack.append(ast.IfExp(cond, a.values[0], b.values[0]))
                else:
                    self.require_body(a, line)
                    self.require_body(b, line)
                    flush_check()
                    stmts.append(ast.If(cond, a.stmts or [ast.Pass()], b.stmts or [ast.Pass()]))
            elif text == "⟲":
                body, cq = pop_quote(), pop_quote()
                if cq.stmts or len(cq.values) != 1:
                    raise self.err("a ⟲ condition quotation must hold one value", line)
                self.require_body(body, line)
                flush_check()
                stmts.append(ast.While(cq.values[0], body.stmts or [ast.Pass()], []))
            elif text == "∀":
                body = pop_quote()
                it = pop("a sequence to loop over")
                if len(body.params) != 1:
                    raise self.err("a ∀ body must start by storing the element (→x)", line)
                self.require_body(body, line, allow_params=True)
                flush_check()
                stmts.append(ast.For(body.params[0], it, body.stmts or [ast.Pass()], []))
            elif text in ("⊲", "⊳", "⋙"):
                q = pop_quote()
                src = stack.pop() if stack else None
                if src is None:
                    raise self.err(f"{text} needs a sequence", line)
                if len(q.params) != 1 or q.stmts:
                    raise self.err(f"a {text} quotation stores the element, then gives one value", line)
                comp = src if isinstance(src, Comp) and src.elt is None and src.gens == [] and src.target is not None \
                    and ast.dump(src.target) == ast.dump(q.params[0]) else None
                if comp is None:
                    comp = Comp(value(src), q.params[0])
                if text == "⊲":
                    if len(q.values) != 1:
                        raise self.err("a ⊲ quotation gives one condition", line)
                    comp.ifs.append(q.values[0])
                    stack.append(comp)
                    continue
                gen = ast.comprehension(comp.target, comp.base, comp.ifs, 0)
                if text == "⊳":
                    if len(q.values) != 1:
                        raise self.err("a ⊳ quotation gives one value", line)
                    stack.append(Comp(comp.base, gens=[gen], elt=q.values[0]))
                else:
                    inner = q.values[0] if len(q.values) == 1 else None
                    if not isinstance(inner, ast.ListComp):
                        raise self.err("a ⋙ quotation must end in a ⊳ or ⋙", line)
                    stack.append(Comp(comp.base, gens=[gen] + inner.generators, elt=inner.elt))
            elif text in ("⋯", "⦙"):
                x = stack.pop() if stack else None
                if not isinstance(x, Comp) or x.elt is None:
                    raise self.err(f"{text} follows a ⊳ or ⋙", line)
                stack.append(self.finish_comp(x, "gen" if text == "⋯" else "set"))
            elif text == "⏎":
                v = pop()
                flush_check()
                stmts.append(ast.Return(v))
            elif text == "⏏":
                flush_check()
                stmts.append(ast.Return(None))
            elif text in ("↯", "↻", "⍉"):
                flush_check()
                stmts.append({"↯": ast.Break, "↻": ast.Continue, "⍉": ast.Pass}[text]())
            elif text == "⌫":
                v = pop()
                flush_check()
                stmts.append(ast.Expr(v))
            elif text == "⊢":
                v = pop()
                flush_check()
                stmts.append(ast.Assert(v, None))
            elif text == "⇐":
                x = pop("a module")
                flush_check()
                if isinstance(x, ast.Name):
                    node = ast.Import([ast.alias(x.id)])
                    node._alien = getattr(x, "_alien", False)
                    stmts.append(node)
                elif isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name):
                    node = ast.ImportFrom(x.value.id, [ast.alias(x.attr)], 0)
                    node._alien = getattr(x, "_alien", False) and getattr(x.value, "_alien", False)
                    stmts.append(node)
                else:
                    raise self.err("⇐ imports a module or module.name", line)
            else:
                raise self.err(f"unexpected {text!r}", line)
        if not top:
            raise self.err("unterminated ⟦")
        return Quote(params, stmts, [value(x) for x in stack], start_line)

    def require_body(self, q: Quote, line: int, allow_params: bool = False) -> None:
        if q.values:
            raise self.err("a block leaves values on the stack (use ⌫ to drop one)", line)
        if q.params and not allow_params:
            raise self.err("a block starts with a store of nothing", line)

    def finish_comp(self, c: Comp, kind: str) -> ast.expr:
        if c.elt is None:
            raise self.err("a ⊲ filter must be followed by ⊳ or ⋙")
        cls = {"list": ast.ListComp, "gen": ast.GeneratorExp, "set": ast.SetComp}[kind]
        return cls(c.elt, c.gens)


def parse_source(src: str, vocab: Vocab) -> ast.Module:
    return Parser(src, vocab).module()
