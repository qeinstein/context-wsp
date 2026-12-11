"""Vesh: an infix language whose familiar symbols lie.

Semantics that differ from Python (none of this is written anywhere the model can read; it must be inferred):
  * sequences (lists, tuples, strings) are indexed from 1; index 0 is the last element, -1 the one before it;
    mappings are indexed by key.  Slices ``a⟨s ‥ e⟩`` include both ends (1-based); an end of 0 means "to the end".
  * ranges ``(a ⇢ e)`` include their end; ``(a ⇢ e by s)`` steps by s.
  * call arguments are written in reverse order: ``f!(c ; b ; a)`` calls f(a, b, c).
  * operators: ``~`` add, ``+`` subtract (prefix ``+`` negates), ``#`` multiply, ``//`` divide, ``/`` floor-divide,
    ``-`` remainder, ``^`` power, ``<`` greater-than, ``>`` less-than (and ``<=`` / ``>=`` likewise swapped),
    ``=`` equality, ``<>`` inequality, ``/\\`` ``\\/`` ``><`` bitwise and/or/xor, ``shl`` ``shr`` shifts.
  * every builtin, method, module and common keyword-argument name is a made-up word.
"""
from __future__ import annotations

import ast
import re

from .core import Vocab, mark

NAME = "vesh"
SEED = 7331
ONSETS, NUCLEI, CODAS = "bdfgklmnprstvzh", ["a", "e", "i", "o", "u", "ae", "ou", "y"], "kmnrstlx"
RUNTIME = '''
import collections.abc as __xl_abc
def __xl_get(a, i):
    if isinstance(a, __xl_abc.Mapping):
        return a[i]
    return a[i - 1]
def __xl_set(a, i, v):
    if isinstance(a, __xl_abc.MutableMapping):
        a[i] = v
    else:
        a[i - 1] = v
def __xl_slice(a, s, e, st):
    st = 1 if st is None else st
    if st > 0:
        return a[(None if s is None else s - 1):(None if e is None or e == 0 else e):st]
    if s is not None or e is not None:
        raise ValueError("vesh: a reversed slice takes no bounds")
    return a[::st]
def __xl_range(a, e, st=1):
    if st == 0:
        raise ValueError("vesh: range step 0")
    return range(a, e + 1, st) if st > 0 else range(a, e - 1, st)
'''

KW = {"def": "rune", "enddef": "enur", "return": "pal", "if": "ish", "elif": "ishno", "else": "no", "endif": "hsi",
      "for": "ach", "in": "ov", "endfor": "hca", "while": "ruun", "endwhile": "nuur", "break": "snap",
      "continue": "skip", "pass": "nop", "import": "bring", "assert": "swear", "and": "ka", "or": "vu", "not": "nai",
      "is": "iz", "True": "ja", "False": "nej", "None": "nul", "by": "by", "shl": "shl", "shr": "shr", "inv": "inv"}
BINOP = {ast.Add: "~", ast.Sub: "+", ast.Mult: "#", ast.Div: "//", ast.FloorDiv: "/", ast.Mod: "-", ast.Pow: "^",
         ast.BitAnd: "/\\", ast.BitOr: "\\/", ast.BitXor: "><", ast.LShift: "shl", ast.RShift: "shr"}
CMPOP = {ast.Eq: "=", ast.NotEq: "<>", ast.Lt: ">", ast.Gt: "<", ast.LtE: ">=", ast.GtE: "<=", ast.In: "ov",
         ast.NotIn: "nai ov", ast.Is: "iz", ast.IsNot: "iz nai"}
PREC = {ast.Pow: 12, ast.Mult: 10, ast.Div: 10, ast.FloorDiv: 10, ast.Mod: 10, ast.Add: 9, ast.Sub: 9, ast.LShift: 8,
        ast.RShift: 8, ast.BitAnd: 7, ast.BitXor: 6, ast.BitOr: 5}
RESERVED = set(KW.values()) | {"by"}
KWARG_TERMS = ("key", "reverse", "start", "default", "maxsplit", "base", "sep", "end", "flags", "count", "initial")


class Unsupported(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------ print

def s_escape(s: str) -> str:
    return "«" + s.encode("unicode_escape").decode("ascii") + "»"


def plus1(e: ast.expr) -> ast.expr:
    if isinstance(e, ast.Constant) and type(e.value) is int:
        return ast.Constant(e.value + 1)
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) and isinstance(e.operand, ast.Constant) \
            and type(e.operand.value) is int:
        return ast.Constant(-e.operand.value + 1)
    if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Sub) and isinstance(e.right, ast.Constant) \
            and e.right.value == 1:
        return e.left
    return ast.BinOp(e, ast.Add(), ast.Constant(1))


def minus1(e: ast.expr) -> ast.expr:
    if isinstance(e, ast.Constant) and type(e.value) is int:
        return ast.Constant(e.value - 1)
    if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add) and isinstance(e.right, ast.Constant) \
            and e.right.value == 1:
        return e.left
    return ast.BinOp(e, ast.Sub(), ast.Constant(1))


def const_int(e: ast.expr | None) -> int | None:
    if isinstance(e, ast.Constant) and type(e.value) is int:
        return e.value
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) and isinstance(e.operand, ast.Constant) \
            and type(e.operand.value) is int:
        return -e.operand.value
    return None


class Printer:
    def __init__(self, vocab: Vocab, sites: dict[int, str], defined: set[str]):
        self.v, self.sites, self.defined = vocab, sites, defined
        self.lines: list[str] = []

    # names
    def ident(self, n: str) -> str:
        """A user identifier; renamed if it collides with a keyword or an alien word."""
        return n + "_" if n in RESERVED or n in self.v.to_py else n

    def name(self, n: str) -> str:
        return self.ident(n) if n in self.defined else self.v.a(n)

    # expressions -------------------------------------------------------------------------------------------------
    def prec(self, e: ast.expr) -> int:
        if isinstance(e, ast.BinOp):
            return PREC[type(e.op)]
        if isinstance(e, ast.UnaryOp):
            return 3 if isinstance(e.op, ast.Not) else 11
        if isinstance(e, ast.Compare):
            return 4
        if isinstance(e, ast.BoolOp):
            return 2 if isinstance(e.op, ast.And) else 1
        if isinstance(e, (ast.Lambda, ast.IfExp)):
            return 14                                       # always printed in their own parentheses
        return 14

    def wrap(self, e: ast.expr, need: int) -> str:
        s = self.expr(e)
        return f"({s})" if self.prec(e) < need else s

    def args(self, xs: list[str]) -> str:
        return " ; ".join(xs)

    def is_range(self, e: ast.Call) -> bool:
        return isinstance(e.func, ast.Name) and e.func.id == "range" and "range" not in self.defined \
            and not e.keywords and 1 <= len(e.args) <= 3

    def expr(self, e: ast.expr) -> str:
        if isinstance(e, ast.Constant):
            v = e.value
            if v is True:
                return KW["True"]
            if v is False:
                return KW["False"]
            if v is None:
                return KW["None"]
            if isinstance(v, str):
                return s_escape(v)
            if isinstance(v, (int, float)):
                if v < 0:
                    raise Unsupported("negative literal")
                return repr(v)
            raise Unsupported(f"constant {type(v)}")
        if isinstance(e, ast.Name):
            return self.name(e.id)
        if isinstance(e, ast.BinOp):
            p = PREC[type(e.op)]
            if isinstance(e.op, ast.Pow):                   # right-associative
                return f"{self.wrap(e.left, p + 1)} ^ {self.wrap(e.right, p)}"
            return f"{self.wrap(e.left, p)} {BINOP[type(e.op)]} {self.wrap(e.right, p + 1)}"
        if isinstance(e, ast.UnaryOp):
            if isinstance(e.op, ast.Not):
                return f"{KW['not']} {self.wrap(e.operand, 3)}"
            if isinstance(e.op, ast.USub):
                return f"+{self.wrap(e.operand, 11)}"
            if isinstance(e.op, ast.UAdd):
                return self.wrap(e.operand, 11)
            return f"{KW['inv']} {self.wrap(e.operand, 11)}"
        if isinstance(e, ast.BoolOp):
            p = self.prec(e)
            op = KW["and"] if isinstance(e.op, ast.And) else KW["or"]
            return f" {op} ".join(self.wrap(x, p + 1) for x in e.values)
        if isinstance(e, ast.Compare):
            parts = [self.wrap(e.left, 5)]
            for op, c in zip(e.ops, e.comparators):
                parts += [CMPOP[type(op)], self.wrap(c, 5)]
            return " ".join(parts)
        if isinstance(e, ast.Call):
            if self.is_range(e):
                a = e.args
                start, stop = (ast.Constant(0), a[0]) if len(a) == 1 else (a[0], a[1])
                if len(a) == 3:
                    st = const_int(a[2])
                    if st is None or st == 0:
                        raise Unsupported("range with a non-constant step")
                    end = minus1(stop) if st > 0 else plus1(stop)
                    return f"({self.expr(start)} ⇢ {self.expr(end)} {KW['by']} {self.expr(a[2])})"
                return f"({self.expr(start)} ⇢ {self.expr(minus1(stop))})"
            args = [("@" + self.wrap(x.value, 13)) if isinstance(x, ast.Starred) else self.expr(x)
                    for x in reversed(e.args)]
            args += [f"{self.v.a(k.arg)}: {self.expr(k.value)}" for k in e.keywords]
            return f"{self.wrap(e.func, 13)}!({self.args(args)})"
        if isinstance(e, ast.Attribute):
            return f"{self.wrap(e.value, 13)}::{self.v.a(e.attr)}"
        if isinstance(e, ast.Subscript):
            kind = self.sites.get(getattr(e, "site", -1), "seq")
            if kind == "mixed":
                raise Unsupported("subscript site holds both mappings and sequences")
            base = self.wrap(e.value, 13)
            if isinstance(e.slice, ast.Slice):
                if kind == "map":
                    raise Unsupported("slice of a mapping")
                s = e.slice
                st = const_int(s.step) if s.step is not None else 1
                if s.step is not None and st is None:
                    raise Unsupported("slice with a non-constant step")
                if st is not None and st < 0 and (s.lower is not None or s.upper is not None):
                    raise Unsupported("reversed slice with bounds")
                if s.upper is not None and const_int(s.upper) == 0:
                    raise Unsupported("slice ending at 0")
                lo = self.expr(plus1(s.lower)) if s.lower is not None else ""
                hi = self.expr(s.upper) if s.upper is not None else ""
                by = f" {KW['by']} {self.expr(s.step)}" if s.step is not None else ""
                return f"{base}⟨{lo} ‥ {hi}{by}⟩".replace("⟨ ‥", "⟨‥").replace("‥ ⟩", "‥⟩").replace("‥  by", "‥ by")
            if isinstance(e.slice, ast.Tuple):
                raise Unsupported("tuple index")
            idx = e.slice if kind == "map" else plus1(e.slice)
            return f"{base}⟨{self.expr(idx)}⟩"
        if isinstance(e, ast.List):
            return "[" + self.args([self.expr(x) for x in e.elts]) + "]"
        if isinstance(e, ast.Tuple):
            if len(e.elts) == 1:
                return f"⦅{self.expr(e.elts[0])} ;⦆"
            return "⦅" + self.args([self.expr(x) for x in e.elts]) + "⦆"
        if isinstance(e, ast.Set):
            return "⦃" + self.args([self.expr(x) for x in e.elts]) + "⦄"
        if isinstance(e, ast.Dict):
            if any(k is None for k in e.keys):
                raise Unsupported("dict unpacking")
            if not e.keys:
                return "⦃↦⦄"
            return "⦃" + self.args([f"{self.expr(k)} ↦ {self.expr(v)}" for k, v in zip(e.keys, e.values)]) + "⦄"
        if isinstance(e, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            gens = []
            for g in e.generators:
                part = f"{self.target(g.target)} {KW['in']} {self.wrap(g.iter, 5)}"
                for c in g.ifs:
                    part += f" ?? {self.expr(c)}"
                gens.append(part)
            body = self.expr(e.elt) + " | " + " | ".join(gens)
            return {"ListComp": "[{}]", "GeneratorExp": "⟪{}⟫", "SetComp": "⦃{}⦄"}[type(e).__name__].format(body)
        if isinstance(e, ast.Lambda):
            params = " ".join(self.ident(a.arg) for a in e.args.args)
            return f"(\\{params} -> {self.expr(e.body)})" if params else f"(\\ -> {self.expr(e.body)})"
        if isinstance(e, ast.IfExp):
            return f"({self.expr(e.body)} {KW['if']} {self.expr(e.test)} {KW['else']} {self.expr(e.orelse)})"
        raise Unsupported(type(e).__name__)

    def target(self, t: ast.expr) -> str:
        if isinstance(t, ast.Name):
            return self.ident(t.id)
        if isinstance(t, ast.Tuple) or isinstance(t, ast.List):
            return "⦅" + self.args([self.target(x) for x in t.elts]) + (" ;" if len(t.elts) == 1 else "") + "⦆"
        if isinstance(t, ast.Subscript):
            return self.expr(t)
        raise Unsupported(f"target {type(t).__name__}")

    # statements --------------------------------------------------------------------------------------------------
    def emit(self, depth: int, s: str) -> None:
        self.lines.append("  " * depth + s)

    def block(self, body: list[ast.stmt], depth: int) -> None:
        for s in body:
            self.stmt(s, depth)

    def stmt(self, s: ast.stmt, d: int) -> None:
        if isinstance(s, ast.FunctionDef):
            self.emit(d, f"{KW['def']} {self.ident(s.name)} ⟨{self.args([self.ident(a.arg) for a in s.args.args])}⟩")
            self.block(s.body, d + 1)
            self.emit(d, KW["enddef"])
        elif isinstance(s, ast.Return):
            self.emit(d, KW["return"] + ("" if s.value is None else " " + self.expr(s.value)))
        elif isinstance(s, ast.Assign):
            self.emit(d, self.expr(s.value) + "".join(f" => {self.target(t)}" for t in s.targets))
        elif isinstance(s, ast.AugAssign):
            if isinstance(s.op, (ast.LShift, ast.RShift)):
                raise Unsupported("augmented shift")
            self.emit(d, f"{self.target(s.target)} {BINOP[type(s.op)]}= {self.expr(s.value)}")
        elif isinstance(s, ast.If):
            self.emit(d, f"{KW['if']} {self.expr(s.test)} ::")
            self.block(s.body, d + 1)
            orelse = s.orelse
            while len(orelse) == 1 and isinstance(orelse[0], ast.If):
                self.emit(d, f"{KW['elif']} {self.expr(orelse[0].test)} ::")
                self.block(orelse[0].body, d + 1)
                orelse = orelse[0].orelse
            if orelse:
                self.emit(d, f"{KW['else']} ::")
                self.block(orelse, d + 1)
            self.emit(d, KW["endif"])
        elif isinstance(s, ast.For):
            if s.orelse:
                raise Unsupported("for-else")
            if any(isinstance(x, ast.Subscript) for x in ast.walk(s.target)):
                raise Unsupported("for target subscript")
            self.emit(d, f"{KW['for']} {self.target(s.target)} {KW['in']} {self.expr(s.iter)} ::")
            self.block(s.body, d + 1)
            self.emit(d, KW["endfor"])
        elif isinstance(s, ast.While):
            if s.orelse:
                raise Unsupported("while-else")
            self.emit(d, f"{KW['while']} {self.expr(s.test)} ::")
            self.block(s.body, d + 1)
            self.emit(d, KW["endwhile"])
        elif isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                for line in s.value.value.strip().splitlines():
                    self.emit(d, "⍝ " + line.strip())
            else:
                self.emit(d, self.expr(s.value))
        elif isinstance(s, ast.Break):
            self.emit(d, KW["break"])
        elif isinstance(s, ast.Continue):
            self.emit(d, KW["continue"])
        elif isinstance(s, ast.Pass):
            self.emit(d, KW["pass"])
        elif isinstance(s, ast.Import):
            self.emit(d, f"{KW['import']} " + self.args([self.v.a(a.name) for a in s.names]))
        elif isinstance(s, ast.ImportFrom):
            self.emit(d, f"{KW['import']} {self.v.a(s.module)} ⟶ " + self.args([self.v.a(a.name) for a in s.names]))
        elif isinstance(s, ast.Assert):
            self.emit(d, f"{KW['assert']} {self.expr(s.test)}")
        else:
            raise Unsupported(type(s).__name__)


def defined_names(tree: ast.AST) -> set[str]:
    out = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    out |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    out |= {a.arg for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda)) for a in n.args.args}
    return out


def print_module(tree: ast.Module, vocab: Vocab, sites: dict[int, str], defined: set[str] | None = None) -> str:
    p = Printer(vocab, sites, defined_names(tree) if defined is None else defined)
    p.block(tree.body, 0)
    return "\n".join(p.lines) + "\n"


# ------------------------------------------------------------------------------------------------------------ lexer

TOKEN = re.compile(r"""
    (?P<comment>⍝[^\n]*)
  | (?P<nl>\n)
  | (?P<ws>[ \t\r]+)
  | (?P<str>«(?:[^»\\]|\\.)*»)
  | (?P<num>\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\d+)
  | (?P<name>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op>//=|/\\=|\\/=|><=|~=|\+=|\#=|/=|-=|\^=|=>|::|->|<>|<=|>=|//|/\\|\\/|><|!\(|\?\?|[~+\#/\-^=<>()\[\]⟨⟩⦅⦆⦃⦄⟪⟫|;,:\\.‥⇢↦⟶@])
""", re.X)


class VeshSyntaxError(SyntaxError):
    pass


def lex(src: str) -> list[tuple[str, str, int]]:
    toks, depth, line, i = [], 0, 1, 0
    while i < len(src):
        m = TOKEN.match(src, i)
        if not m:
            raise VeshSyntaxError(f"line {line}: unexpected character {src[i]!r}")
        kind, text = m.lastgroup, m.group()
        i = m.end()
        if kind == "nl":
            line += 1
            if depth == 0 and toks and toks[-1][0] != "nl":
                toks.append(("nl", "\n", line - 1))
            continue
        if kind in ("ws", "comment"):
            continue
        if kind == "op":
            if text in ("(", "[", "⟨", "⦅", "⦃", "⟪", "!("):
                depth += 1
            elif text in (")", "]", "⟩", "⦆", "⦄", "⟫"):
                depth = max(0, depth - 1)
        toks.append((kind, text, line))
    toks.append(("nl", "\n", line))
    toks.append(("eof", "", line))
    return toks


# ----------------------------------------------------------------------------------------------------------- parser

BIN_BY_TOKEN = {v: k for k, v in BINOP.items()}
CMP_SINGLE = {"=": ast.Eq, "<>": ast.NotEq, ">": ast.Lt, "<": ast.Gt, ">=": ast.LtE, "<=": ast.GtE}
LEVELS = [(5, ["\\/"]), (6, ["><"]), (7, ["/\\"]), (8, ["shl", "shr"]), (9, ["~", "+"]), (10, ["#", "//", "/", "-"])]
BLOCK_END = {"enur", "hsi", "ishno", "no", "hca", "nuur"}


def call(name: str, args: list[ast.expr]) -> ast.Call:
    return ast.Call(ast.Name(name, ast.Load()), args, [])


class Parser:
    def __init__(self, src: str, vocab: Vocab):
        self.t = lex(src)
        self.i = 0
        self.v = vocab
        self.tmp = 0

    # token helpers
    def peek(self, k: int = 0) -> tuple[str, str, int]:
        return self.t[min(self.i + k, len(self.t) - 1)]

    def at(self, text: str, k: int = 0) -> bool:
        kind, val, _ = self.peek(k)
        return val == text and kind in ("op", "name")

    def take(self, text: str | None = None) -> tuple[str, str, int]:
        tok = self.peek()
        if text is not None and not (tok[1] == text and tok[0] in ("op", "name")):
            raise VeshSyntaxError(f"line {tok[2]}: expected {text!r}, found {tok[1]!r}")
        self.i += 1
        return tok

    def skip_nl(self) -> None:
        while self.peek()[0] == "nl":
            self.i += 1

    # statements
    def module(self) -> ast.Module:
        body = self.block(set())
        if self.peek()[0] != "eof":
            raise VeshSyntaxError(f"line {self.peek()[2]}: unexpected {self.peek()[1]!r}")
        return ast.fix_missing_locations(ast.Module(body, []))

    def block(self, ends: set[str]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        while True:
            self.skip_nl()
            kind, val, line = self.peek()
            if kind == "eof" or (kind == "name" and val in ends):
                return out
            if kind == "name" and val in BLOCK_END:
                raise VeshSyntaxError(f"line {line}: unexpected {val!r}")
            out += self.statement()

    def end_line(self) -> None:
        if self.peek()[0] not in ("nl", "eof"):
            raise VeshSyntaxError(f"line {self.peek()[2]}: expected end of line, found {self.peek()[1]!r}")

    def statement(self) -> list[ast.stmt]:
        kind, val, line = self.peek()
        k = val if kind == "name" else None
        if k == "rune":
            self.take()
            name = self.take()[1]
            self.take("⟨")
            params = []
            while not self.at("⟩"):
                params.append(ast.arg(self.take()[1]))
                if self.at(";"):
                    self.take()
            self.take("⟩")
            body = self.block({"enur"})
            self.take("enur")
            return [ast.FunctionDef(name, ast.arguments([], params, None, [], [], None, []), body or [ast.Pass()],
                                    [], None, type_params=[])]
        if k == "pal":
            self.take()
            if self.peek()[0] in ("nl", "eof"):
                return [ast.Return(None)]
            v = self.expr()
            self.end_line()
            return [ast.Return(v)]
        if k == "ish":
            self.take()
            return [self.if_rest()]
        if k == "ach":
            self.take()
            tgt = self.target()
            self.take("ov")
            it = self.expr()
            self.take("::")
            body = self.block({"hca"})
            self.take("hca")
            pre, tgt2 = self.store_prelude(tgt)
            if pre:
                raise VeshSyntaxError(f"line {line}: a loop variable cannot be an indexed element")
            return [ast.For(tgt2, it, body or [ast.Pass()], [])]
        if k == "ruun":
            self.take()
            c = self.expr()
            self.take("::")
            body = self.block({"nuur"})
            self.take("nuur")
            return [ast.While(c, body or [ast.Pass()], [])]
        if k in ("snap", "skip", "nop"):
            self.take()
            self.end_line()
            return [{"snap": ast.Break, "skip": ast.Continue, "nop": ast.Pass}[k]()]
        if k == "bring":
            self.take()
            words = [self.take()[1]]
            if self.at("⟶"):
                self.take()
                names = [self.take()[1]]
                while self.at(";"):
                    self.take()
                    names.append(self.take()[1])
                self.end_line()
                node = ast.ImportFrom(self.v.p(words[0]), [ast.alias(self.v.p(n)) for n in names], 0)
                node._alien = all(w in self.v.to_py for w in words + names)
                return [node]
            while self.at(";"):
                self.take()
                words.append(self.take()[1])
            self.end_line()
            node = ast.Import([ast.alias(self.v.p(m)) for m in words])
            node._alien = all(w in self.v.to_py for w in words)
            return [node]
        if k == "swear":
            self.take()
            v = self.expr()
            self.end_line()
            return [ast.Assert(v, None)]
        # expression, assignment or augmented assignment
        start = self.i
        e = self.expr()
        if self.at("=>"):
            targets = []
            while self.at("=>"):
                self.take()
                targets.append(self.target())
            self.end_line()
            return self.assign(e, targets)
        kind2, val2, _ = self.peek()
        if kind2 == "op" and val2.endswith("=") and val2 not in ("=", "<=", ">=", "=>") and val2[:-1] in BIN_BY_TOKEN:
            self.take()
            value = self.expr()
            self.end_line()
            op = BIN_BY_TOKEN[val2[:-1]]()
            self.i = self.i
            tgt = self.to_target(e, line)
            if isinstance(tgt, ast.Name):
                return [ast.AugAssign(tgt, op, value)]
            if isinstance(tgt, ast.Subscript):                 # a⟨i⟩ op= v
                a, i = tgt.value, tgt.slice
                return [ast.Expr(call("__xl_set", [a, i, ast.BinOp(call("__xl_get", [a, i]), op, value)]))]
            raise VeshSyntaxError(f"line {line}: cannot update this target")
        del start
        self.end_line()
        return [ast.Expr(e)]

    def if_rest(self) -> ast.If:
        c = self.expr()
        self.take("::")
        body = self.block({"ishno", "no", "hsi"})
        if self.at("ishno"):
            self.take()
            return ast.If(c, body or [ast.Pass()], [self.if_rest()])
        orelse: list[ast.stmt] = []
        if self.at("no"):
            self.take()
            self.take("::")
            orelse = self.block({"hsi"})
        self.take("hsi")
        return ast.If(c, body or [ast.Pass()], orelse)

    # targets: parsed as postfix expressions, then converted
    def target(self) -> ast.expr:
        return self.to_target(self.postfix(), self.peek()[2])

    def to_target(self, e: ast.expr, line: int) -> ast.expr:
        if isinstance(e, ast.Name):
            return ast.Name(e.id, ast.Store())
        if isinstance(e, ast.Tuple):
            return ast.Tuple([self.to_target(x, line) for x in e.elts], ast.Store())
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "__xl_get":
            return ast.Subscript(e.args[0], e.args[1], ast.Store())  # marker: an indexed element
        raise VeshSyntaxError(f"line {line}: cannot assign to this expression")

    def store_prelude(self, t: ast.expr) -> tuple[list[ast.stmt], ast.expr]:
        """Replace indexed elements inside a target with temporaries; return (statements to run after, target)."""
        post: list[ast.stmt] = []

        def walk(x: ast.expr) -> ast.expr:
            if isinstance(x, ast.Subscript):
                self.tmp += 1
                name = f"__xl_t{self.tmp}"
                post.append(ast.Expr(call("__xl_set", [x.value, x.slice, ast.Name(name, ast.Load())])))
                return ast.Name(name, ast.Store())
            if isinstance(x, ast.Tuple):
                return ast.Tuple([walk(y) for y in x.elts], ast.Store())
            return x
        return post, walk(t)

    def assign(self, value: ast.expr, targets: list[ast.expr]) -> list[ast.stmt]:
        if len(targets) == 1 and isinstance(targets[0], ast.Subscript):
            t = targets[0]
            return [ast.Expr(call("__xl_set", [t.value, t.slice, value]))]
        self.tmp += 1
        holder = f"__xl_v{self.tmp}"
        out: list[ast.stmt] = [ast.Assign([ast.Name(holder, ast.Store())], value)]
        for t in targets:
            post, t2 = self.store_prelude(t)
            out.append(ast.Assign([t2], ast.Name(holder, ast.Load())))
            out += post
        if all(isinstance(t, ast.Name) for t in targets):   # plain names: no holder needed
            return [ast.Assign([ast.Name(t.id, ast.Store()) for t in targets], value)]
        return out

    # expressions
    def expr(self) -> ast.expr:
        return self.or_()

    def or_(self) -> ast.expr:
        vals = [self.and_()]
        while self.at("vu"):
            self.take()
            vals.append(self.and_())
        return vals[0] if len(vals) == 1 else ast.BoolOp(ast.Or(), vals)

    def and_(self) -> ast.expr:
        vals = [self.not_()]
        while self.at("ka"):
            self.take()
            vals.append(self.not_())
        return vals[0] if len(vals) == 1 else ast.BoolOp(ast.And(), vals)

    def not_(self) -> ast.expr:
        if self.at("nai") and not self.at("ov", 1):
            self.take()
            return ast.UnaryOp(ast.Not(), self.not_())
        return self.compare()

    def cmp_op(self) -> ast.cmpop | None:
        kind, val, _ = self.peek()
        if kind == "op" and val in CMP_SINGLE:
            self.take()
            return CMP_SINGLE[val]()
        if self.at("ov"):
            self.take()
            return ast.In()
        if self.at("nai") and self.at("ov", 1):
            self.take(), self.take()
            return ast.NotIn()
        if self.at("iz"):
            self.take()
            if self.at("nai"):
                self.take()
                return ast.IsNot()
            return ast.Is()
        return None

    def compare(self) -> ast.expr:
        left = self.binary(0)
        ops, comps = [], []
        while (op := self.cmp_op()) is not None:
            ops.append(op)
            comps.append(self.binary(0))
        return left if not ops else ast.Compare(left, ops, comps)

    def binary(self, level: int) -> ast.expr:
        if level == len(LEVELS):
            return self.unary()
        left = self.binary(level + 1)
        toks = LEVELS[level][1]
        while self.peek()[1] in toks and self.peek()[0] in ("op", "name"):
            tok = self.take()[1]
            right = self.binary(level + 1)
            left = ast.BinOp(left, BIN_BY_TOKEN[tok](), right)
        return left

    def unary(self) -> ast.expr:
        if self.at("+"):
            self.take()
            return ast.UnaryOp(ast.USub(), self.unary())
        if self.at("inv"):
            self.take()
            return ast.UnaryOp(ast.Invert(), self.unary())
        return self.power()

    def power(self) -> ast.expr:
        base = self.postfix()
        if self.at("^"):
            self.take()
            return ast.BinOp(base, ast.Pow(), self.unary())
        return base

    def postfix(self) -> ast.expr:
        e = self.atom()
        while True:
            if self.at("!("):
                self.take()
                pos, kws = [], []
                while not self.at(")"):
                    if self.peek()[0] == "name" and self.at(":", 1):
                        w = self.take()[1]
                        self.take(":")
                        kws.append(mark(ast.keyword(self.v.p(w), self.expr()), w, self.v))
                    else:
                        if kws:
                            raise VeshSyntaxError(f"line {self.peek()[2]}: positional argument after a named one")
                        if self.at("@"):
                            self.take()
                            pos.append(ast.Starred(self.postfix(), ast.Load()))
                        else:
                            pos.append(self.expr())
                    if not self.at(")"):
                        self.take(";")
                self.take(")")
                e = ast.Call(e, list(reversed(pos)), kws)
            elif self.at("::") and self.peek(1)[0] == "name":
                self.take()
                w = self.take()[1]
                e = mark(ast.Attribute(e, self.v.p(w), ast.Load()), w, self.v)
            elif self.at("⟨"):
                self.take()
                e = self.index(e)
            else:
                return e

    def index(self, base: ast.expr) -> ast.expr:
        lo = hi = st = None
        if self.at("‥"):
            self.take()
            sliced = True
        else:
            lo = self.expr()
            sliced = self.at("‥")
            if sliced:
                self.take()
        if not sliced:
            self.take("⟩")
            return call("__xl_get", [base, lo])
        if not self.at("⟩") and not self.at("by"):
            hi = self.expr()
        if self.at("by"):
            self.take()
            st = self.expr()
        self.take("⟩")
        none = ast.Constant(None)
        return call("__xl_slice", [base, lo or none, hi or none, st or none])

    def seq(self, close: str) -> list[ast.expr]:
        items = []
        while not self.at(close):
            items.append(self.expr())
            if not self.at(close):
                self.take(";")
        self.take(close)
        return items

    def comp_tail(self, elt: ast.expr, close: str) -> list[ast.comprehension]:
        gens = []
        while self.at("|"):
            self.take()
            tgt = self.target()
            self.take("ov")
            it = self.binary(0)
            ifs = []
            while self.at("??"):
                self.take()
                ifs.append(self.expr_no_pipe())
            gens.append(ast.comprehension(tgt, it, ifs, 0))
        self.take(close)
        return gens

    def expr_no_pipe(self) -> ast.expr:
        return self.expr()

    def atom(self) -> ast.expr:
        kind, val, line = self.peek()
        if kind == "num":
            self.take()
            return ast.Constant(float(val) if any(c in val for c in ".eE") else int(val))
        if kind == "str":
            self.take()
            body = val[1:-1]
            try:
                return ast.Constant(body.encode("latin-1", "backslashreplace").decode("unicode_escape"))
            except UnicodeDecodeError as e:
                raise VeshSyntaxError(f"line {line}: bad string escape") from e
        if kind == "name":
            if val in ("ja", "nej", "nul"):
                self.take()
                return ast.Constant({"ja": True, "nej": False, "nul": None}[val])
            if val in KW.values() and val not in ("by",):
                raise VeshSyntaxError(f"line {line}: unexpected keyword {val!r}")
            self.take()
            return mark(ast.Name(self.v.p(val), ast.Load()), val, self.v)
        if val == "(":
            self.take()
            if self.at("\\"):
                self.take()
                params = []
                while not self.at("->"):
                    params.append(ast.arg(self.take()[1]))
                self.take("->")
                body = self.expr()
                self.take(")")
                return ast.Lambda(ast.arguments([], params, None, [], [], None, []), body)
            first = self.expr()
            if self.at("⇢"):
                self.take()
                end = self.expr()
                st = None
                if self.at("by"):
                    self.take()
                    st = self.expr()
                self.take(")")
                return call("__xl_range", [first, end] + ([st] if st is not None else []))
            if self.at("ish"):
                self.take()
                test = self.expr()
                self.take("no")
                orelse = self.expr()
                self.take(")")
                return ast.IfExp(test, first, orelse)
            self.take(")")
            return first
        if val == "[":
            self.take()
            if self.at("]"):
                self.take()
                return ast.List([], ast.Load())
            first = self.expr()
            if self.at("|"):
                return ast.ListComp(first, self.comp_tail(first, "]"))
            rest = [first]
            if self.at(";"):
                self.take()
                rest += self.seq("]")
            else:
                self.take("]")
            return ast.List(rest, ast.Load())
        if val == "⟪":
            self.take()
            first = self.expr()
            return ast.GeneratorExp(first, self.comp_tail(first, "⟫"))
        if val == "⦅":
            self.take()
            items = []
            single = False
            while not self.at("⦆"):
                items.append(self.expr())
                if self.at(";"):
                    self.take()
                    single = self.at("⦆")
                elif not self.at("⦆"):
                    self.take(";")
            self.take("⦆")
            del single
            return ast.Tuple(items, ast.Load())
        if val == "⦃":
            self.take()
            if self.at("↦") and self.peek(1)[1] == "⦄":
                self.take(), self.take()
                return ast.Dict([], [])
            if self.at("⦄"):
                self.take()
                return ast.Set([])                          # never printed; kept for completeness
            first = self.expr()
            if self.at("↦"):
                self.take()
                keys, vals = [first], [self.expr()]
                while self.at(";"):
                    self.take()
                    keys.append(self.expr())
                    self.take("↦")
                    vals.append(self.expr())
                self.take("⦄")
                return ast.Dict(keys, vals)
            if self.at("|"):
                return ast.SetComp(first, self.comp_tail(first, "⦄"))
            items = [first]
            if self.at(";"):
                self.take()
                items += self.seq("⦄")
            else:
                self.take("⦄")
            return ast.Set(items)
        raise VeshSyntaxError(f"line {line}: unexpected {val!r}")


def parse_source(src: str, vocab: Vocab) -> ast.Module:
    return Parser(src, vocab).module()
