"""The .viba grammar: PLY tokens and productions, building `viba.viba_ast` nodes.

Internal: callers parse through `viba.viba_ast.parse`, which runs the grammar and
then the name check below. The module is here for its self-test (see the bottom)
and for that one entry.

"""

import os
import sys

if __name__ == "__main__" and __package__ is None:
    # `python3 viba/parser.py` puts viba/ (not the checkout root) on
    # sys.path, so `import viba` would fail; add the root first.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ply.lex as lex
import ply.yacc as yacc

from viba.viba_ast.nodes import (
    TypeDefinition,
    GenericDefinition,
    Import,
    Pattern,
    Sum,
    Product,
    Exponent,
    PureExponent,
    Partial,
    Tagged,
    Member,
    MemberTaken,
    TypeApp,
    Tuple,
    TypeRef,
    Constant,
    Nil,
    Never,
    Any,
    Ellipsis,
    HintBlock,
    AST,
)
from viba.viba_ast.tagged import TAGGED_NAME, fold_tagged_symbols, name_the_definitions

# ================================================================= #
# 1. LEXER DEFINITIONS
# ================================================================= #

tokens = (
    "CLASS_NAME",
    "TAGGED_CLASS_NAME",
    "FLOAT",
    "INT",
    "STRING",
    "SINGLE_STRING",
    "TRIPLE_STRING",
    "BOOLEAN",
    "ASSIGN",  # =
    "SUM_OP",  # |
    "PROD_OP",  # *
    "EXP_OP",  # <-
    "PURE_EXP_OP",  # <=
    "APPLY_OP",  # <<
    "IMPORT",  # import
    "AS",  # as
    "PATTERN",  # pattern
    "LBRACKET",  # [
    "RBRACKET",  # ]
    "LPAREN",  # (
    "RPAREN",  # )
    "LBRACE",  # {
    "RBRACE",  # }
    "COMMA",
    "NIL",
    "NEVER",
    "ANY",
    "ELLIPSIS",  # ...
    "HINT_BLOCK",  # { ... }
    "DOT",  # .
)

t_ASSIGN = r"="
t_SUM_OP = r"\|"
t_PROD_OP = r"\*"
# `<<` is listed first: PLY takes same-length tokens in definition order.
t_APPLY_OP = r"<<"  
t_EXP_OP = r"<-"
t_PURE_EXP_OP = r"<="
t_LBRACKET = r"\["
t_RBRACKET = r"\]"
t_LPAREN = r"\("
t_RPAREN = r"\)"
t_LBRACE = r"\{"
t_RBRACE = r"\}"
t_COMMA = r","
t_ELLIPSIS = r"\.\.\."


# Comment support: ignore everything from # to end of line
def t_COMMENT(t):
    r"\#.*"
    pass  # No return value means token is ignored


def t_BOOLEAN(t):
    r"true\b|false\b"
    t.value = t.value == "true"
    return t


def t_NIL(t):
    r"nil\b|void\b|None\b"
    t.value = "nil"  # canonical spelling; void/None are aliases
    return t


def t_NEVER(t):
    r"never\b"
    return t


def t_IMPORT(t):
    r"import\b"
    return t


def t_AS(t):
    r"as\b"
    return t


def t_PATTERN(t):
    r"pattern\b"
    return t


# A `-` in front of a number is part of the literal: a negative number is a
# literal like any other, so a value a host step worked out spells back out and
# a module call can be given one. There is no unary minus in the language, so a
# `-` followed by no digit stays an illegal character (t_error), and the float
# rule comes first because PLY takes the first rule that matches here.
def t_FLOAT(t):
    r"-?(\d+\.\d*|\.\d+)"
    t.value = float(t.value)
    return t


def t_INT(t):
    r"-?\d+"
    t.value = int(t.value)
    return t


def t_STRING(t):
    r'"([^\\\n]|(\\.))*?"'
    t.value = t.value[1:-1]
    return t


def t_TRIPLE_STRING(t):
    r"'''[\s\S]*?'''"
    # Preserve the content exactly as-is (including newlines and spaces)
    # Just strip the opening and closing triple quotes
    t.value = t.value[3:-3]
    return t


def t_SINGLE_STRING(t):
    r"'([^\\\n]|(\\.))*?'"
    t.value = t.value[1:-1]
    return t


def t_ANY(t):
    r"Any\b"
    return t


def t_TAGGED_CLASS_NAME(t):
    r"\$\w+"
    return t


def t_CLASS_NAME(t):
    r"\w+"
    return t


# A `.` appears only between names, or between a name and an application: a token, not a name part.
# The dot must come after t_FLOAT (`.5` is a float) and avoid `...` (ellipsis) and `5.` (a float).
def t_DOT(t):
    r"\.(?![\d.])"
    return t


def t_HINT_BLOCK(t):
    r'\{'
    depth = 1
    start = t.lexer.lexpos
    lexdata = t.lexer.lexdata
    while depth > 0:
        if start >= len(lexdata):
            raise SyntaxError(
                f"Viba parse error: unterminated hint block at line {t.lexer.lineno}")
        c = lexdata[start]
        if c == '\n':
            t.lexer.lineno += 1
        elif c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
        start += 1
    # Value is everything between the outer { and }
    t.value = HintBlock(lexdata[t.lexer.lexpos : start - 1])
    t.lexer.lexpos = start
    return t


# \r is a line ending, not content: a file with CRLF in the source parses
# the same as one with LF (the descriptor layer normalises it too).
t_ignore = " \t\r"


def t_newline(t):
    r"\n+"
    t.lexer.lineno += len(t.value)


def t_error(t):
    """Raise on an illegal character, like `p_error` does on a bad token: a
    character the grammar has no word for means this source does not compile.
    Skipping it would turn `A @ B` into `A B`, and the caller would never
    know."""
    raise SyntaxError(
        f"Viba parse error: illegal character {t.value[0]!r} at line {t.lexer.lineno}")


lexer = lex.lex()

# ================================================================= #
# 2. PARSER DEFINITIONS
# ================================================================= #


def p_program(p):
    """program : statement_list
    | epsilon"""
    p[0] = p[1] if p[1] else []


def p_statement_list(p):
    """statement_list : statement
    | statement statement_list"""
    if len(p) == 2:
        p[0] = [p[1]]
    else:
        p[0] = [p[1]] + p[2]


def p_statement(p):
    """statement : definition
    | import_stmt
    | pattern_stmt"""
    p[0] = p[1]


def p_definition(p):
    """definition : type_definition
    | generic_definition"""
    p[0] = p[1]


# The builtin containers are builtin, not names: nothing may define one, and
# no generic may take one as a parameter. The check runs over the parsed
# definitions — raising inside a grammar action would be swallowed by PLY's
# error recovery, and the definition would vanish from the tree instead.
BUILTIN_TYPE_NAMES = {
    "list": "a builtin container",
    "set": "a builtin container",
    "dict": "a builtin container",
    "ListLiteral": "a builtin literal constructor",
    "SetLiteral": "a builtin literal constructor",
    "DictLiteral": "a builtin literal constructor",
    TAGGED_NAME: "a builtin tag constructor",
}


def _reject_builtin_name(name: str, position: str) -> None:
    if name in BUILTIN_TYPE_NAMES:
        raise SyntaxError(
            f"Viba parse error: {name} is {BUILTIN_TYPE_NAMES[name]}; "
            f"it cannot be {position}")


def check_definition_names(definitions) -> None:
    """Refuse a builtin type name on the left of `=`."""
    for node in definitions:
        if isinstance(node, TypeDefinition):
            _reject_builtin_name(node.name, "a definition name")
        elif isinstance(node, GenericDefinition):
            _reject_builtin_name(node.name, "a definition name")
            for param in node.generic_params or []:
                _reject_builtin_name(param, "a generic parameter")


def p_partial_expr(p):
    """partial_expr : partial_expr APPLY_OP adt_expr
    | member_head APPLY_OP adt_expr
    | adt_expr"""
    if len(p) == 4:
        p[0] = Partial(p[1], p[3])
        # The line this call stands on: a stack frame is a call site. The
        # apply operator is a token, so its line is the line; the symbols around
        # it are nonterminals, and ply keeps no line for those. The head carries
        # it too: a call is named by its head.
        p[0].lineno = p.lineno(2)
        p[1].lineno = p.lineno(2)
    else:
        p[0] = p[1]


# `$tag << X << a` is `X.tag << a`: the tag heads a chain and names a member of
# the first argument, which is why it is a production of its own — a bare `$tag`
# is no value, and no rule spells one.
def p_member_head(p):
    """member_head : TAGGED_CLASS_NAME"""
    p[0] = Member(p[1])


def p_type_definition(p):
    """type_definition : CLASS_NAME ASSIGN partial_expr"""
    p[0] = TypeDefinition(p[1], p[3])
    # The line the definition starts on: a tool that slices a file writes the
    # definition back out, and has to say where it came from.
    p[0].lineno = p.lineno(1)


def p_generic_definition(p):
    """generic_definition : CLASS_NAME LBRACKET CLASS_NAME type_param_list RBRACKET ASSIGN partial_expr"""
    p[0] = GenericDefinition(p[1], [p[3]] + p[4], p[7])
    p[0].lineno = p.lineno(1)


def p_import_stmt(p):
    """import_stmt : IMPORT class_path optional_alias"""
    p[0] = Import(p[2], p[3])
    p[0].lineno = p.lineno(1)


def p_class_path(p):
    """class_path : CLASS_NAME
    | class_path DOT CLASS_NAME"""
    p[0] = p[1] if len(p) == 2 else f"{p[1]}.{p[3]}"


def p_pattern_stmt(p):
    """pattern_stmt : PATTERN partial_expr"""
    p[0] = Pattern(p[2])
    p[0].lineno = p.lineno(1)


def p_optional_alias(p):
    """optional_alias : AS CLASS_NAME
    | epsilon"""
    p[0] = p[2] if len(p) > 2 else None


def p_type_param_list(p):
    """type_param_list : COMMA CLASS_NAME type_param_list
    | epsilon"""
    if len(p) > 2:
        p[0] = [p[2]] + p[3]
    else:
        p[0] = []


# --- ADT Hierarchy ---


def p_adt_expr(p):
    """adt_expr : adt_expr SUM_OP product_expr
    | product_expr"""
    if len(p) == 4:
        p[0] = Sum(p[1], p[3])
    else:
        p[0] = p[1]


def p_product_expr(p):
    """product_expr : product_expr PROD_OP exponent_expr
    | exponent_expr"""
    if len(p) == 4:
        p[0] = Product(p[1], p[3])
    else:
        p[0] = p[1]


def p_exponent_expr(p):
    """exponent_expr : exponent_expr EXP_OP unary_expr
    | exponent_expr PURE_EXP_OP unary_expr
    | unary_expr"""
    if len(p) == 4:
        p[0] = (PureExponent if p[2] == "<=" else Exponent)(p[1], p[3])
        # The link's own line: a checker says where a key was written.
        p[0].lineno = p.lineno(2)
    else:
        p[0] = p[1]


def p_unary_expr(p):
    """unary_expr : tag_path member_expr
    | member_expr"""
    if len(p) == 3:
        p[0] = Tagged(p[1], p[2])
    else:
        p[0] = p[1]


def p_tag_path(p):
    """tag_path : TAGGED_CLASS_NAME
    | tag_path DOT CLASS_NAME"""
    p[0] = p[1] if len(p) == 2 else f"{p[1]}.{p[3]}"


# `a.b` takes a member: a name is one segment, so the taking happens wherever the dot stands,
# and `g[T].value` takes a member of the module that application picked.
def p_member_expr(p):
    """member_expr : member_expr DOT CLASS_NAME
    | type_app_expr"""
    if len(p) == 4:
        p[0] = MemberTaken(p[1], p[3])
    else:
        p[0] = p[1]


# A dot is not part of a name, so `m.Hint` is one name put together by a grammar action (after
# `import m`, `m.Hint[$x]` uses that name): the same holds on the `$` side (`$env.scope`).
def p_name_tail(p):
    """name_tail : DOT CLASS_NAME name_tail
    | epsilon"""
    p[0] = "." + p[2] + p[3] if len(p) == 4 else ""


def p_type_app_expr(p):
    """type_app_expr : CLASS_NAME name_tail optional_type_args
    | type_app_expr HINT_BLOCK
    | primary_expr"""
    if len(p) == 3 and isinstance(p[2], HintBlock):
        # `A { h }` is the sugar for `A * { h }`: the hint belongs to the type
        # it stands next to, and it can be repeated (`A { h } { i }`). `A`
        # itself may be `nil` (`void { h }` is the bare `{ h }`), a name, a
        # generic application, or a parenthesized type.
        p[0] = Product(p[1], p[2])
        return
    if len(p) == 4:
        name = p[1] + p[2]
        if p[3] is not None:
            p[0] = TypeApp(name, p[3])
        else:
            p[0] = TypeRef(name)
        p[0].lineno = p.lineno(1)
    else:
        p[0] = p[1]


def p_optional_type_args(p):
    """optional_type_args : LBRACKET partial_expr adt_arg_list RBRACKET
    | LBRACKET RBRACKET
    | epsilon"""
    if len(p) == 5:
        p[0] = [p[2]] + p[3]
    elif len(p) == 3:
        p[0] = []
    else:
        p[0] = None


def p_adt_arg_list(p):
    """adt_arg_list : COMMA partial_expr adt_arg_list
    | epsilon"""
    if len(p) > 2:
        p[0] = [p[2]] + p[3]
    else:
        p[0] = []


# ================================================================= #
# PARSER RULES: TUPLE & PRIMARY EXPRESSIONS
# ================================================================= #


def p_adt_expr_list(p):
    """adt_expr_list : partial_expr COMMA partial_expr
    | partial_expr COMMA adt_expr_list"""
    # Flattens comma-separated expressions into a Python list
    if len(p) == 4 and not isinstance(p[3], list):
        p[0] = [p[1], p[3]]
    else:
        p[0] = [p[1]] + p[3]


def p_adt_expr_list_empty(p):
    "adt_expr_list :"
    # The empty production exists so () reaches the tuple rule as an
    # empty list: () is the EMPTY TUPLE (its own node, |()| = 1).
    p[0] = []


def p_primary_expr(p):
    """primary_expr : CLASS_NAME
    | literal
    | NIL
    | NEVER
    | ANY
    | ELLIPSIS
    | LPAREN partial_expr RPAREN
    | LPAREN adt_expr_list RPAREN
    | HINT_BLOCK"""
    # 1. Handle atomic units (Length 2)
    if len(p) == 2:
        val = p[1]
        if isinstance(val, AST):
            # Literal (Constant), HINT_BLOCK (HintBlock): pass through
            p[0] = val
        elif val == "nil":
            p[0] = Nil()
        elif val == "never":
            p[0] = Never()
        elif val == "Any":
            p[0] = Any()
        elif val == "...":
            p[0] = Ellipsis()
        else:
            # Simple type reference
            p[0] = TypeRef(val)
            p[0].lineno = p.lineno(1)

    # 2. Parentheses: empty list () is the EMPTY TUPLE (its own node,
    # |()| = 1); a non-empty list is Tuple; a lone expr is grouping.
    else:
        content = p[2]
        if isinstance(content, list):
            # (A, B, C) is a Tuple: positional product, order matters,
            # and () is its nullary form. Neither is sugar for the
            # tagged product `*` — distinct nodes at every layer.
            p[0] = Tuple(content)
        else:
            # Standard grouping: ( adt_expr )
            p[0] = content


def p_literal(p):
    """literal : FLOAT
    | INT
    | STRING
    | SINGLE_STRING
    | TRIPLE_STRING
    | BOOLEAN"""
    p[0] = Constant(p[1])


def p_epsilon(p):
    "epsilon :"
    p[0] = None


def p_error(p):
    """Raise on a syntax error: callers must be able to tell that this
    source does not compile."""
    if p:
        raise SyntaxError(f"Viba parse error: unexpected {p.value!r} at line {p.lineno}")
    raise SyntaxError("Viba parse error: unexpected EOF")


parser = yacc.yacc()

# ================================================================= #
# 3. THE GRAMMAR, AS SOURCE
# ================================================================= #

# The productions as they are met in the source: `program` down to the
# literal, each layer above the next. PLY does not care for the order, the
# README does. `epsilon` is left out: it is the empty production, not a
# syntactic category.
GRAMMAR_ORDER = (
    "program",
    "statement_list",
    "statement",
    "definition",
    "type_definition",
    "generic_definition",
    "type_param_list",
    "import_stmt",
    "pattern_stmt",
    "optional_alias",
    "class_path",
    "partial_expr",
    "member_head",
    "adt_expr",
    "product_expr",
    "exponent_expr",
    "unary_expr",
    "tag_path",
    "name_tail",
    "member_expr",
    "type_app_expr",
    "optional_type_args",
    "adt_arg_list",
    "primary_expr",
    "adt_expr_list",
    "literal",
)


def _productions():
    """`{name: [alternative, ...]}` from the `p_*` docstrings, in the order
    the rules stand. A docstring that does not open with `name :` is
    not a production (the error handler has one)."""
    found = {}
    for func_name, value in list(globals().items()):
        if not func_name.startswith("p_") or not callable(value):
            continue
        doc = (value.__doc__ or "").strip()
        head, sep, rhs = doc.partition(":")
        head = head.strip()
        if not sep or not head or not all(c.isalnum() or c == "_" for c in head):
            continue
        found.setdefault(head, []).extend(part.strip() for part in rhs.split("|"))
    return found


def grammar_text() -> str:
    """The grammar, one production per line, empty productions spelled
    `(empty)`.

    The README's Syntax section has to be this text: the self-test at the
    bottom parses the file back and compares, so a rule added here cannot
    leave the manual behind.
    """
    found = _productions()
    extra = sorted(set(found) - set(GRAMMAR_ORDER) - {"epsilon"})
    absent = sorted(set(GRAMMAR_ORDER) - set(found))
    if extra or absent:
        raise RuntimeError(
            f"GRAMMAR_ORDER is out of step with the rules: "
            f"unlisted {extra}, missing {absent}")

    lines = []
    for name in GRAMMAR_ORDER:
        alternatives = []
        for alternative in found[name]:
            spelling = " ".join(alternative.split()) or "(empty)"
            if spelling == "epsilon":
                spelling = "(empty)"
            if spelling not in alternatives:
                alternatives.append(spelling)
        lines.append(f"{name} : " + " | ".join(alternatives))
    return "\n".join(lines)


def _readme_blocks(text: str, language: str) -> list:
    """Every fenced block in `text` labelled `language`, verbatim."""
    blocks = []
    inside = False
    wanted = False
    current = []
    for line in text.splitlines():
        if line.startswith("```"):
            if inside:
                if wanted:
                    blocks.append("\n".join(current))
                inside = wanted = False
                current = []
            else:
                inside = True
                wanted = line[3:].strip() == language
            continue
        if inside:
            current.append(line)
    return blocks


def _readme_grammar(text: str) -> str:
    """The fenced block in `text` that spells the productions, verbatim."""
    for block in _readme_blocks(text, "ebnf"):
        if block.startswith("program :"):
            return block
    raise SyntaxError("no ```ebnf block opening with `program :` in the README")


def parse_source(source: str):
    """Parse one source, counting its lines from one.

    The lexer keeps `lineno` between calls, so without this a fresh one-line
    file by mistake reports the line it ended on in the file parsed before it.
    Every caller that takes a whole source goes through here, and every source
    comes out with its `tagged[...]` symbols folded into the tags
    they spell (`viba/viba_ast/tagged.py`).
    """
    lexer.lineno = 1
    statements = parser.parse(source)
    if not statements:
        return statements
    _refuse_repeated_names([n for n in statements
                            if isinstance(n, (TypeDefinition, GenericDefinition))])
    name_the_definitions(statements)
    return fold_tagged_symbols(statements)


def _refuse_repeated_names(definitions):
    """A module may not define the same name twice.

    Appearing twice, that name leaves the caller to guess which one it means, and the answer
    depends on which of the two stands first — and the order in the source is no part of the
    design. A definition is `A = …`: one name on the left, with no dot.
    """
    seen = set()
    for definition in definitions:
        if definition.name in seen:
            raise SyntaxError(
                f"Viba parse error: {definition.name} is defined twice: a module "
                f"defines each name once")
        seen.add(definition.name)


# ================================================================= #
# 4. TEST RUN
# ================================================================= #

if __name__ == "__main__":
    test_cases = [
        # 1-5: Basic Algebraic Identities & Atomic Types
        ("IdentitySum = A | never", "Sum with identity zero"),
        ("IdentityProd = A * nil", "Product with identity unit"),
        ("UnitOnly = nil", "The unit type alone"),
        ("BottomOnly = never", "The bottom type alone"),
        ("Variadic = A | B | ...", "Open sum type with ellipsis"),
        # 6-10: Literals & Constants
        ("ConfigInt = 42", "Integer literal"),
        ("ConfigFloat = 3.1415", "Float literal"),
        ("ConfigNegativeInt = -42", "Negative integer literal"),
        ("ConfigNegativeFloat = -3.1415", "Negative float literal"),
        ("ConfigNegativeBare = -.5", "Negative float with no whole part"),
        ("GivenNegative = Add << $x 0 << $y -1", "A negative literal as an argument"),
        ("ConfigBool = true * false", "Boolean literals in product"),
        ('ConfigStr = "viba_v1" * 1.0', "Mixed string and float"),
        ("ComplexLiteral = 0.5 * nil | never", "Mixed literals and identities"),
        # 10a-10e: String literals the unparser has to spell back out
        ("""QuotedStr = 'say "hi" now'""", "Single-quoted string with a double quote"),
        ('ApostropheStr = "it\'s fine"', "Double-quoted string with an apostrophe"),
        ('UnicodeStr = "中文🙂"', "Unicode string literal"),
        ("MultilineStr = '''one\ntwo'''", "Triple-quoted string spanning lines"),
        ("TrailingSlashStr = '''trail\\'''", "Triple-quoted string ending in a backslash"),
        # 10i-10j: the top type
        ("Top = Any", "The top type"),
        ("TopSum = Any | int * str", "The top inside a sum and a product"),
        # 10f-10h: partial computation, `<<`
        ("Partial = (A <- $b B <- $c C) << $b B",
         "Function with one argument given"),
        ("PartialAll = T << $c C << $b B",
         "Arguments given in the other order"),
        ("PartialNested = M << $b (P * Q)",
         "The given argument is a product"),
        ("PartialGrouped = M << (N << $a P)",
         "A `<<` given as the argument keeps its grouping"),
        # 11-15: Semantic Paths & Tagging
        ("SimpleTag = $target Output", "Basic tagged type"),
        ("NestedPath = $meta.id.hash STRING", "Nested semantic path ($a.b.c)"),
        ("TagChain = $src In * $dst Out", "Multiple tags in product"),
        ("DeepPath = $a.b.c.d.e INT", "Very deep semantic path"),
        (
            "TaggedParens = ($res Result <- $arg Input)",
            "Tagged exponent in parentheses",
        ),
        # 16-21: Exponents & Currying (Higher-order types)
        ("MapType = B <- A", "Simple function/exponent"),
        ("Stable = A <- B <= C", "A stable argument after an ordinary one"),
        ("StableChain = A <= B <= C", "A chain of stable arguments"),
        ("Curried = C <- B <- A", "Nested currying (Left-associative)"),
        (
            "ComplexExponent = (Out | Error) <- In * Config",
            "Product argument to sum result",
        ),
        (
            "CurriedParens = ($ret Ret <- ($p1 A) <- ($p2 B))",
            "Nested parenthesized currying",
        ),
        (
            "AutoEncoder = ($output Out <- $input In <- $intent Intent)",
            "AE style currying",
        ),
        # 21-25: Generics & Combinations
        ("List[T] = T * List[T] | nil", "Recursive generic list"),
        ("Pair[K, V] = K * V", "Multi-parameter generic"),
        ("Option[T] = T | nil", "Standard Option type"),
        ("Result[T, E] = $ok T | $err E", "Tagged result sum type"),
        ("HLSegment[T] = $data T * $next ...", "Generic with variadic tail"),
        # 26: The "Final Boss" case
        (
            'FinalBoss[In, Out] = ($res.val Out | $res.err never) <- $cfg.mode "fast" * In * 0.99',
            "Comprehensive stress test",
        ),
        ("EmptyTuple = ()", "Empty tuple: its own node, |()| = 1"),
        ("MixedNil = A | () | nil", "Mixing empty tuple and nil in sum"),
        ("VoidAlias = void", "void is an alias of nil"),
        ("NoneAlias = None", "None is an alias of nil"),
        ("AliasMix = A * void | None", "void and None alias mix"),
        ("AE_ReturnUnit = () <- Input", "Using () as return type"),
        ("IdentitySum = A | never", "Sum with identity zero"),
        ("IdentityProd = A * nil", "Product with identity unit"),
        ("Variadic = A | B | ...", "Open sum type with ellipsis"),
        ("ConfigInt = 42", "Integer literal"),
        ("ConfigFloat = 3.1415", "Float literal"),
        ("ConfigBool = true * false", "Boolean literals"),
        ('ConfigStr = "viba_v1" * 1.0', "Mixed string and float"),
        ("SimpleTag = $target Output", "Basic tagged type"),
        ("NestedPath = $meta.id.hash STRING", "Nested semantic path"),
        ("TagChain = $src In * $dst Out", "Multiple tags"),
        ("DeepPath = $a.b.c.d.e INT", "Deep semantic path"),
        ("TaggedParens = ($res Result <- $arg Input)", "Tagged exponent"),
        ("MapType = B <- A", "Simple exponent"),
        ("Curried = C <- B <- A", "Nested currying"),
        ("AutoEncoder = ($output Out <- $input In <- $intent Intent)", "AE currying"),
        ("List[T] = T * List[T] | ()", "Recursive list with ()"),
        ("Result[T, E] = $ok T | $err E", "Tagged result"),
        (
            'FinalBoss[In, Out] = ($res.val Out | $res.err never) <- $cfg.mode "fast" * In * 0.99',
            "Comprehensive test",
        ),
        # ====== TRIPLE-QUOTED STRING TESTS (20 cases) ======
        ("TripleSimple = '''a b c'''", "Simple triple-quoted string"),
        ("TripleSingleWord = '''hello'''", "Triple-quoted with single word"),
        ("TripleMultiLine = '''line1\nline2\nline3'''", "Triple-quoted with newlines"),
        ("TripleSpaces = '''  multiple   spaces  '''", "Triple-quoted with spaces"),
        ("TripleProduct = '''text1''' * '''text2'''", "Triple-quoted strings in product"),
        ("TripleSum = '''option1''' | '''option2'''", "Triple-quoted strings in sum"),
        ("TripleExponent = '''result''' <- '''input'''", "Triple-quoted in exponent"),
        ("TripleWithTags = $tag '''value'''", "Triple-quoted with semantic tag"),
        ("TripleTuple = ('''first''', '''second''')", "Triple-quoted in tuple"),
        ("TripleNested = ('''a''' * '''b''') | '''c'''", "Nested triple-quoted expressions"),
        ("TripleGeneric = List['''item''']", "Triple-quoted as generic argument"),
        ("TripleWithNil = '''data''' * nil", "Triple-quoted with nil identity"),
        ("TripleWithNever = '''text''' | never", "Triple-quoted with never identity"),
        ("TripleEllipsis = '''base''' | ...", "Triple-quoted with ellipsis"),
        ("TripleEllipsisTail = '''head''' * ...", "Triple-quoted product with ellipsis"),
        ("TripleComplex = ($res '''OK''' | $err '''Error''') <- '''input'''", "Complex triple-quoted expression"),
        ("TripleCurried = '''C''' <- '''B''' <- '''A'''", "Triple-quoted currying"),
        ("TripleRecursive = '''item''' * TripleRecursive | nil", "Recursive with triple-quoted"),
        ("TripleVariadic = '''a''' | '''b''' | '''c''' | ...", "Multiple triple-quoted sum with ellipsis"),
        ("TripleFinal = ('''x''' * '''y''', '''z''')", "Triple-quoted in nested tuple"),
        # ====== SINGLE-QUOTED STRING TESTS (20 cases) ======
        ("SingleSimple = 'a b c'", "Simple single-quoted string"),
        ("SingleWord = 'hello'", "Single word in single quotes"),
        ("SingleSpaces = '  multiple   spaces  '", "Single-quoted with spaces"),
        ("SingleProduct = 'text1' * 'text2'", "Single-quoted strings in product"),
        ("SingleSum = 'option1' | 'option2'", "Single-quoted strings in sum"),
        ("SingleExponent = 'result' <- 'input'", "Single-quoted in exponent"),
        ("SingleWithTags = $tag 'value'", "Single-quoted with semantic tag"),
        ("SingleTuple = ('first', 'second')", "Single-quoted in tuple"),
        ("SingleNested = ('a' * 'b') | 'c'", "Nested single-quoted expressions"),
        ("SingleGeneric = List['item']", "Single-quoted as generic argument"),
        ("SingleWithNil = 'data' * nil", "Single-quoted with nil identity"),
        ("SingleWithNever = 'text' | never", "Single-quoted with never identity"),
        ("SingleEllipsis = 'base' | ...", "Single-quoted with ellipsis"),
        ("SingleEllipsisTail = 'head' * ...", "Single-quoted product with ellipsis"),
        ("SingleComplex = ($res 'OK' | $err 'Error') <- 'input'", "Complex single-quoted expression"),
        ("SingleCurried = 'C' <- 'B' <- 'A'", "Single-quoted currying"),
        ("SingleRecursive = 'item' * SingleRecursive | nil", "Recursive with single-quoted"),
        ("SingleVariadic = 'a' | 'b' | 'c' | ...", "Multiple single-quoted sum with ellipsis"),
        ("SingleFinal = ('x' * 'y', 'z')", "Single-quoted in nested tuple"),
        # ====== MIXED STRING TYPE TESTS (10 cases) ======
        ("MixedSingleDouble = 'single' * \"double\"", "Single and double quotes together"),
        ("MixedDoubleSingle = \"double\" | 'single'", "Double and single quotes together"),
        ("MixedTripleSingle = '''triple''' * 'single'", "Triple and single quotes together"),
        ("MixedAll = 'one' * \"two\" | '''three'''", "All three string types together"),
        ("MixedWithTypes = 'text' * 42 * 3.14 * \"str\"", "Mixed with number literals"),
        ("MixedInTuple = ('first', \"second\", 'third')", "Mixed quotes in tuple"),
        ("MixedInSum = 'a' | \"b\" | 'c'", "Mixed quotes in sum"),
        ("MixedInExponent = 'result' <- (\"input1\" * 'input2')", "Mixed quotes in exponent"),
        ("MixedTagged = $tag 'val' * $other \"val2\"", "Mixed quotes with tags"),
        ("MixedComplex = ('''A''' | 'B') <- (\"x\" * 'y' * '''z''')", "Complex mixed quotes"),
        # ====== CODE BLOCK TESTS ======
        ("HintBlockBasic = {hello}", "Simple hint block"),
        ("HintBlockWithSpaces = {  some text  }", "Hint block with spaces"),
        ("HintBlockMultiLine = {line1\nline2\nline3}", "Hint block with newlines"),
        ("HintBlockNested = {outer {inner} end}", "Nested hint block"),
        ("HintBlockDeepNested = {a {b {c {d} c} b} a}", "Deeply nested hint block"),
        ("HintBlockInProduct = {fn} * {config}", "Hint blocks in product"),
        ("HintBlockInSum = {opt1} | {opt2}", "Hint blocks in sum"),
        ("HintBlockInExponent = {result} <- {input}", "Hint blocks in exponent"),
        ("HintBlockTagged = $tag {value}", "Tagged hint block"),
        ("HintBlockMixed = {code} * nil | never", "Hint block with identities"),
        ("HintBlockWithTuple = ({a}, {b})", "Hint blocks in tuple"),
        ("HintBlockGeneric = List[{item}]", "Hint block as generic arg"),
        ("EmptyApp = ListLiteral[]", "Application of no arguments"),
        ("EmptyAppInSum = ListLiteral[] | nil", "Empty application in a sum"),
        ("HintBlockComplex = ({res {OK} | {err}} <- {inp})", "Complex hint block expression"),
        # ====== HINTS ATTACHED TO A TYPE (`A { h }`) ======
        ("HintAttached = str { 名字 }", "A hint attached to a name"),
        ("HintAttachedField = Object * $name str { 名字 }", "A field's hint"),
        ("HintAttachedGeneric = list[int { 0 .. 100 }] { 长度固定为 5 }",
         "Hints inside and after a generic"),
        ("HintAttachedChain = a.b.c { 名字 }", "A hint after a dotted name"),
        ("HintAttachedTwice = A { h } { i }", "Two hints in a row"),
        ("HintAttachedProduct = A * B { h }", "A hint on the right member"),
        ("HintAttachedSum = A | B { h }", "A hint on a sum's right side"),
        ("HintAttachedExponent = A <- B { h }", "A hint on the argument"),
        ("HintAttachedGrouped = (A * B) { h }", "A hint on a parenthesized type"),
        ("HintAttachedVoid = void { h }", "A hint on the unit"),
        ("HintAttachedTagged = $x str { h }", "A hint under a tag"),
        ("HintAttachedSingle = 1 { h }", "A hint on a literal"),
        # ====== IMPORT TESTS ======
        ("import numpy", "Plain import"),
        ("import fx.graph", "Dotted module import"),
        ("import torch as t", "Aliased import"),
        ("import a.b.c as abc", "Dotted aliased import"),
        (
            "import numpy\nimport torch as t\nTensor = t.Tensor * numpy.ndarray",
            "Imports before definitions",
        ),
        ("Crlf = int\r\nCrlf2 = str\r\n", "A source with CRLF line endings"),
        # ====== PATTERN TESTS ======
        ("pattern bool | int | float | str\nKnown = true",
         "A pattern line restricting a parameter"),
        ("pattern A\nExtracted = A", "A pattern line extracting a parameter"),
        ("pattern A <- (() | nil)\nRet = A",
         "A pattern line whose parameter is a function"),
        ("pattern list[A]\nElement = A",
         "A pattern line whose parameter is a container"),
        ('X = tagged["a", int]', "A tag whose symbol is a string in the source"),
        ("X = tagged[name, int]", "A tag whose symbol is a name"),
    ]

    # Sources that must not compile: a caller has to be able to tell. The name
    # check that lives outside the grammar (a builtin container on the left) is
    # run here too, the way `viba_ast.parse` runs it.

    error_cases = [
        ("X = (A * B", "An unclosed parenthesis"),
        ("X = A |", "A sum with no right side"),
        ("X =", "A definition with no body"),
        ("X = -A", "A minus sign with no number after it: there is no unary minus"),
        ("X = A @ B", "An illegal character"),
        ("X = {never closed", "A hint block that never closes"),
        ("import", "An import with no module name"),
        ("X = $x int $y", "Two tags with no operator between them"),
        ("X = A B", "Two names with no operator between them"),
        ("X = 1.2.3", "A malformed float"),
        ("list = int", "A builtin container as a definition name"),
        ("W[list] = int", "A builtin container as a generic parameter"),
        ("pattern", "A pattern line with no pattern"),
        ("pattern = int", "pattern is a keyword, not a definition name"),
        ("tagged = int", "tagged is a builtin, not a definition name"),
        ('X = tagged["a b", int]', "A symbol that is no name"),
        ("X = tagged[1, int]", "A number where the symbol goes"),
        ("X = tagged[a, b, c]", "A tag with too many arguments"),
    ]

    print(f"{'TEST CASE':<50} | {'STATUS'}")
    print("-" * 65)

    success_count = 0
    for code, desc in test_cases:
        try:
            parse_source(code)
            print(f"{desc:<50} | SUCCESS")
            success_count += 1
        except Exception as e:
            print(f"{desc:<50} | FAILED: {e}")

    print("-" * 65)
    print(f"Passed {success_count}/{len(test_cases)} tests.")
    print()
    print("These must fail: a source that does not compile has to raise.")
    print("-" * 65)

    error_count = 0
    for code, desc in error_cases:
        try:
            check_definition_names(parse_source(code) or [])
            print(f"{desc:<50} | DID NOT RAISE")
        except SyntaxError as e:
            print(f"{desc:<50} | RAISED: {e}")
            error_count += 1
        except Exception as e:                    # the wrong exception
            print(f"{desc:<50} | {type(e).__name__}: {e}")

    # The line count starts over with each source: a fresh one-line file says
    # line 1, whatever the file parsed before it ended on.
    parse_source("A = int\nB = int\nC = int\n")
    try:
        parse_source("X = -A")
        print(f"{'a fresh source counts from line 1':<50} | DID NOT RAISE")
    except SyntaxError as e:
        if "line 1" in str(e):
            error_count += 1
        print(f"{'a fresh source counts from line 1':<50} | {e}")

    # The reference chapter's syntax section is this module's grammar: it spells
    # the productions out, or it is telling the caller something else.
    print("-" * 65)
    doc_count = 0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    readme = os.path.join(root, "README.md")
    reference = os.path.join(root, "viba", "core", "viba-reference.md")
    try:
        with open(reference, encoding="utf-8") as handle:
            manual = handle.read()
    except OSError as e:
        manual = None
        print(f"{'the reference is readable':<50} | {type(e).__name__}: {e}")

    if manual is not None:
        try:
            grammar = _readme_grammar(manual)
            expected = grammar_text()
            if grammar == expected:
                doc_count += 1
                print(f"{'the reference spells this grammar':<50} | OK "
                      f"({len(expected.splitlines())} productions)")
            else:
                print(f"{'the reference spells this grammar':<50} | OUT OF DATE")
                print("--- the grammar in viba/parser.py ---")
                print(expected)
                print("--- the grammar in viba/core/viba-reference.md ---")
                print(grammar)
        except Exception as e:                      # a stale GRAMMAR_ORDER, no block
            print(f"{'the reference spells this grammar':<50} | {type(e).__name__}: {e}")

    # Every chapter — the two indexes under viba/wiki/ and viba/exec/, the
    # documents beside them, and this README — is taken as a source too: a
    # sample that does not compile is teaching a mistake. The docs of the layers
    # above live in another repository.
    try:
        blocks = 0
        core = os.path.join(root, "viba", "core")
        data = os.path.join(root, "viba", "core", "data")
        wiki = os.path.join(root, "viba", "wiki")
        run = os.path.join(root, "viba", "exec")
        chapters = [(readme, "README.md"),
                    (os.path.join(core, "README.md"), "viba/core/README.md"),
                    (os.path.join(wiki, "README.md"), "viba/wiki/README.md"),
                    (os.path.join(run, "README.md"), "viba/exec/README.md")]
        for directory, name in ((core, "viba-reference.md"), (core, "viba-style.md"),
                                (core, "viba-pattern.md"),
                                (core, "viba-is-sub-type.md"),
                                (core, "viba-static-check-stable-funcs.md"),
                                (core, "viba_builder.md"),
                                (data, "viba-data.md"), (data, "viba-reflect.md"),
                                (data, "viba-serialize.md"), (data, "viba-is-complete.md"),
                                (wiki, "viba-extract-sub-repo.md"),
                                (wiki, "viba-check-convertable-to-json-schema.md"),
                                (wiki, "viba-convert-to-json-schema.md"),
                                (wiki, "viba-check-tag-and-inline.md"),
                                (wiki, "viba-repomix.md"),
                                (wiki, "viba-markdown-as-directory.md"),
                                (run, "viba_tutorial.md"), (run, "viba-interpreter-design.md"),
                                (run, "viba-reenact.md"), (core, "viba-lint.md")):
            chapters.append((os.path.join(directory, name),
                             os.path.relpath(os.path.join(directory, name), root)))
        for path, _name in chapters:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            samples = _readme_blocks(text, "viba")
            for sample in samples:
                check_definition_names(parse_source(sample) or [])
            blocks += len(samples)
        doc_count += 1
        print(f"{'every .viba sample in the docs compiles':<50} | OK "
              f"({blocks} blocks: {', '.join(name for _path, name in chapters)})")
    except Exception as e:
        print(f"{'every .viba sample in the docs compiles':<50} | "
              f"{type(e).__name__}: {e}")

    print("-" * 65)
    print(f"Passed {success_count}/{len(test_cases)} tests, "
          f"{error_count}/{len(error_cases) + 1} error tests, "
          f"{doc_count}/2 documentation checks.")
