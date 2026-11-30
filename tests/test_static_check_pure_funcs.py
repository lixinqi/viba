"""Tests for static_check_pure_funcs.

Each case writes a small module into a temporary directory and asks the check
about it. `Ok(None)` is "every function here is pure"; an `Err` names the first
thing that is not.

    python3 tests/test_static_check_pure_funcs.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from viba.static_check_pure_funcs import static_check_pure_funcs
from viba.type import Err, Ok
from viba.wiki import markdown

PASS = FAIL = 0

PURE = """__decl__ =
    int
  <- $env Env
  <= $k int

f =
    int
  <- $env Env
  <= $x int

args = __get_args__ << __decl__

__impl__ = args.k
"""

IMPURE = """__decl__ =
    int
  <- $env Env

args = __get_args__ << __decl__

__impl__ = args.env
"""


def check(name: str, got, want):
    global PASS, FAIL
    if got is want:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {name}: expected {want}, got {got}")


def passes(name: str, result):
    check(name, isinstance(result, Ok), True)


def fails(name: str, result, fragment: str):
    if not isinstance(result, Err):
        check(f"{name} (expected an Err)", result, "an Err")
        return
    check(f"{name}: {result.msg!r} names {fragment!r}", fragment in result.msg, True)


def main():
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)

        sources = {}

        def write(name: str, source: str) -> None:
            sources[name] = source
            (directory / f"{name}.viba").write_text(source)

        def at(name: str, marker: str) -> str:
            """`<file>:<line>` of the line carrying `marker` in that module."""
            for index, text in enumerate(sources[name].splitlines(), 1):
                if marker in text:
                    return f"{directory / f'{name}.viba'}:{index}"
            raise AssertionError(f"{marker!r} is not in {name}.viba")

        write("env_owner", """env_func =
    int
  <= $env Env
""")
        write("env_data", """__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

__impl__ = add << args.env << args.n << args.env.viba_path
""")
        write("env_member", """__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

import env_owner

__impl__ = env_owner.env_func << (args.env.sub_env << args.env << "env_owner") << args.n
""")
        write("pure", PURE)
        write("impure", IMPURE)
        write("types", "Point = Object * $x int * $y int\n")
        write("nonkey", """__decl__ =
    int
  <- $env Env
  <- $b int
  <= $k int

args = __get_args__ << __decl__

__impl__ = args.b
""")
        write("local_impure", """__decl__ =
    int
  <- $env Env
  <= $k int

g = int <- $env Env <- $x int

args = __get_args__ << __decl__

__impl__ = g << args.env << args.k
""")
        write("local_pure", """__decl__ =
    int
  <- $env Env
  <= $k int

g =
    int
  <- $env Env
  <= $x int

args = __get_args__ << __decl__

__impl__ = g << args.env << args.k
""")
        write("calls_pure", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

import pure

__impl__ = pure << (args.env.sub_env << args.env << "pure") << args.k
""")
        write("calls_impure", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

import impure

__impl__ = impure << (args.env.sub_env << args.env << "impure")
""")
        write("member_pure", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

import pure

__impl__ = pure.f << (args.env.sub_env << args.env << "pure") << args.k
""")
        write("dynamic", """__decl__ =
    int
  <- $env Env
  <= $f (int <- $env Env)

args = __get_args__ << __decl__

__impl__ = args.f << args.env
""")
        write("builtin", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

__impl__ = add << args.env << args.k << 1
""")
        write("env_read", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

__impl__ = args.k
""")
        def run(name: str):
            return static_check_pure_funcs([str(directory)], name)

        passes("a pure module passes", run("pure"))
        passes("a module of types only passes", run("types"))
        passes("a call to a pure module passes", run("calls_pure"))
        passes("a call to a local pure function passes", run("local_pure"))
        passes("a member of a pure module passes", run("member_pure"))
        passes("a builtin operator passes", run("builtin"))
        passes("reading $env passes", run("env_read"))
        def fails_at(name: str, result, fragment: str, where: str):
            fails(name, result, fragment)
            check(f"{name}: the answer points at {where}",
                  isinstance(result, Err) and where in result.msg, True)

        fails_at("a module whose __decl__ has no key fails", run("impure"),
                 "no parameter is marked", at("impure", "__decl__ ="))
        fails_at("a local function without a key fails", run("local_impure"),
                 "g is no pure function", at("local_impure", "g ="))
        fails_at("reading a non-key argument fails", run("nonkey"),
                 "args.b", at("nonkey", "__impl__ = args.b"))
        fails_at("a call to an impure module fails", run("calls_impure"),
                 "no pure function module", at("impure", "__decl__ ="))
        fails_at("a call through an argument fails", run("dynamic"),
                 "goes through an argument", at("dynamic", "__impl__ = args.f"))
        fails_at("a member marking $env as a key fails", run("env_member"),
                 "marks $env as a key parameter", at("env_owner", "<= $env Env"))
        fails_at("reading an environment member fails", run("env_data"),
                 "args.env.viba_path", at("env_data", "args.env.viba_path"))

        # The hierarchy document: 27 modules, six levels at the longest.
        hierarchy = Path(__file__).resolve().parent / "data" / "static_check_pure_funcs"
        hierarchy_document = hierarchy / "hierarchy.viba.md"
        check("the hierarchy document is one directory's document",
              hierarchy_document.exists(), True)

        def run_hierarchy(name: str):
            return static_check_pure_funcs([str(hierarchy)], f"hierarchy.{name}")

        def named(*names):
            return [f"hierarchy.{name}" for name in names]

        hierarchy_cases = [
            ("top", True, []),
            ("stage1", True, []),
            ("stage2", True, []),
            ("stage3", True, []),
            ("stage4", True, []),
            ("leaf", True, []),
            ("keys_top", True, []),
            ("env_only", True, []),
            ("types_only", True, []),
            ("member_good", True, []),
            ("cycle_a", True, []),
            ("cycle_b", True, []),
            ("bad_top", False,
             named("bad_top", "bad_stage1", "bad_stage2", "bad_stage3",
                   "bad_stage4", "bad_leaf")),
            ("bad_stage1", False,
             named("bad_stage1", "bad_stage2", "bad_stage3", "bad_stage4",
                   "bad_leaf")),
            ("bad_stage2", False,
             named("bad_stage2", "bad_stage3", "bad_stage4", "bad_leaf")),
            ("bad_stage3", False, named("bad_stage3", "bad_stage4", "bad_leaf")),
            ("bad_stage4", False, named("bad_stage4", "bad_leaf")),
            ("bad_leaf", False, named("bad_leaf") + ["no parameter is marked"]),
            ("nonkey_top", False,
             named("nonkey_top", "nonkey_stage1", "nonkey_stage2",
                   "nonkey_stage3") + ["args.other"]),
            ("nonkey_stage1", False,
             named("nonkey_stage1", "nonkey_stage2", "nonkey_stage3") + ["args.other"]),
            ("nonkey_stage2", False,
             named("nonkey_stage2", "nonkey_stage3") + ["args.other"]),
            ("nonkey_stage3", False, named("nonkey_stage3") + ["args.other"]),
            ("dyn_top", False,
             named("dyn_top", "dyn_stage1") + ["goes through an argument"]),
            ("dyn_stage1", False,
             named("dyn_stage1") + ["goes through an argument"]),
            ("local_top", False, named("local_top") + ["step is no pure function"]),
            ("shared", False, named("shared") + ["impure_func is no pure function"]),
            ("member_top", False,
             named("member_top") + ["shared.impure_func", "no parameter is marked"]),
            ("env_key", False,
             named("env_key") + ["marks $env as a key parameter"]),
            ("env_key_local", False,
             named("env_key_local") + ["f marks $env as a key parameter"]),
            ("env_read", False,
             named("env_read") + ["args.env.viba_path",
                                  "environment only runs the call"]),
        ]
        expected_positions = {
            "bad_top": ("bad_leaf.viba", "__decl__ ="),
            "bad_stage1": ("bad_leaf.viba", "__decl__ ="),
            "bad_stage2": ("bad_leaf.viba", "__decl__ ="),
            "bad_stage3": ("bad_leaf.viba", "__decl__ ="),
            "bad_stage4": ("bad_leaf.viba", "__decl__ ="),
            "bad_leaf": ("bad_leaf.viba", "__decl__ ="),
            "nonkey_top": ("nonkey_stage3.viba", "__impl__ = args.other"),
            "nonkey_stage1": ("nonkey_stage3.viba", "__impl__ = args.other"),
            "nonkey_stage2": ("nonkey_stage3.viba", "__impl__ = args.other"),
            "nonkey_stage3": ("nonkey_stage3.viba", "__impl__ = args.other"),
            "dyn_top": ("dyn_stage1.viba", "__impl__ = args.f"),
            "dyn_stage1": ("dyn_stage1.viba", "__impl__ = args.f"),
            "local_top": ("local_top.viba", "step ="),
            "shared": ("shared.viba", "impure_func ="),
            "member_top": ("shared.viba", "impure_func ="),
            "env_key": ("env_key.viba", "<= $env Env"),
            "env_key_local": ("env_key_local.viba", "<= $env Env"),
            "env_read": ("env_read.viba",
                         "__impl__ = add << args.env << args.n << args.env.viba_path"),
        }
        sections = {name: lines
                    for name, lines in markdown.lines_of(hierarchy_document.read_text())}

        def document_line(section: str, marker: str) -> int:
            for text, line in sections[section]:
                if marker in text:
                    return line
            raise AssertionError(f"{marker!r} is not in {section}")

        for name, is_pure, fragments in hierarchy_cases:
            result = run_hierarchy(name)
            if is_pure:
                passes(f"hierarchy.{name} is pure", result)
            else:
                check(f"hierarchy.{name} is not pure", isinstance(result, Err), True)
                for fragment in fragments:
                    check(f"hierarchy.{name}: the answer names {fragment!r}",
                          fragment in result.msg, True)
                section, marker = expected_positions[name]
                where = f"{hierarchy_document}:{document_line(section, marker)}"
                check(f"hierarchy.{name}: the answer points at {where}",
                      where in result.msg, True)

        # Generated chains: 2..6 levels, a fault of each kind at each level. A
        # fault at a level is named by every caller above it, so the answer is
        # the call path itself.
        chain_stage = """__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

import {next}

__impl__ = {next} << (args.env.sub_env << args.env << "{next}") << args.n
"""
        chain_leaf = """__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

__impl__ = args.n
"""
        faults = {
            "no-key": """__decl__ =
    int
  <- $env Env
  <- $n int

args = __get_args__ << __decl__

__impl__ = args.n
""",
            "non-key-read": """__decl__ =
    int
  <- $env Env
  <- $other int
  <= $n int

args = __get_args__ << __decl__

__impl__ = args.other
""",
            "dynamic-call": """__decl__ =
    int
  <- $env Env
  <= $f (int <- $env Env)

args = __get_args__ << __decl__

__impl__ = args.f << args.env
""",
            "local-impure": """__decl__ =
    int
  <- $env Env
  <= $n int

step =
    int
  <- $env Env
  <- $x int

args = __get_args__ << __decl__

__impl__ = step << args.env << args.n
""",
        }

        def write_chain(where: Path, depth: int, fault=None, fault_level=0) -> None:
            for level in range(1, depth + 1):
                if fault is not None and level == fault_level:
                    source = faults[fault]
                elif level < depth:
                    source = chain_stage.format(next=f"level{level + 1}")
                else:
                    source = chain_leaf
                (where / f"level{level}.viba").write_text(source)

        with tempfile.TemporaryDirectory() as root:
            where = Path(root)
            for depth in range(2, 7):
                write_chain(where, depth)
                passes(f"a generated chain of {depth} pure levels passes",
                       static_check_pure_funcs([root], "level1"))
                for fault in faults:
                    for level in range(1, depth + 1):
                        write_chain(where, depth, fault, level)
                        result = static_check_pure_funcs([root], "level1")
                        check(f"a {depth}-level chain with {fault} at {level} fails",
                              isinstance(result, Err), True)
                        check(f"{depth}/l{fault}/{level}: every caller is named",
                              all(f"level{index}" in result.msg
                                  for index in range(1, level + 1)), True)

        # The entry's own input
        fails("viba_path must be a list of strings",
              static_check_pure_funcs("/tmp", "pure"), "viba_path")
        fails("the module name must be a dotted string",
              static_check_pure_funcs([str(directory)], ""), "module name")
        fails("a module that does not load fails",
              static_check_pure_funcs([str(directory)], "nope"),
              "cannot read the module")

    print(f"\nstatic_check_pure_funcs: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
