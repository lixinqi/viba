"""Tests for static_check_stable_funcs.

Each case writes a small module into a temporary directory and asks the check
about it. `Ok(None)` is "every function here is stable"; an `Err` names the first
thing that is not.

    python3 tests/test_static_check_stable_funcs.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from viba.static_check_stable_funcs import static_check_stable_funcs
from viba.type import Err, Ok
from viba.wiki import markdown

PASS = FAIL = 0

STABLE = """__decl__ =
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

UNSTABLE = """__decl__ =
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
        write("stable_module", STABLE)
        write("unstable_module", UNSTABLE)
        write("types", "Point = Object * $x int * $y int\n")
        write("nonstable", """__decl__ =
    int
  <- $env Env
  <- $b int
  <= $k int

args = __get_args__ << __decl__

__impl__ = args.b
""")
        write("local_unstable", """__decl__ =
    int
  <- $env Env
  <= $k int

g = int <- $env Env <- $x int

args = __get_args__ << __decl__

__impl__ = g << args.env << args.k
""")
        write("local_stable", """__decl__ =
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
        write("calls_stable", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

import stable_module

__impl__ = stable_module << (args.env.sub_env << args.env << "stable_module") << args.k
""")
        write("calls_unstable", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

import unstable_module

__impl__ = unstable_module << (args.env.sub_env << args.env << "unstable_module")
""")
        write("member_stable", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

import stable_module

__impl__ = stable_module.f << (args.env.sub_env << args.env << "stable_module") << args.k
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
        write("generic_unstable", """g[T] =
     int
  <- $env Env
  <- $x T
""")
        write("nonstable_member", """__decl__ =
     int
  <- $env Env
  <- $other (Object * $x int)
  <= $k int

args = __get_args__ << __decl__

__impl__ = add << args.env << args.other.x << args.k
""")
        write("env_key_local", """__decl__ =
    int
  <- $env Env
  <= $k int

g =
     int
  <- $x int
  <= $env Env

args = __get_args__ << __decl__

__impl__ = add << args.env << args.k << 1
""")
        write("env_data_member", """__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

__impl__ = args.env.sub_env
""")
        write("env_data_root", """__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

__impl__ = args.env.root
""")
        write("member_owner", """f = int <- $env Env <- $x int
""")
        write("member_unstable", """__decl__ =
    int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

import member_owner

__impl__ = member_owner.f << (args.env.sub_env << args.env << "member_owner") << args.k
""")
        write("deep_unstable_parameter", """__decl__ =
     int
  <- $env Env
  <= $k (int * (str * unstable[int]))

args = __get_args__ << __decl__

__impl__ = 1
""")
        write("unstable_as_given", """__decl__ =
     int
  <- $env Env
  <- $k unstable[int]
  <= $n int

args = __get_args__ << __decl__

__impl__ = 1
""")
        write("unstable_parameter", """__decl__ =
    int
  <- $env Env
  <= $k unstable[int]

args = __get_args__ << __decl__

__impl__ = args.k.value
""")
        write("deep_stable_argument", """__decl__ =
    int
  <- $env Env
  <= $k int

g =
    int
  <- $env Env
  <= $x int

h =
    int
  <- $env Env
  <= $x int

args = __get_args__ << __decl__

__impl__ = g << args.env << (h << args.env << (g << args.env << args.k))
""")
        write("deep_unstable_argument", """__decl__ =
    int
  <- $env Env
  <= $k int

g =
    int
  <- $env Env
  <= $x int

h =
    int
  <- $env Env
  <= $x int

args = __get_args__ << __decl__

import escape

answer = escape << (args.env.sub_env << args.env << "escape") << $x args.k

__impl__ = g << args.env << (h << args.env << answer)
""")
        write("escape", """__decl__ =
    unstable[int]
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

__impl__ =
    Object
  * $value args.k
""")
        write("calls_escape_answer", """__decl__ =
    int
  <- $env Env
  <= $k int

g =
    int
  <- $env Env
  <= $x int

args = __get_args__ << __decl__

import escape

answer = escape << (args.env.sub_env << args.env << "escape") << $x args.k

__impl__ = g << args.env << $x answer
""")
        write("calls_escape_payload", """__decl__ =
    int
  <- $env Env
  <= $k int

g =
    int
  <- $env Env
  <= $x int

args = __get_args__ << __decl__

import escape

answer = escape << (args.env.sub_env << args.env << "escape") << $x args.k

__impl__ = g << args.env << $x answer.value
""")
        write("parts_escape", """__decl__ =
    unstable[$name str * $age stable[int]]
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

__impl__ =
    Object
  * $value
    (
        $name "x"
      * $age (Object * $value args.k)
    )
""")
        write("calls_escape_stable_part", """__decl__ =
    int
  <- $env Env
  <= $k int

g =
    int
  <- $env Env
  <= $x int

args = __get_args__ << __decl__

import parts_escape

answer = parts_escape << (args.env.sub_env << args.env << "parts_escape") << $x args.k

__impl__ = g << args.env << $x answer.value.age.value
""")
        write("nested_escape", """__decl__ =
    (
        Object
      * $title str
      * $payload unstable[$name str * $age stable[int]]
    )
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

__impl__ =
    Object
  * $title "card"
  * $payload
    (
        Object
      * $value
        (
            $name "x"
          * $age (Object * $value args.k)
        )
    )
""")
        write("nested_unstable_parameter", """__decl__ =
    int
  <- $env Env
  <= $k (int * unstable[str])

args = __get_args__ << __decl__

__impl__ = 1
""")
        # ---- the stable value vocabulary ----
        def stable_answer(name: str, answer: str, extra: str = "",
                          parameter: str = "<= $x int") -> None:
            """A module whose `f` answers `answer` (and a `__decl__` that passes)."""
            write(name, f"""__decl__ =
    int
  <- $env Env
  <= $k int

{extra}f =
    {answer}
  <- $env Env
  {parameter}

args = __get_args__ << __decl__

__impl__ = args.k
""")

        stable_answer("answer_int", "int")
        stable_answer("answer_str", "str")
        stable_answer("answer_bool", "bool")
        stable_answer("answer_nil", "nil")
        stable_answer("answer_range", "types.Region1D",
                      extra="import stable_val.types as types\n\n")
        stable_answer("answer_absolute", "types.AbsoluteRange",
                      extra="import stable_val.types as types\n\n")
        stable_answer("answer_gaussian", "types.GaussianValue",
                      extra="import stable_val.types as types\n\n")
        stable_answer("answer_range4", "types.Region4D",
                      extra="import stable_val.types as types\n\n")
        stable_answer("answer_fuzzy", "impl.FuzzyString",
                      extra="import stable_val.impl as impl\n\n")
        stable_answer("answer_unit_float", "impl.float0to1",
                      extra="import stable_val.impl as impl\n\n")
        stable_answer("answer_escape_list", "unstable[list[int]]")
        stable_answer("answer_escape_parts",
                      "unstable[$name str * $age stable[int]]")
        stable_answer("answer_float", "float")
        stable_answer("answer_list", "list[int]")
        stable_answer("answer_function", "$cb (int <- $env Env)")
        stable_answer("answer_any", "Any")
        stable_answer("answer_product", "($x int * $y int)")
        stable_answer("answer_marker", "stable[int]")

        stable_answer("marker_range", "unstable[$a str * $b stable[types.Region2D]]",
                      extra="import stable_val.types as types\n\n")
        stable_answer("marker_unit_float",
                      "unstable[$a str * $b stable[impl.float0to1]]",
                      extra="import stable_val.impl as impl\n\n")
        stable_answer("marker_float", "unstable[$a str * $b stable[float]]")
        stable_answer("marker_list", "unstable[$a str * $b stable[list[int]]]")
        stable_answer("marker_unstable", "unstable[$a str * $b stable[unstable[int]]]")
        stable_answer("marker_nested", "unstable[$a str * $b stable[stable[int]]]")
        stable_answer("marker_stable_value",
                      "unstable[$a str * $b stable[types.StableValue]]",
                      extra="import stable_val.types as types\n\n")
        stable_answer("marker_parameter", "int", parameter="<= $x stable[float]")
        stable_answer("marker_parameter_ok", "int", parameter="<= $x stable[int]")
        stable_answer("answer_product_ok", "($a int * $b str)")
        stable_answer("answer_list_ok", "list[int]")
        stable_answer("answer_list_float", "list[float]")
        stable_answer("answer_times", "(int * float)")
        stable_answer("answer_tuple_float", "(int, float)")
        stable_answer("answer_range_list", "list[types.Region1D]",
                      extra="import stable_val.types as types\n\n")
        stable_answer("answer_literal", "5")
        stable_answer("answer_marker_product", "stable[$a int * $b str]")
        stable_answer("answer_marker_product_float", "stable[$a int * $b float]")

        def run(name: str):
            return static_check_stable_funcs([str(directory)], name)

        passes("a stable module passes", run("stable_module"))
        # The stable value vocabulary: an answer is one of the `StableValue`
        # kinds, or an `unstable[...]` (the escape).
        for name, label in (("answer_int", "int"), ("answer_str", "str"),
                            ("answer_bool", "bool"), ("answer_nil", "nil"),
                            ("answer_range", "Region1D"),
                            ("answer_range4", "Region4D"),
                            ("answer_fuzzy", "FuzzyString"),
                            ("answer_unit_float", "float0to1"),
                            ("answer_escape_list", "unstable[list[int]]"),
                            ("answer_escape_parts", "a stable part")):
            passes(f"a stable answer of {label} passes", run(name))
        fails_at = None
        passes("an absolute range is a stable answer", run("answer_absolute"))
        passes("a gaussian value is a stable answer", run("answer_gaussian"))
        fails("a float answer is no stable value", run("answer_float"),
              "answers float, which is no stable value")
        fails("a float answer lists the stable values", run("answer_float"),
              "Region1D")
        fails("a float answer says how to answer it", run("answer_float"),
              "`unstable[...]`")
        passes("a list of stable values passes", run("answer_list_ok"))
        fails("a list of floats is no stable list", run("answer_list_float"),
              "its leaf float is no stable value")
        passes("a product of stable values passes", run("answer_product"))
        fails("a product with a float is no stable product", run("answer_times"),
              "its leaf float is no stable value")
        fails("a tuple with a float is no stable tuple", run("answer_tuple_float"),
              "its leaf float is no stable value")
        passes("a list of ranges passes", run("answer_range_list"))
        fails("a function-typed member is no stable answer",
              run("answer_function"), "its leaf Env is no stable value")
        fails("an `Any` answer is no stable value", run("answer_any"),
              "answers Any, which is no stable value")
        passes("a literal int answer is an int", run("answer_literal"))
        passes("a marker as the whole answer passes", run("answer_marker"))
        passes("a marker over a product of stable values passes",
               run("answer_marker_product"))
        fails("a marker over a product with a float fails",
              run("answer_marker_product_float"), "its leaf float is no stable value")
        passes("a marker over a range passes", run("marker_range"))
        passes("a marker over float0to1 passes", run("marker_unit_float"))
        passes("a marker over StableValue itself passes", run("marker_stable_value"))
        fails("a marker over float is no stable marker", run("marker_float"),
              "marks float, which is no stable value")
        passes("a marker over a list of stable values passes", run("marker_list"))
        passes("a marker over an unstable has no leaf to judge",
               run("marker_unstable"))
        passes("a marker over a marker passes", run("marker_nested"))
        fails("a marker in a parameter is checked too", run("marker_parameter"),
              "marks float, which is no stable value")
        passes("a marker over an int in a parameter passes",
               run("marker_parameter_ok"))
        passes("a module of types only passes", run("types"))
        passes("a call to a stable module passes", run("calls_stable"))
        passes("a call to a local stable function passes", run("local_stable"))
        passes("a member of a stable module passes", run("member_stable"))
        passes("a builtin operator passes", run("builtin"))
        passes("reading $env passes", run("env_read"))
        def fails_at(name: str, result, fragment: str, where: str):
            fails(name, result, fragment)
            check(f"{name}: the answer points at {where}",
                  isinstance(result, Err) and where in result.msg, True)

        fails_at("a module whose __decl__ has no key fails", run("unstable_module"),
                 "no parameter is marked", at("unstable_module", "__decl__ ="))
        fails_at("a generic function without a key fails", run("generic_unstable"),
                 "no parameter is marked", at("generic_unstable", "g[T] ="))
        fails_at("a local function without a key fails", run("local_unstable"),
                 "g is no stable function", at("local_unstable", "g ="))
        fails_at("reading a non-key argument fails", run("nonstable"),
                 "args.b", at("nonstable", "__impl__ = args.b"))
        fails_at("reading a member of a non-key argument fails",
                 run("nonstable_member"), "args.other",
                 at("nonstable_member", "args.other.x"))
        fails_at("a call to an unstable member fails", run("member_unstable"),
                 "is no stable function", at("member_owner", "f = int"))
        fails_at("a call to an unstable module fails", run("calls_unstable"),
                 "no stable function module", at("unstable_module", "__decl__ ="))
        fails_at("a stable parameter cannot be unstable",
                 run("unstable_parameter"),
                 "carries no", at("unstable_parameter", "<= $k unstable[int]"))
        fails_at("an unstable answer is not an argument", run("calls_escape_answer"),
                 "is an unstable answer", at("calls_escape_answer", "__impl__"))
        fails_at("the payload of an unstable answer is no argument either",
                 run("calls_escape_payload"), "is an unstable answer",
                 at("calls_escape_payload", "__impl__"))
        passes("a stable part of an unstable answer is an argument",
               run("calls_escape_stable_part"))
        passes("three levels of nested stable calls are arguments",
               run("deep_stable_argument"))
        fails_at("an unstable answer three levels down is no argument",
                 run("deep_unstable_argument"), "is an unstable answer",
                 at("deep_unstable_argument", "__impl__"))
        passes("an unstable part inside a stable product is the escape",
               run("nested_escape"))
        passes("the escape itself passes", run("escape"))
        passes("an unstable answer with a stable part passes", run("parts_escape"))
        fails_at("a nested unstable parameter is no stable parameter",
                 run("nested_unstable_parameter"),
                 "carries no", at("nested_unstable_parameter", "<= $k (int * unstable[str])"))
        fails_at("a deep unstable parameter is no stable parameter",
                 run("deep_unstable_parameter"),
                 "carries no",
                 at("deep_unstable_parameter", "<= $k (int * (str * unstable[int]))"))
        passes("an unstable parameter given with `<-` passes",
               run("unstable_as_given"))
        fails_at("a call through an argument fails", run("dynamic"),
                 "goes through an argument", at("dynamic", "__impl__ = args.f"))
        fails_at("a member marking $env as a stable parameter fails", run("env_member"),
                 "marks $env as a stable parameter", at("env_owner", "<= $env Env"))
        fails_at("marking $env deeper in a chain fails", run("env_key_local"),
                 "marks $env as a stable parameter", at("env_key_local", "<= $env Env"))
        fails_at("reading an environment member fails", run("env_data"),
                 "args.env.viba_path", at("env_data", "args.env.viba_path"))
        fails_at("reading another environment member fails", run("env_data_root"),
                 "args.env.root", at("env_data_root", "args.env.root"))
        fails_at("reading an environment member without calling it fails",
                 run("env_data_member"), "args.env.sub_env",
                 at("env_data_member", "args.env.sub_env"))

        # The hierarchy document: 27 modules, six levels at the longest.
        hierarchy = Path(__file__).resolve().parent / "data" / "static_check_stable_funcs"
        hierarchy_document = hierarchy / "hierarchy.viba.md"
        check("the hierarchy document is one directory's document",
              hierarchy_document.exists(), True)

        def run_hierarchy(name: str):
            return static_check_stable_funcs([str(hierarchy)], f"hierarchy.{name}")

        def named(*names):
            return [f"hierarchy.{name}" for name in names]

        hierarchy_cases = [
            ("top", True, []),
            ("stage1", True, []),
            ("stage2", True, []),
            ("stage3", True, []),
            ("stage4", True, []),
            ("leaf", True, []),
            ("stable_top", True, []),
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
            ("local_top", False, named("local_top") + ["step is no stable function"]),
            ("shared", False, named("shared") + ["unstable_func is no stable function"]),
            ("member_top", False,
             named("member_top") + ["shared.unstable_func", "no parameter is marked"]),
            ("env_key", False,
             named("env_key") + ["marks $env as a stable parameter"]),
            ("env_key_local", False,
             named("env_key_local") + ["f marks $env as a stable parameter"]),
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
            "shared": ("shared.viba", "unstable_func ="),
            "member_top": ("shared.viba", "unstable_func ="),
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

        for name, is_stable, fragments in hierarchy_cases:
            result = run_hierarchy(name)
            if is_stable:
                passes(f"hierarchy.{name} is stable", result)
            else:
                check(f"hierarchy.{name} is not stable", isinstance(result, Err), True)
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
            "local-unstable_module": """__decl__ =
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
                passes(f"a generated chain of {depth} stable_module levels passes",
                       static_check_stable_funcs([root], "level1"))
                for fault in faults:
                    for level in range(1, depth + 1):
                        write_chain(where, depth, fault, level)
                        result = static_check_stable_funcs([root], "level1")
                        check(f"a {depth}-level chain with {fault} at {level} fails",
                              isinstance(result, Err), True)
                        check(f"{depth}/l{fault}/{level}: every caller is named",
                              all(f"level{index}" in result.msg
                                  for index in range(1, level + 1)), True)

        # The entry's own input
        fails("viba_path must be a list of strings",
              static_check_stable_funcs("/tmp", "stable_module"), "viba_path")
        fails("the module name must be a dotted string",
              static_check_stable_funcs([str(directory)], ""), "module name")
        fails("a module that does not load fails",
              static_check_stable_funcs([str(directory)], "nope"),
              "cannot read the module")

    print(f"\nstatic_check_stable_funcs: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
