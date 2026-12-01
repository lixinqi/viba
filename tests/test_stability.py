"""稳定标记：`stable[T]` 与 `unstable[T]`。

两者都是把值放在 `$value` 底下的包装：`x.value` 取出那个 T。类型上是同一个结构
（`Object * $value T`），区别在标记本身——`stable[A]` 的值可以进 `unstable[B]` 的位置，
反过来不行，那就是一个稳定函数返回 `unstable[T]` 时留下的逃逸缺口。`unstable[T]` 里可以继续
写 `stable[A]`，描述哪些部分仍是稳定的（`unstable[$name str * $age stable[int]]`）。

静态检查那边，一个稳定函数（参数带 `<=`）的声明可以返回 `unstable[...]`：`unsable[...]` 的
值不是稳定值，稳定的是里面标了 `stable[A]` 的部分。

    python3 tests/test_stability.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interpreter_support import Checks, is_ok, message_of, value_of

from viba import viba_ast
from viba.interpret import (Environment, EnvironmentCompute, EnvironmentStorage,
                            interpret)
from viba.is_sub_type import is_sub_type
from viba.static_check_stable_funcs import static_check_stable_funcs
from viba.type import AstNodeType, BuiltinModuleType, Err, Ok
from viba.type import BUILTIN_MODULE

checks = Checks("stability")
check = checks.check

CASES = Path(__file__).resolve().parent / "data" / "stability"


def _type(source: str):
    node = viba_ast.parse("X = " + source).body[0].body
    return AstNodeType(node, BUILTIN_MODULE)


def _judge(sub: str, sup: str) -> bool:
    got = is_sub_type(_type(sub), _type(sup))
    return isinstance(got, Ok) and got.ok_value


def run_types():
    # 头是带 `__type__` 那个 tag 的单位：它是积的底，不贡献成员；成员是下面那两个。
    check(_judge("stable[int]", "$__anchor_yanatuttn__ nil * $value int"),
          "stable[int] is the wrapper it is defined as")
    check(_judge("unstable[int]", "$__anchor_yanatuttn__ nil * $value int"),
          "unstable[int] is the wrapper it is defined as")
    check(_judge("stable[int]", "unstable[int]"),
          "a stable value fits an unstable position")
    check(not _judge("unstable[int]", "stable[int]"),
          "an unstable value does not fit a stable position")
    check(_judge("unstable[$name str * $age stable[int]]",
                 "unstable[$name str * $age ($__anchor_yanatuttn__ nil * $value int)]"),
          "a stable part inside an unstable payload is the wrapper it is")


def run_the_box(tmp: Path):
    env = Environment(EnvironmentStorage("root", None, str(tmp / "box")),
                      EnvironmentCompute(lambda path, name: None),
                      viba_path=str(CASES))
    result = interpret(str(CASES / "box.viba"), env)
    check(is_ok(result), f"the box runs: {message_of(result)[:200]!r}")
    if is_ok(result):
        check(value_of(result) == 3,
              f"a member of a marked value is taken with `.value`: {value_of(result)!r}")


def run_the_escape(tmp: Path):
    result = static_check_stable_funcs([str(CASES)], "escape")
    check(isinstance(result, Ok),
          f"a stable function may answer unstable[T]: {result!r}")
    env = Environment(EnvironmentStorage("root", None, str(tmp / "escape")),
                      EnvironmentCompute(lambda path, name: None),
                      viba_path=str(CASES))
    result = interpret(str(CASES / "call_escape.viba"), env)
    check(is_ok(result), f"the escape runs: {message_of(result)[:200]!r}")
    if is_ok(result):
        check(value_of(result) == 7,
              f"the stable part of the answer is taken with `.value`: {value_of(result)!r}")


def run(tmp: Path):
    run_types()
    run_the_box(tmp)
    run_the_escape(tmp)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory))
    sys.exit(checks.report())
