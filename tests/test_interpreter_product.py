"""积的成员：成员是值，两个例外还是片段。

- 成员里的名字是它代表的值：`$x value` 里放的是 `value` 的值；
- 一次调用还是片段（它还欠一个环境）；
- 一个类型还是片段（类型层读它，类型没有值）。

    python3 tests/test_interpreter_product.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interpreter_support import Checks, Host, answer_of, is_ok, message_of

from viba import viba_ast
from viba.interpret import (Environment, EnvironmentCompute, EnvironmentStorage,
                            interpret)

checks = Checks("interpreter_product")
check = checks.check

CASES = Path(__file__).resolve().parent / "data" / "product"


def _answer(tmp: Path, name: str, ran=None):
    ran = ran if ran is not None else []

    def get_func(module_path, func_name):
        if func_name == "add":
            def add(env, a, b):
                ran.append("add")
                return a.value + b.value
            return add
        return None

    case = CASES / f"{name}.viba"
    env = Environment(EnvironmentStorage("root", None, str(tmp / name)),
                      EnvironmentCompute(get_func),
                      viba_path=str(CASES))
    return interpret(str(case), env)


def _unparse(result) -> str:
    return viba_ast.unparse_type(answer_of(result).data)


def run(tmp: Path):
    result = _answer(tmp, "name_is_value")
    check(is_ok(result), f"a name in a member is its value: {message_of(result)!r}")
    if is_ok(result):
        check(_unparse(result) == "$x 3\n* $y 4",
              f"a name in a member is its value: {_unparse(result)!r}")

    result = _answer(tmp, "type_member_stays")
    check(is_ok(result), f"a type member stays a piece: {message_of(result)!r}")
    if is_ok(result):
        check(_unparse(result) == "$x int\n* $y int",
              f"a type member stays a piece: {_unparse(result)!r}")

    ran = []
    result = _answer(tmp, "call_member_stays", ran)
    check(is_ok(result), f"a call member stays a piece: {message_of(result)!r}")
    if is_ok(result):
        check(_unparse(result).startswith("$x (add <<"),
              f"a call member stays a piece: {_unparse(result)!r}")
    check(ran == [], f"a call member is not run: {ran!r}")


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory))
    return checks.report()


if __name__ == "__main__":
    sys.exit(main())
