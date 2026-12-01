"""内建目录里的 with_in_out_dumped（`viba/with_in_out_dumped.viba`）：调一次函数，
把函数的声明、这次调用收到的实参、答出来的值各记一份，再把答案交回。

    with_in_out_dumped << env << f << $x 3 << $y 4
        ===  f << (env.sub_env << env << "run") << $x 3 << $y 4

四个调用各在自己的孩子上：记声明的 `echo` 在 `type`，记实参的 `echo` 在 `value`，调用在
`run`，记答案的 `echo` 在 `result`。

记录是宿主做的：`echo` 收到什么就 `put_snapshot` 什么，再原样交回。声明也是这么写的：
`serialize` 把类型写成一条**类型**定义，链拼成一条链、一行
（`value = int <- $env Env <= $x int <= $y int`），所以离线读的人看得到 `<=` 哪些参数是
稳定参数。

用例在 `tests/data/with_in_out_dumped/`。

    python3 tests/test_interpreter_with_in_out_dumped.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interpreter_support import Checks, is_ok, message_of, stop_tag, value_of

from viba.interpret import (Environment, EnvironmentCompute, EnvironmentStorage,
                            interpret, put_snapshot)

checks = Checks("interpreter_with_in_out_dumped")
check = checks.check

CASES = Path(__file__).resolve().parent / "data" / "with_in_out_dumped"

# The three records, each a definition named `value`; the declaration one is a type,
# spelled the way the source spells it: chains as one chain, on one line.
TYPE_FILE = "value = int <- $env Env <= $x int <= $y int\n"
VALUE_FILE = "value =\n  Object\n  * $x 3\n  * $y 4\n"
RESULT_FILE = "value =\n  7\n"

# The children the four calls run at.
UNDER_TYPE = "root/case/type"
UNDER_VALUE = "root/case/value"
UNDER_RUN = "root/case/run"
UNDER_RESULT = "root/case/result"


def host_for(ran_at):
    """宿主：`add` 相加；`echo` 写记录，再原样交回。"""
    def get_func(module_path, func_name):
        if func_name == "add":
            def add(env, x, y):
                ran_at.append(env.storage.cur_storage_path)
                return x.value + y.value
            return add
        if func_name == "double":
            def double(env, x):
                ran_at.append(env.storage.cur_storage_path)
                return x.value * 2
            return double
        if func_name == "echo":
            def echo(env, x):
                ran_at.append(env.storage.cur_storage_path)
                put_snapshot(env, x)
                return x
            return echo
        return None
    return get_func


def environ_for(store, ran_at):
    return Environment(EnvironmentStorage("root", None, str(store)),
                       EnvironmentCompute(host_for(ran_at)),
                       viba_path=str(CASES))


def the_dumped_call(tmp: Path):
    """一次调用：三份记录落在各自的 `value.viba` 里，答案原样交回。"""
    ran_at = []
    result = interpret(str(CASES / "dumped.viba"), environ_for(tmp / "dumped", ran_at))
    check(is_ok(result), f"the call answers: {stop_tag(result)} {message_of(result)}")
    check(is_ok(result) and value_of(result) == 7,
          f"the answer is the call's own: {value_of(result)!r}")

    check(len(ran_at) == 4 and ran_at[0] == UNDER_TYPE and ran_at[1] == UNDER_VALUE
          and ran_at[2].startswith(UNDER_RUN + "/") and ran_at[3] == UNDER_RESULT,
          f"each call ran at a child of its own: {ran_at}")

    recorded = tmp / "dumped"
    check((recorded / UNDER_TYPE / "value.viba").read_text() == TYPE_FILE,
          f"the declaration is recorded as a type: "
          f"{(recorded / UNDER_TYPE / 'value.viba').read_text()!r}")
    check((recorded / UNDER_VALUE / "value.viba").read_text() == VALUE_FILE,
          f"the product the call was given is recorded: "
          f"{(recorded / UNDER_VALUE / 'value.viba').read_text()!r}")
    check((recorded / UNDER_RESULT / "value.viba").read_text() == RESULT_FILE,
          f"the answer is recorded: "
          f"{(recorded / UNDER_RESULT / 'value.viba').read_text()!r}")


def a_host_function_is_dumped(tmp: Path):
    """宿主实现的函数（模块里只写了签名）也照样记：声明、实参、答案。"""
    ran_at = []
    result = interpret(str(CASES / "dumped_host.viba"),
                       environ_for(tmp / "host", ran_at))
    check(is_ok(result) and value_of(result) == 12,
          f"a host function runs through the wrapper: {result!r}")
    recorded = tmp / "host"
    check((recorded / UNDER_TYPE / "value.viba").read_text()
          == "value = int <- $env Env <= $x int\n",
          f"its declaration is recorded: "
          f"{(recorded / UNDER_TYPE / 'value.viba').read_text()!r}")
    check((recorded / UNDER_VALUE / "value.viba").read_text()
          == "value =\n  $x 6\n",
          f"its arguments are recorded: "
          f"{(recorded / UNDER_VALUE / 'value.viba').read_text()!r}")
    check((recorded / UNDER_RESULT / "value.viba").read_text()
          == "value =\n  12\n",
          f"its answer is recorded: "
          f"{(recorded / UNDER_RESULT / 'value.viba').read_text()!r}")


def _tree(store: Path):
    """整棵存储树：相对路径 -> 内容，逐字节。"""
    return {str(path.relative_to(store)): path.read_bytes()
            for path in sorted(store.rglob("*")) if path.is_file()}


def the_whole_tree_is_the_same_again(tmp: Path):
    """同一份参数再跑：整棵存储树逐字节一样；同一个 store 再跑一遍也一样。"""
    first = tmp / "same-first"
    second = tmp / "same-second"
    left = interpret(str(CASES / "dumped.viba"), environ_for(first, []))
    right = interpret(str(CASES / "dumped.viba"), environ_for(second, []))
    check(is_ok(left) and is_ok(right) and value_of(left) == value_of(right) == 7,
          f"the same call answers 7 in both stores: {left!r} {right!r}")
    check(_tree(first) == _tree(second),
          f"the whole tree is the same: {sorted(_tree(first))} vs {sorted(_tree(second))}")
    again = interpret(str(CASES / "dumped.viba"), environ_for(first, []))
    check(is_ok(again) and value_of(again) == 7, f"and again: {again!r}")
    check(_tree(first) == _tree(second),
          "running into the same store leaves the same tree")


def run(tmp: Path):
    the_dumped_call(tmp)
    a_host_function_is_dumped(tmp)
    the_whole_tree_is_the_same_again(tmp)


if __name__ == "__main__":
    scratch = Path(tempfile.mkdtemp(prefix="viba-interpreter-with-in-out-dumped-"))
    try:
        run(scratch)
    finally:
        for leftover in sorted(scratch.rglob("*"), reverse=True):
            leftover.unlink() if leftover.is_file() else leftover.rmdir()
    sys.exit(checks.report())
