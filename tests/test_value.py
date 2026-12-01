"""值系统：运行时递来递去的每一样东西都是一个 `Value`，`kind` 说它是哪一种。

`viba/value.py` 是值系统的类型层级：`Data`、`HostValue`、`Function`、`Module`、`Step`。
解释器那边的 `_VibaData`、`_Host`、`_HostFunction`、`_Pending`、`_ImportedModule` 与
`__get_args__` 那几步都是它的子类——一次运行里没有一个值落在值系统之外。

各层（成员、调用、类型层、快照）怎么问值，见 `viba/exec/viba-value.md`。

    python3 tests/test_value.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interpreter_support import Checks

from viba import value as value_system
from viba.interpret import (_DynCall, _GetArgs, _Host, _HostFunction, _Import,
                            _ImportedModule, _IsSubType, _Pending, _VibaData,
                            viba_data)

checks = Checks("value")
check = checks.check

# 每一种 kind 下面有哪些运行时的类。
KINDS = [
    (value_system.Data, [_VibaData]),
    (value_system.HostValue, [_Host]),
    (value_system.Function, [_HostFunction, _Pending]),
    (value_system.Module, [_ImportedModule]),
    (value_system.Step, [_GetArgs, _IsSubType, _Import, _DynCall]),
]


def run():
    for kind, classes in KINDS:
        for cls in classes:
            check(issubclass(cls, kind),
                  f"{cls.__name__} 是 {kind.__name__}")
            check(issubclass(cls, value_system.Value),
                  f"{cls.__name__} 是 Value")
            check(cls.kind == kind.kind,
                  f"{cls.__name__} 的 kind 是 {kind.kind!r}，不是 {cls.kind!r}")

    _the_data_a_value_stands_for()
    _a_module_value_carries_its_module()

    kinds = [kind.kind for kind, _ in KINDS]
    check(len(set(kinds)) == len(kinds), f"五个 kind 各不相同：{kinds}")
    check(set(kinds) == {"data", "host", "function", "module", "step"},
          f"值系统就是这五种：{sorted(kinds)}")


def _the_data_a_value_stands_for():
    """`data()`：数据值答它自己那份，别的值没有可写的。"""
    piece = _VibaData(viba_data(7))
    check(piece.data() is piece.node, "数据值答它自己那份 viba 数据")
    check(piece.data() is not None, "那份数据不是空的")

    for value, what in ((_Host(7), "环境"),
                        (_HostFunction("f", lambda: 7), "宿主函数"),
                        (_GetArgs(None), "`__get_args__`")):
        check(value.data() is None, f"{what}没有 viba 数据")
        check(isinstance(value, value_system.Value), f"{what}仍然是值")


def _a_module_value_carries_its_module():
    """模块值带着模块本身，它的设计就是那个模块的 `__decl__`。"""
    from viba import viba_ast
    from viba.type import custom_module

    module = custom_module("__decl__ = int <- $env Env <= $x int\n")
    piece = _VibaData(viba_data(viba_ast.TypeRef("sum")), module=module)
    check(piece.module is module, "值带着模块本身")
    design = piece.design()
    check(design is not None, "它的设计是那个模块的 `__decl__`")
    check(piece.design() is design, "同一个模块的设计只建一次")

    plain = _VibaData(viba_data(7))
    check(plain.module is None, "普通数据值不带模块")
    check(plain.design() is plain.node.descriptor, "它的设计就是它自己那份")


if __name__ == "__main__":
    run()
    sys.exit(checks.report())
