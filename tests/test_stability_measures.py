"""稳定值的历次测量：每次执行的相似度、相邻两次的差异、差异的滑动平均。

`measure.viba` 那一类的模块是一个稳定函数：答案是一种稳定值（`float0to1`、
`FuzzyString`、`Region1D`），稳定参数是这次执行的键。`driver.viba` 用
`with_in_out_dumped` 把每次调用跑出来，记录落在各自的 `result/value.viba` 里。

测试把记录读回来，按稳定值的比较方法算：

- 每次执行相对第一次的相似度；
- 相邻两次测量的差异（`1 - 相似度`）；
- 历次差异的滑动平均（窗口 2）。

相似度的规则和 `stable_val.types` 里 `GetDistanceMethod` 给的方法一致：`FloatDistance` 是
`1 - |a - b|`，`EditDistance` 是 `1 - d / max(len(a), len(b))`，`RegionIoU` 是每轴一维交并比的
平均。

    python3 tests/test_stability_measures.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interpreter_support import Checks, is_ok, message_of

from viba import viba_ast
from viba.interpret import (Environment, EnvironmentCompute, EnvironmentStorage,
                            interpret, put_snapshot)

checks = Checks("stability_measures")
check = checks.check

CASES = Path(__file__).resolve().parent / "data" / "stability_measures"

# 每次执行让宿主答的那个数：键 -> 值。
RATIOS = {1: 0.2, 2: 0.22, 3: 0.35, 4: 0.36, 5: 0.5}
WORDS = {1: "alpha", 2: "alpah", 3: "beta"}
# 五次测量围着 [0.4, 0.6] 上下抖动：每次的下端和上端各在自己那一侧。
LOWS = {1: 0.42, 2: 0.38, 3: 0.41, 4: 0.45, 5: 0.39}
HIGHS = {1: 0.58, 2: 0.62, 3: 0.61, 4: 0.57, 5: 0.63}
# 绝对区间：五次测量围着 [10, 20] 上下抖动。
BEGINS = {1: 10.2, 2: 9.8, 3: 10.4, 4: 11.0, 5: 10.1}
ENDS = {1: 19.8, 2: 20.2, 3: 20.4, 4: 19.0, 5: 20.1}

TOLERANCE = 1e-9


def host_for(calls):
    """宿主：`ratio`/`word`/`low`/`high` 按这次执行的键答，`echo` 写记录。"""
    def get_func(module_path, func_name):
        if func_name == "ratio":
            return lambda env, key: RATIOS[key.value]
        if func_name == "word":
            return lambda env, key: WORDS[key.value]
        if func_name == "low":
            return lambda env, key: LOWS[key.value]
        if func_name == "high":
            return lambda env, key: HIGHS[key.value]
        if func_name == "begin":
            return lambda env, key: BEGINS[key.value]
        if func_name == "end":
            return lambda env, key: ENDS[key.value]
        if func_name == "echo":
            def echo(env, x):
                calls.append(env.storage.cur_storage_path)
                put_snapshot(env, x)
                return x
            return echo
        return None
    return get_func


def measured(store: Path):
    """跑一次 driver：每个子环境里那一份答案就是一次执行的测量。"""
    calls = []
    environ = Environment(EnvironmentStorage("root", None, str(store)),
                          EnvironmentCompute(host_for(calls)),
                          viba_path=str(CASES))
    result = interpret(str(CASES / "driver.viba"), environ)
    check(is_ok(result), f"the driver runs: {message_of(result)}")
    return result, calls


def dump(store: Path, name: str):
    """那一次执行的 `result/value.viba`，读成 viba 数据。"""
    path = store / "root" / name / "result" / "value.viba"
    check(path.is_file(), f"{name} has a result record: {path}")
    if not path.is_file():
        return None
    body = viba_ast.parse(path.read_text()).body[0].body
    return body


def float_of(body) -> float:
    """`$val0to1 0.2` -> 0.2。"""
    return body.type.value


def text_of(body) -> str:
    """`$fuzzy "alpha"` -> 'alpha'。"""
    return body.type.value


def region_of(body):
    """`$universe (…) * $x0 0.42 * $x1 0.58` -> (0.42, 0.58)。"""
    flat = viba_ast.convert_to_chain_style(body)
    members = {}
    for member in flat.elements:
        if isinstance(member, viba_ast.Tagged) and isinstance(
                member.type, viba_ast.Constant):
            members[member.tag] = member.type.value
    return members["$x0"], members["$x1"]


def absolute_of(body):
    """`Object * $begin 10.2 * $end 19.8` -> (10.2, 19.8)。"""
    flat = viba_ast.convert_to_chain_style(body)
    members = {}
    for member in flat.elements:
        if isinstance(member, viba_ast.Tagged):
            members[member.tag] = member.type.value
    return members["$begin"], members["$end"]


def close(got: float, want: float) -> bool:
    return abs(got - want) <= TOLERANCE


def float_similarity(a: float, b: float) -> float:
    """`FloatDistance`：`1 - |a - b|`。"""
    return 1 - abs(a - b)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein 距离：`EditDistance` 的 `d`。"""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def fuzzy_similarity(a: str, b: str) -> float:
    """`EditDistance`：`1 - d / max(len(a), len(b))`。"""
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1 - edit_distance(a, b) / longest


def axis_iou(low_a: float, high_a: float, low_b: float, high_b: float) -> float:
    """一维交并比：1 当且仅当两端相等，0 当且仅当不相交。"""
    intersection = max(0.0, min(high_a, high_b) - max(low_a, low_b))
    union = (high_a - low_a) + (high_b - low_b) - intersection
    if union <= 0:
        return 1.0 if (low_a, high_a) == (low_b, high_b) else 0.0
    return intersection / union


def absolute_similarity(a, b) -> float:
    """`RangeIoU`：两个区间的四个端点取 min 和 max 作界，交集除以这个界。"""
    (begin_a, end_a), (begin_b, end_b) = a, b
    intersection = max(0.0, min(end_a, end_b) - max(begin_a, begin_b))
    span = max(end_a, end_b) - min(begin_a, begin_b)
    return 0.0 if span <= 0 else intersection / span


def range_similarity(a, b) -> float:
    """`RegionIoU`：每轴一维交并比的平均；一维就是那一轴。"""
    return axis_iou(a[0], a[1], b[0], b[1])


def similarities_to_first(values, measure):
    return [measure(first, other) for first, other in ((values[0], value) for value in values)]


def consecutive_differences(values, measure):
    return [1 - measure(values[index - 1], values[index])
            for index in range(1, len(values))]


def sliding_average(differences, window=2):
    """窗口 2：每一项是它和它前一项的平均。"""
    return [(differences[index - 1] + differences[index]) / 2
            for index in range(1, len(differences))]


def run() -> None:
    with tempfile.TemporaryDirectory() as root:
        store = Path(root) / "store"
        result, calls = measured(store)
        check(len(calls) > 0, f"the host recorded the calls: {len(calls)}")
        # 11 次调用，每次三个 echo：声明、实参、答案，各在自己的孩子上。
        check(len(calls) == 18 * 3,
              f"each of the eighteen calls ran at three children of its own: {calls}")

        floats = [float_of(dump(store, f"float{index}")) for index in range(1, 6)]
        check([round(value, 2) for value in floats] == [0.2, 0.22, 0.35, 0.36, 0.5],
              f"the five executions answered the five ratios: {floats}")

        # 每次执行相对第一次的相似度。
        to_first = similarities_to_first(floats, float_similarity)
        check(close(to_first[0], 1.0) and close(to_first[1], 0.98)
              and close(to_first[2], 0.85) and close(to_first[3], 0.84)
              and close(to_first[4], 0.7),
              f"the similarity of each execution to the first: {to_first}")

        # 相邻两次测量的差异。
        differences = consecutive_differences(floats, float_similarity)
        check(close(differences[0], 0.02) and close(differences[1], 0.13)
              and close(differences[2], 0.01) and close(differences[3], 0.14),
              f"the difference between two consecutive measurements: {differences}")

        # 历次差异的滑动平均。
        sliding = sliding_average(differences)
        check(len(sliding) == 3 and close(sliding[0], 0.075)
              and close(sliding[1], 0.07) and close(sliding[2], 0.075),
              f"the sliding average of the differences: {sliding}")

        # 同一个键再跑一次：这一份测量的差异是 0。
        again_store = Path(root) / "again"
        measured(again_store)
        again_float = float_of(dump(again_store, "float1"))
        check(close(again_float, 0.2), f"the same key answers the same value: {again_float}")

        # 编辑距离那一组。
        words = [text_of(dump(store, f"fuzzy{index}")) for index in range(1, 4)]
        check(words == ["alpha", "alpah", "beta"], f"the three fuzzy executions: {words}")
        fuzzy_to_first = similarities_to_first(words, fuzzy_similarity)
        check(close(fuzzy_to_first[0], 1.0) and close(fuzzy_to_first[1], 0.6)
              and close(fuzzy_to_first[2], 0.2),
              f"the edit distance similarity: {fuzzy_to_first}")
        fuzzy_differences = consecutive_differences(words, fuzzy_similarity)
        check(close(fuzzy_differences[0], 0.4) and close(fuzzy_differences[1], 0.8),
              f"the consecutive edit distance differences: {fuzzy_differences}")

        # 交并比那一组：五次测量围着 [0.4, 0.6] 上下抖动。
        ranges = [region_of(dump(store, f"range{index}")) for index in range(1, 6)]
        check([(round(low, 2), round(high, 2)) for low, high in ranges]
              == [(0.42, 0.58), (0.38, 0.62), (0.41, 0.61), (0.45, 0.57), (0.39, 0.63)],
              f"the five range executions: {ranges}")
        range_to_first = similarities_to_first(ranges, range_similarity)
        check(close(range_to_first[0], 1.0)
              and close(range_to_first[1], 2 / 3)
              and close(range_to_first[2], 0.8)
              and close(range_to_first[3], 0.75)
              and close(range_to_first[4], 2 / 3),
              f"the range IoU similarity: {range_to_first}")
        range_differences = consecutive_differences(ranges, range_similarity)
        check(close(range_differences[0], 1 / 3) and close(range_differences[1], 1 / 6)
              and close(range_differences[2], 0.4) and close(range_differences[3], 0.5),
              f"the consecutive range differences: {range_differences}")
        # 绝对区间那一组：五次测量围着 [10, 20] 上下抖动。
        absolutes = [absolute_of(dump(store, f"absolute{index}")) for index in range(1, 6)]
        check([(round(begin, 1), round(end, 1)) for begin, end in absolutes]
              == [(10.2, 19.8), (9.8, 20.2), (10.4, 20.4), (11.0, 19.0), (10.1, 20.1)],
              f"the five absolute executions: {absolutes}")
        absolute_to_first = similarities_to_first(absolutes, absolute_similarity)
        check(close(absolute_to_first[0], 1.0)
              and close(absolute_to_first[1], 12 / 13)
              and close(absolute_to_first[2], 47 / 51)
              and close(absolute_to_first[3], 5 / 6)
              and close(absolute_to_first[4], 0.96),
              f"the absolute range similarity: {absolute_to_first}")
        absolute_differences = consecutive_differences(absolutes, absolute_similarity)
        check(close(absolute_differences[0], 1 / 13)
              and close(absolute_differences[1], 4 / 53)
              and close(absolute_differences[2], 0.2)
              and close(absolute_differences[3], 0.2),
              f"the consecutive absolute differences: {absolute_differences}")
        absolute_sliding = sliding_average(absolute_differences)
        check(len(absolute_sliding) == 3
              and close(absolute_sliding[0], (1 / 13 + 4 / 53) / 2)
              and close(absolute_sliding[1], (4 / 53 + 0.2) / 2)
              and close(absolute_sliding[2], 0.2),
              f"the sliding average of the absolute differences: {absolute_sliding}")

        range_sliding = sliding_average(range_differences)
        check(len(range_sliding) == 3 and close(range_sliding[0], 0.25)
              and close(range_sliding[1], 17 / 60) and close(range_sliding[2], 0.45),
              f"the sliding average of the range differences: {range_sliding}")


def main() -> int:
    run()
    return checks.report()


if __name__ == "__main__":
    sys.exit(main())
