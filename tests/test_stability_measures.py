"""稳定值的历次测量：每次执行的距离、相邻两次的差异、差异的滑动平均。

`measure.viba` 那一类的模块是一个稳定函数：答案是一种稳定值（`float0to1`、
`FuzzyString`、`Region1D`），稳定参数是这次执行的键。`driver.viba` 用
`with_in_out_dumped` 把每次调用跑出来，记录落在各自的 `result/value.viba` 里。

测试把记录读回来，按稳定值的比较方法算：

- 每次执行相对第一次的距离；
- 相邻两次测量的差异（方法给的就是距离）；
- 历次差异的滑动平均（窗口 2）。

距离的规则和 `stable_val.types` 里 `GetDistanceMethod` 给的方法一致，0 表示完全一样、1 表示完全
不一样：`Float0To1Distance` 是 `abs(a - b)`，`EditDistance` 是 `d / max(len(a), len(b))`，`RegionDistance`
是 `1 - 每轴一维交并比的平均`，`RangeDistance` 是 `1 - 交集 / 四端点界`。

    python3 tests/test_stability_measures.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interpreter_support import Checks, is_ok, message_of, value_of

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
# 高斯值：五次测量围着 N(10, 2) 上下抖动。
MEANS = {1: 10.2, 2: 9.8, 3: 10.4, 4: 11.0, 5: 10.1}
STDS = {1: 2.0, 2: 2.2, 3: 1.9, 4: 2.1, 5: 2.0}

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
        if func_name == "mean":
            return lambda env, key: MEANS[key.value]
        if func_name == "std":
            return lambda env, key: STDS[key.value]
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


def gaussian_of(body):
    """`Object * $mean 10.2 * $std 2.0` -> (10.2, 2.0)。"""
    flat = viba_ast.convert_to_chain_style(body)
    members = {}
    for member in flat.elements:
        if isinstance(member, viba_ast.Tagged):
            members[member.tag] = member.type.value
    return members["$mean"], members["$std"]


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


def float0to1_distance(a: float, b: float) -> float:
    """`Float0To1Distance`：`abs(a - b)`。"""
    return abs(a - b)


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


def fuzzy_distance(a: str, b: str) -> float:
    """`EditDistance`：`d / max(len(a), len(b))`。"""
    longest = max(len(a), len(b))
    return 0.0 if longest == 0 else edit_distance(a, b) / longest


def axis_iou(low_a: float, high_a: float, low_b: float, high_b: float) -> float:
    """一维交并比：1 当且仅当两端相等，0 当且仅当不相交。"""
    intersection = max(0.0, min(high_a, high_b) - max(low_a, low_b))
    union = (high_a - low_a) + (high_b - low_b) - intersection
    if union <= 0:
        return 1.0 if (low_a, high_a) == (low_b, high_b) else 0.0
    return intersection / union


def absolute_distance(a, b) -> float:
    """`RangeDistance`：把两个区间当集合，对称差的大小 `|A| + |B| - 2·|A ∩ B|`。"""
    (begin_a, end_a), (begin_b, end_b) = a, b
    intersection = max(0.0, min(end_a, end_b) - max(begin_a, begin_b))
    length_a = end_a - begin_a
    length_b = end_b - begin_b
    return length_a + length_b - 2 * intersection


def region_distance(a, b) -> float:
    """`RegionDistance`：`1 - 每轴一维交并比的平均`；一维就是那一轴。"""
    return 1 - axis_iou(a[0], a[1], b[0], b[1])


def wasserstein2_distance(a, b) -> float:
    """`Wasserstein2Distance`：两个一维高斯之间的 2-Wasserstein 距离，带数值单位。"""
    (mean_a, std_a), (mean_b, std_b) = a, b
    return ((mean_a - mean_b) ** 2 + (std_a - std_b) ** 2) ** 0.5


def distances_to_first(values, measure):
    return [measure(values[0], value) for value in values]


def consecutive_differences(values, measure):
    return [measure(values[index - 1], values[index])
            for index in range(1, len(values))]


def sliding_average(differences, window=2):
    """窗口 2：每一项是它和它前一项的平均。"""
    return [(differences[index - 1] + differences[index]) / 2
            for index in range(1, len(differences))]


def normalized(store: Path, name: str, method: str):
    """`IsDistanceNormalized[method]`，读成 True 或 False。"""
    case = store / f"normalized-{name}"
    case.mkdir(parents=True, exist_ok=True)
    (case / "m.viba").write_text(f'''__decl__ =
     bool
  <- $env Env

args = __get_args__ << __decl__

import stable_val.types as types

__impl__ = types.IsDistanceNormalized[{method}]
''')
    environ = Environment(EnvironmentStorage("root", None, str(store)),
                          EnvironmentCompute(host_for([])),
                          viba_path=str(CASES))
    result = interpret(str(case / "m.viba"), environ)
    return value_of(result) if is_ok(result) else message_of(result)


def the_example_runs(store: Path) -> None:
    """文档里 `examples.viba` 那一章真跑一遍：三次执行，记录各在自己的 sample 孩子里。"""
    case = store / "example-run"
    case.mkdir(parents=True, exist_ok=True)
    (case / "m.viba").write_text('''__decl__ =
     Any
  <- $env Env

args = __get_args__ << __decl__

import stable_val.demo.examples as examples

__impl__ = examples << (args.env.sub_env << args.env << "example")
''')
    environ = Environment(EnvironmentStorage("root", None, str(store)),
                          EnvironmentCompute(host_for([])),
                          viba_path=str(case))
    result = interpret(str(case / "m.viba"), environ)
    check(is_ok(result), f"the document's example runs: {message_of(result)}")
    if not is_ok(result):
        return
    samples = [region_of(dump(store, f"example/sample{index}"))
               for index in range(1, 4)]
    check([(round(low, 2), round(high, 2)) for low, high in samples]
          == [(0.42, 0.58), (0.38, 0.62), (0.41, 0.61)],
          f"the example's three executions: {samples}")
    check(close(region_distance(samples[0], samples[1]), 1 / 3)
          and close(region_distance(samples[0], samples[2]), 0.2),
          f"the example's distances: {region_distance(samples[0], samples[1])}, "
          f"{region_distance(samples[0], samples[2])}")


def run() -> None:
    with tempfile.TemporaryDirectory() as root:
        store = Path(root) / "store"
        result, calls = measured(store)
        check(len(calls) > 0, f"the host recorded the calls: {len(calls)}")
        # 18 次调用，每次三个 echo：声明、实参、答案，各在自己的孩子上。
        check(len(calls) == 23 * 3,
              f"each of the twenty-three calls ran at three children of its own: {calls}")

        floats = [float_of(dump(store, f"float{index}")) for index in range(1, 6)]
        check([round(value, 2) for value in floats] == [0.2, 0.22, 0.35, 0.36, 0.5],
              f"the five executions answered the five ratios: {floats}")

        # 每次执行相对第一次的距离：0 表示完全一样。
        to_first = distances_to_first(floats, float0to1_distance)
        check(close(to_first[0], 0.0) and close(to_first[1], 0.02)
              and close(to_first[2], 0.15) and close(to_first[3], 0.16)
              and close(to_first[4], 0.3),
              f"the distance of each execution to the first: {to_first}")

        # 相邻两次测量的差异——方法给的就是距离。
        differences = consecutive_differences(floats, float0to1_distance)
        check(close(differences[0], 0.02) and close(differences[1], 0.13)
              and close(differences[2], 0.01) and close(differences[3], 0.14),
              f"the difference between two consecutive measurements: {differences}")

        # 历次差异的滑动平均。
        sliding = sliding_average(differences)
        check(len(sliding) == 3 and close(sliding[0], 0.075)
              and close(sliding[1], 0.07) and close(sliding[2], 0.075),
              f"the sliding average of the differences: {sliding}")

        # 同一个键再跑一次：这一份测量的距离是 0。
        again_store = Path(root) / "again"
        measured(again_store)
        again_float = float_of(dump(again_store, "float1"))
        check(close(again_float, 0.2), f"the same key answers the same value: {again_float}")
        check(close(float0to1_distance(again_float, 0.2), 0.0),
              f"the same measurement is at distance 0: {float0to1_distance(again_float, 0.2)}")

        # 编辑距离那一组。
        words = [text_of(dump(store, f"fuzzy{index}")) for index in range(1, 4)]
        check(words == ["alpha", "alpah", "beta"], f"the three fuzzy executions: {words}")
        fuzzy_to_first = distances_to_first(words, fuzzy_distance)
        check(close(fuzzy_to_first[0], 0.0) and close(fuzzy_to_first[1], 0.4)
              and close(fuzzy_to_first[2], 0.8),
              f"the edit distance to the first: {fuzzy_to_first}")
        fuzzy_differences = consecutive_differences(words, fuzzy_distance)
        check(close(fuzzy_differences[0], 0.4) and close(fuzzy_differences[1], 0.8),
              f"the consecutive edit distance differences: {fuzzy_differences}")

        # 区域那一组：五次测量围着 [0.4, 0.6] 上下抖动。
        ranges = [region_of(dump(store, f"range{index}")) for index in range(1, 6)]
        check([(round(low, 2), round(high, 2)) for low, high in ranges]
              == [(0.42, 0.58), (0.38, 0.62), (0.41, 0.61), (0.45, 0.57), (0.39, 0.63)],
              f"the five range executions: {ranges}")
        range_to_first = distances_to_first(ranges, region_distance)
        check(close(range_to_first[0], 0.0)
              and close(range_to_first[1], 1 / 3)
              and close(range_to_first[2], 0.2)
              and close(range_to_first[3], 0.25)
              and close(range_to_first[4], 1 / 3),
              f"the region distance to the first: {range_to_first}")
        range_differences = consecutive_differences(ranges, region_distance)
        check(close(range_differences[0], 1 / 3) and close(range_differences[1], 1 / 6)
              and close(range_differences[2], 0.4) and close(range_differences[3], 0.5),
              f"the consecutive region differences: {range_differences}")
        the_example_runs(store)

        range_sliding = sliding_average(range_differences)
        check(len(range_sliding) == 3 and close(range_sliding[0], 0.25)
              and close(range_sliding[1], 17 / 60) and close(range_sliding[2], 0.45),
              f"the sliding average of the region differences: {range_sliding}")

        # 高斯值那一组：五次测量围着 N(10, 2) 上下抖动。
        gaussians = [gaussian_of(dump(store, f"gaussian{index}")) for index in range(1, 6)]
        check([(round(mean, 1), round(std, 1)) for mean, std in gaussians]
              == [(10.2, 2.0), (9.8, 2.2), (10.4, 1.9), (11.0, 2.1), (10.1, 2.0)],
              f"the five gaussian executions: {gaussians}")
        gaussian_to_first = distances_to_first(gaussians, wasserstein2_distance)
        check(close(gaussian_to_first[0], 0.0)
              and close(gaussian_to_first[1], 0.4472135955)
              and close(gaussian_to_first[2], 0.2236067977)
              and close(gaussian_to_first[3], 0.8062257748)
              and close(gaussian_to_first[4], 0.1),
              f"the gaussian 2-Wasserstein distance to the first: {gaussian_to_first}")
        gaussian_differences = consecutive_differences(gaussians, wasserstein2_distance)
        check(close(gaussian_differences[0], 0.4472135955)
              and close(gaussian_differences[1], 0.6708203932)
              and close(gaussian_differences[2], 0.632455532)
              and close(gaussian_differences[3], 0.9055385138),
              f"the consecutive gaussian differences: {gaussian_differences}")
        gaussian_sliding = sliding_average(gaussian_differences)
        check(len(gaussian_sliding) == 3
              and close(gaussian_sliding[0], 0.5590169944)
              and close(gaussian_sliding[1], 0.6516379626)
              and close(gaussian_sliding[2], 0.7689970229),
              f"the sliding average of the gaussian differences: {gaussian_sliding}")

        # 距离归不归一化：按方法值问；绝对区间、高斯值和 undefined 都不是。
        check(normalized(store, "exact", "$exact_distance nil") is True,
              "the exact distance is normalized")
        check(normalized(store, "edit", "$edit_distance nil") is True,
              "the edit distance is normalized")
        check(normalized(store, "float", "$float0to1_distance nil") is True,
              "the float distance is normalized")
        check(normalized(store, "region", "$region_distance nil") is True,
              "the region distance is normalized")
        check(normalized(store, "range", "$range_distance nil") is False,
              "the absolute range distance is not normalized")
        check(normalized(store, "gauss", "$wasserstein2_distance nil") is False,
              "the gaussian distance is not normalized")
        check(normalized(store, "undefined", "$undefined_distance_method nil") is False,
              "the undefined distance method is not normalized")

        # 集合意义下：不相交的两段距离是各自长度之和，中间隔开的那段不算。
        check(close(absolute_distance((0.0, 10.0), (20.0, 30.0)), 20.0),
              f"two disjoint ranges are their lengths apart: "
              f"{absolute_distance((0.0, 10.0), (20.0, 30.0))}")
        check(close(absolute_distance((0.0, 100.0), (40.0, 60.0)), 80.0),
              f"a range inside another is the part outside it: "
              f"{absolute_distance((0.0, 100.0), (40.0, 60.0))}")

        # 绝对区间那一组：五次测量围着 [10, 20] 上下抖动。
        absolutes = [absolute_of(dump(store, f"absolute{index}")) for index in range(1, 6)]
        check([(round(begin, 1), round(end, 1)) for begin, end in absolutes]
              == [(10.2, 19.8), (9.8, 20.2), (10.4, 20.4), (11.0, 19.0), (10.1, 20.1)],
              f"the five absolute executions: {absolutes}")
        absolute_to_first = distances_to_first(absolutes, absolute_distance)
        check(close(absolute_to_first[0], 0.0)
              and close(absolute_to_first[1], 0.8)
              and close(absolute_to_first[2], 0.8)
              and close(absolute_to_first[3], 1.6)
              and close(absolute_to_first[4], 0.4),
              f"the absolute range distance to the first: {absolute_to_first}")
        absolute_differences = consecutive_differences(absolutes, absolute_distance)
        check(close(absolute_differences[0], 0.8)
              and close(absolute_differences[1], 0.8)
              and close(absolute_differences[2], 2.0)
              and close(absolute_differences[3], 2.0),
              f"the consecutive absolute differences: {absolute_differences}")
        absolute_sliding = sliding_average(absolute_differences)
        check(len(absolute_sliding) == 3
              and close(absolute_sliding[0], 0.8)
              and close(absolute_sliding[1], 1.4)
              and close(absolute_sliding[2], 2.0),
              f"the sliding average of the absolute differences: {absolute_sliding}")


def main() -> int:
    run()
    return checks.report()


if __name__ == "__main__":
    sys.exit(main())
