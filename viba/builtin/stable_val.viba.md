## `introduction.viba`

稳定值是历次执行之间可以被判定"还是同一个"的值。判定用距离：0 表示完全一样，越远越不同；除绝对
区间外每一支的距离都归一化到 0–1，评估那侧用同一把阈值判"离得够近吗"；两个值属于不同的特征时直接
判 1。绝对区间的距离带数值本身的单位，没有上界，不归一化。

这份文档是一个包：`impl.viba` 放特征的类型，`types.viba` 放区域、比较方法和校验，`GetDistanceMethodImpl/`
是"特征 → 比较方法"的泛型目录，每一节一份模式文件；`types.viba` 与各模式文件都从 `impl.viba` 取特征
的类型，模式里写的是具体类型，不是形参，所以区域那几份模式能按成员逐个对上。

`types.viba` 里的 `StableValue` 把稳定值的种类列成一支并集，看这一个定义就知道这套词汇表有哪些稳定值。

距离归不归一化由 `IsDistanceNormalized[$method nil]` 答——传进去的是方法值：绝对区间和高斯值的
方法不是（它们带数值单位），其余稳定特征的方法是，不是稳定特征的类型（`$undefined_distance_method`）
也答 false。

比较方法一共五个，每个一章，值都是**距离**：0 表示完全一样，1 表示完全不一样。`ExactDistance` 一样
给 0、不一样给 1，用在 `nil`、`bool`、`str`、`int` 上；`EditDistance` 给 $\frac{d(a,b)}{\max(\lvert a\rvert, \lvert b\rvert)}$
（`d` 是编辑距离），用在 `FuzzyString` 上；`Float0To1Distance` 给 $\lvert a - b\rvert$（两点都在 0–1 里，差也在 0–1
里），用在 `float0to1` 上——浮点数不比相等；`RegionDistance` 给 $1 - \frac{1}{N}\sum_{i=1}^{N}\operatorname{IoU}(A_i, B_i)$，0 当且仅当
每个端点都相等、1 当且仅当每根轴都不相交；坍缩成点的区域允许存在，它跟别的区域的距离算 1；
`RangeDistance` 给绝对区间：把两个区间当集合，距离是对称差的大小 $\lvert A\rvert + \lvert B\rvert - 2\lvert A \cap B\rvert$（数值
本身的单位，不归一化到 1）；
`Wasserstein2Distance` 给高斯值：$W_2 = \sqrt{(\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2}$（带数值单位，不归一化）；
`UndefinedDistanceMethod` 不是稳定特征的类型才拿到，表示没有方法可比——`is_stable_type` 就是"取到的
方法不是它"。

类型给形状，构造函数给约束：`float0to1` 的 `$val0to1` 必须在 0–1 里，区域的每根轴端点都在 0–1 里；
坍缩成点不拦，它的相似度算 0。`check_stable_value_valid` 是这条约束的宿主入口，越界的值在这里被拦。

模式文件的决断顺序写在文件名里（`100` 到 `1100`）；名字前面带数字时，那个数字是这一行的 pattern 取
几份。这里每一行的 pattern 都写具体类型、不取形参，所以文件名是纯序号。

示例在最后 `demo/examples.viba` 那一章：一个稳定函数跑几次、`with_in_out_dumped` 把每次的声明/实参/答案
各记一份，再按距离看稳定度。

## `impl.viba`

0 到 1 之间的 float；区域的坐标用它。这个类型是 `$val0to1 float`，值就是 `$val0to1 0.5`。

```viba
float0to1 =
    $val0to1 float
```

按编辑距离比的字符串；带 `$fuzzy` 这个 tag，和裸 `str` 的精确比较分开。值就是 `$fuzzy "…"`。

```viba
FuzzyString =
    $fuzzy str
```

绝对区间：两个端点，各是 int 或 float。它没有 0–1 的取值范围，比较时用两个区间的四个端点合成
一个范围再归一化。

```viba
AbsoluteRange =
    tagged[__type__, Object]
  * $begin (int | float)
  * $end (int | float)
```

高斯值：一次测量的均值和标准差；距离用 2-Wasserstein（两个一维高斯之间）。

```viba
GaussianValue =
    tagged[__type__, Object]
  * $mean float
  * $std float
```

## `types.viba`

这个模块要的两样：泛型目录自己，和 `impl.viba` 里的特征类型。

```viba
import stable_val.GetDistanceMethodImpl as GetDistanceMethodImpl
import stable_val.IsDistanceNormalizedImpl as IsDistanceNormalizedImpl
import stable_val.impl as sv
```

`impl.viba` 的 `float0to1`，在这个模块里直接用这个名字。

```viba
float0to1 =
    sv.float0to1
```

`impl.viba` 的 `FuzzyString`，在这个模块里直接用这个名字。

```viba
FuzzyString =
    sv.FuzzyString
```

`impl.viba` 的 `AbsoluteRange`。

```viba
AbsoluteRange =
    sv.AbsoluteRange
```

`impl.viba` 的 `GaussianValue`。

```viba
GaussianValue =
    sv.GaussianValue
```

稳定值的种类：基本值、模糊字符串、区域、绝对区间。`StableValue` 把每一支列出来，看这一个定义就知道这套词汇表有哪些稳定值；并集本身不参与判定，判定按 `GetDistanceMethod` 走。

```viba
StableValue =
    Oneof
  | nil
  | bool
  | str
  | FuzzyString
  | int
  | float0to1
  | Region1D
  | Region2D
  | Region3D
  | Region4D
  | AbsoluteRange
  | GaussianValue
```

一维区域：单位区间里的一块。全集就是坐标的取值范围（0–1），所以只写两个端点。

```viba
Region1D =
    tagged[__type__, Object]
  * $x0 float0to1
  * $x1 float0to1
```

二维区域：单位方形里的一块，x 轴和 y 轴各两个端点。

```viba
Region2D =
    tagged[__type__, Object]
  * $x0 float0to1
  * $x1 float0to1
  * $y0 float0to1
  * $y1 float0to1
```

三维区域：单位立方体里的一块。

```viba
Region3D =
    tagged[__type__, Object]
  * $x0 float0to1
  * $x1 float0to1
  * $y0 float0to1
  * $y1 float0to1
  * $z0 float0to1
  * $z1 float0to1
```

四维区域：单位超立方体里的一块。

```viba
Region4D =
    tagged[__type__, Object]
  * $x0 float0to1
  * $x1 float0to1
  * $y0 float0to1
  * $y1 float0to1
  * $z0 float0to1
  * $z1 float0to1
  * $w0 float0to1
  * $w1 float0to1
```

相等比较的距离：`nil`、`bool`、`str`、`int` 用这个。一样给 0，不一样给 1。

```viba
ExactDistance =
    $exact_distance nil
```

编辑距离：`FuzzyString` 用这个。$\frac{d(a,b)}{\max(\lvert a\rvert, \lvert b\rvert)}$，$d$ 是编辑距离：一样给 0，差得最远给 1。

```viba
EditDistance =
    $edit_distance nil
```

0–1 浮点差值：`float0to1` 用这个。$\lvert a - b\rvert$：一样给 0，两端（0 和 1）给 1。

```viba
Float0To1Distance =
    $float0to1_distance nil
```

区域的距离：四个区域用这个。$1 - \frac{1}{N}\sum_{i=1}^{N}\operatorname{IoU}(A_i, B_i)$：一样给 0，每根轴都不相交给 1；坍缩成点的
区域给 1（它跟别的区域的交集测度是 0）。

```viba
RegionDistance =
    $region_distance nil
```

绝对区间的距离：把两个区间当集合，距离是对称差的大小，$\lvert A\rvert + \lvert B\rvert - 2\lvert A \cap B\rvert$：一样给 0（包括两个
相同的点区间），不相交时是两段长度之和——中间隔开的那段不算。它带的是数值本身的单位，没有上界，
不归一化到 1。

```viba
RangeDistance =
    $range_distance nil
```

2-Wasserstein 距离：两个一维高斯之间，$W_2 = \sqrt{(\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2}$。一样给 0，带数值本身的单位，
没有上界，不归一化到 1。

```viba
Wasserstein2Distance =
    $wasserstein2_distance nil
```

不是稳定特征的类型拿到这个：没有方法可比。

```viba
UndefinedDistanceMethod =
    $undefined_distance_method nil
```

特征 `T` 的比较方法：泛型目录选中的文件里那个 `value`；不是稳定特征时是 `UndefinedDistanceMethod`。

```viba
GetDistanceMethod[T] =
    GetDistanceMethodImpl[T].value
```

方法值 `T`（`$exact_distance nil` 这种）的距离是不是归一化到 0–1：绝对区间和高斯值的方法不是，其余
稳定特征的方法是。

```viba
IsDistanceNormalized[T] =
    IsDistanceNormalizedImpl[T].value
```

值是不是一个合法的稳定特征：越界的 `$val0to1`、越界的区域端点都在这里拦住。实现留给宿主。

```viba
check_stable_value_valid =
     bool
  <- $env Env
  <- $value Any
  <- { true when the value is a valid feature: $val0to1 in 0..1; every region axis in 0..1 }
```

## `GetDistanceMethodImpl/__generic__.viba`

这个目录回答"这个稳定特征的比较方法是哪个"；传进来的是特征的类型（`types.Region1D`、
`impl.FuzzyString` 这种），答出来的是一个方法值（`$region_distance nil` 这种）。

每一份模式文件按实参的形状决断：`pattern` 行写一个特征的类型形状，`value` 就是它的方法。决断按
文件名的数字从小到大试，第一个形状对得上的说了算：

- `100.viba`：`pattern $fuzzy str`——`FuzzyString` 的形状——答 `$edit_distance nil`。它排在最前，
  是因为它在判定里和 `str` 互相兜得住（带 tag 的成员落在它的成员类型里），模糊字符串要先认。
- `200.viba` 到 `500.viba`：`nil`、`bool`、`int`、`str` 的形状，答 `$exact_distance nil`。
- `600.viba`：`pattern $val0to1 float`——`float0to1` 的形状——答 `$float0to1_distance nil`。
- `700.viba` 到 `1000.viba`：一维到四维区域的形状（`$x0` … 一路排开），答 `$region_distance nil`。
- `1050.viba`：绝对区间的形状（`$begin (int | float) * $end (int | float)`），答 `$range_distance nil`。
- `1075.viba`：高斯值的形状（`$mean float * $std float`），答 `$wasserstein2_distance nil`。
- `1100.viba`：`pattern A`——兜底——答 `$undefined_distance_method nil`：不是稳定特征的类型没有方法
  可比。

这些模式里写的都是具体类型、没有形参，所以文件名不带份数（带数字前缀的规则见
`viba/core/viba-pattern.md`）；区域和绝对区间那几份 import 了 `stable_val.impl`，因为形状里的
`float0to1` 在那里。

```viba

```

## `GetDistanceMethodImpl/100.viba`

`FuzzyString`：编辑距离。

```viba
pattern $fuzzy str

value = $edit_distance nil
```

## `GetDistanceMethodImpl/200.viba`

`nil`：相等。

```viba
pattern nil

value = $exact_distance nil
```

## `GetDistanceMethodImpl/300.viba`

`bool`：相等。

```viba
pattern bool

value = $exact_distance nil
```

## `GetDistanceMethodImpl/400.viba`

`int`：相等。

```viba
pattern int

value = $exact_distance nil
```

## `GetDistanceMethodImpl/500.viba`

`str`：相等。

```viba
pattern str

value = $exact_distance nil
```

## `GetDistanceMethodImpl/600.viba`

`float0to1`：浮点差值。

```viba
pattern $val0to1 float

value = $float0to1_distance nil
```

## `GetDistanceMethodImpl/700.viba`

一维区域：每轴交并比。

```viba
import stable_val.impl as sv

pattern Object * $x0 sv.float0to1 * $x1 sv.float0to1

value = $region_distance nil
```

## `GetDistanceMethodImpl/800.viba`

二维区域：每轴交并比。

```viba
import stable_val.impl as sv

pattern Object * $x0 sv.float0to1 * $x1 sv.float0to1 * $y0 sv.float0to1 * $y1 sv.float0to1

value = $region_distance nil
```

## `GetDistanceMethodImpl/900.viba`

三维区域：每轴交并比。

```viba
import stable_val.impl as sv

pattern Object * $x0 sv.float0to1 * $x1 sv.float0to1 * $y0 sv.float0to1 * $y1 sv.float0to1 * $z0 sv.float0to1 * $z1 sv.float0to1

value = $region_distance nil
```

## `GetDistanceMethodImpl/1000.viba`

四维区域：每轴交并比。

```viba
import stable_val.impl as sv

pattern Object * $x0 sv.float0to1 * $x1 sv.float0to1 * $y0 sv.float0to1 * $y1 sv.float0to1 * $z0 sv.float0to1 * $z1 sv.float0to1 * $w0 sv.float0to1 * $w1 sv.float0to1

value = $region_distance nil
```

## `GetDistanceMethodImpl/1050.viba`

绝对区间：两个区间的四个端点取 min 和 max 作界，交集除以它。

```viba
pattern $begin (int | float) * $end (int | float)

value = $range_distance nil
```

## `GetDistanceMethodImpl/1075.viba`

高斯值：2-Wasserstein 距离除以四参数界的对角线。

```viba
pattern $mean float * $std float

value = $wasserstein2_distance nil
```

## `GetDistanceMethodImpl/1100.viba`

兜底：任何别的类型都没有方法可比。

```viba
pattern A

value = $undefined_distance_method nil
```

## `IsDistanceNormalizedImpl/__generic__.viba`

这个目录回答"这个方法算出来的距离是不是归一化到 0–1"；传进来的是方法值（`$exact_distance nil` 这种），
不是特征的类型。

归一化的四个，距离都落在 0–1：0 表示完全一样，1 表示最远。

- `$exact_distance`：相等给 0、不等给 1。用在 `nil`、`bool`、`str`、`int` 上。
- `$edit_distance`：$\frac{d(a,b)}{\max(\lvert a\rvert, \lvert b\rvert)}$，$d$ 是编辑距离。用在 `FuzzyString` 上：两串一样给 0，
  一个字都不同给 1（比如 `"abc"` 对 `""`）。
- `$float0to1_distance`：$\lvert a - b\rvert$，$a$、$b$ 都在 0–1 里。用在 `float0to1` 上：一样给 0，0 对 1 给 1。
- `$region_distance`：$1 - \frac{1}{N}\sum_{i=1}^{N}\operatorname{IoU}(A_i, B_i)$。用在 `Region1D` 到 `Region4D` 上：端点全等给 0，每根轴都
  不相交给 1。

不归一化的三个，距离带数值本身的单位、没有上界：

- `$range_distance`：绝对区间，把两个区间当集合，距离是对称差的大小 $\lvert A\rvert + \lvert B\rvert - 2\lvert A \cap B\rvert$。一样给 0；
  不相交时是两段长度之和。
- `$wasserstein2_distance`：两个一维高斯之间的 2-Wasserstein 距离 $W_2 = \sqrt{(\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2}$。一样给 0；
  数值差多少，距离就是多少。
- `$undefined_distance_method`：不是稳定特征，没有距离可比。

```viba
```

## `IsDistanceNormalizedImpl/100.viba`

`$exact_distance`：归一化。

```viba
pattern $exact_distance nil

value = true
```

## `IsDistanceNormalizedImpl/200.viba`

`$edit_distance`：归一化。

```viba
pattern $edit_distance nil

value = true
```

## `IsDistanceNormalizedImpl/300.viba`

`$float0to1_distance`：归一化。

```viba
pattern $float0to1_distance nil

value = true
```

## `IsDistanceNormalizedImpl/400.viba`

`$region_distance`：归一化。

```viba
pattern $region_distance nil

value = true
```

## `IsDistanceNormalizedImpl/500.viba`

`$range_distance`：绝对区间带数值本身的单位，不归一化。

```viba
pattern $range_distance nil

value = false
```

## `IsDistanceNormalizedImpl/600.viba`

`$wasserstein2_distance`：高斯值的 2-Wasserstein 距离带数值本身的单位，不归一化。

```viba
pattern $wasserstein2_distance nil

value = false
```

## `IsDistanceNormalizedImpl/800.viba`

兜底：没列到的方法都算没归一化——绝对区间、高斯值和不是稳定特征的都在这里。

```viba
pattern A

value = false
```

## `demo/estimate.viba`

被测量的稳定函数：答案是一块区域，两个端点由两个宿主函数按这次的样本给出。

```viba
import stable_val.types as types
```

```viba
__decl__ =
     types.Region1D
  <- $env Env
  <= $sample int

args = __get_args__ << __decl__

low =
     float
  <- $env Env
  <= $sample int

high =
     float
  <- $env Env
  <= $sample int
```

```viba
x0 =
    low
  << $env args.env
  << $sample args.sample

x1 =
    high
  << $env args.env
  << $sample args.sample
```

```viba
__impl__ =
    Object
  * $x0 x0
  * $x1 x1
```

## `demo/examples.viba`

一个稳定函数跑几次，`with_in_out_dumped` 把每次的声明、实参、答案各记一份，再按距离看稳定度。

```viba
import stable_val.demo.estimate as estimate
```

```viba
__decl__ =
     Any
  <- $env Env

args = __get_args__ << __decl__
```

```viba
sample1 =
    with_in_out_dumped
  << (args.env.sub_env << args.env << "sample1")
  << estimate
  << $sample 1

sample2 =
    with_in_out_dumped
  << (args.env.sub_env << args.env << "sample2")
  << estimate
  << $sample 2

sample3 =
    with_in_out_dumped
  << (args.env.sub_env << args.env << "sample3")
  << estimate
  << $sample 3
```

```viba
__impl__ =
    Object
  * $sample1 sample1
  * $sample2 sample2
  * $sample3 sample3
```

跑完以后，每次执行留下三份记录：`sample1/type/value.viba` 是 `estimate` 的声明，
`sample1/value/value.viba` 是这次给的实参（`$sample 1`），`sample1/result/value.viba` 是答案——那块
区域。

看稳定度就是看这些答案之间的距离。先问方法：`types.GetDistanceMethod[types.Region1D]` 是
`$region_distance`；再问它归不归一化：`IsDistanceNormalized[$region_distance nil]` 是 true。所以
距离落在 0–1，答案一样的两次执行距离是 0。三次执行的答案两两算距离，得到相邻两次的差异
$d_1, d_2$；再看它们的平均 $\frac{d_1 + d_2}{2}$——这就是这段数据上的稳定度。距离小说明历次答案
一致；距离大说明这个函数在公开数据上还没稳定下来，回静态检查那几条约束里找问题
（[`../core/viba-stable-functions.md`](../core/viba-stable-functions.md)）。

方法不是归一化的那两个（`$range_distance`、`$wasserstein2_distance`）也一样比，只是距离带数值本身
的单位，阈值要按那个单位来定。
