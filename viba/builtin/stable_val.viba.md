稳定值是历次执行之间可以被判定"还是同一个"的值。判定只有两种：相等，或者按方法相似。相似度
全部归一化到 0–1，评估那侧用同一个阈值判每一支；两个值属于不同的特征时直接判 0。

这份文档是一个包：`impl.viba` 放特征的类型，`types.viba` 放范围、比较方法和校验，`GetDistanceMethodImpl/`
是"特征 → 比较方法"的泛型目录，每一节一份模式文件；`types.viba` 与各模式文件都从 `impl.viba` 取特征
的类型，模式里写的是具体类型，不是形参，所以范围那几份模式能按成员逐个对上。

`types.viba` 里的 `StableValue` 把稳定值的种类列成一支并集，看这一个定义就知道这套词汇表有哪些稳定值。

比较方法一共五个，每个一章。`Exact` 相等给 1、不等给 0，用在 `nil`、`bool`、`str`、`int` 上；
`EditDistance` 给 `1 - d(a, b) / max(len(a), len(b))`（`d` 是编辑距离），用在 `FuzzyString` 上；
`FloatDistance` 给 `1 - |a - b|`（两点都在 0–1 里，差也在 0–1 里），用在 `float0to1` 上——浮点数不比
相等；`RangeIoU` 每根轴一维交并比取平均，1 当且仅当每个端点都相等、0 当且仅当每根轴都不相交，范围在
构造时拒绝坍缩（每根轴 `x0 < x1`）所以并集每轴都为正、`0/0` 不会出现，1D 的点不用范围表示、用
`float0to1`；`UndefinedDistanceMethod` 不是稳定特征的类型才拿到，表示没有方法可比——`is_stable_type`
就是"取到的方法不是它"。

类型给形状，构造函数给约束：`float0to1` 的 `$val0to1` 必须在 0–1 里，范围的每根轴端点都在 0–1 里且
`x0 < x1`。`check_stable_value_valid` 是这条约束的宿主入口，越界的值在这里被拦。

模式文件的决断顺序写在文件名里（`100` 到 `1100`）；名字前面带数字时，那个数字是这一行的 pattern 取
几份。这里每一行的 pattern 都写具体类型、不取形参，所以文件名是纯序号。

## `impl.viba`

0 到 1 之间的 float；范围坐标用它。这个类型是 `$val0to1 float`，值就是 `$val0to1 0.5`。

```viba
float0to1 =
    $val0to1 float
```

按编辑距离比的字符串；带 `$fuzzy` 这个 tag，和裸 `str` 的精确比较分开。值就是 `$fuzzy "…"`。

```viba
FuzzyString =
    $fuzzy str
```

## `types.viba`

这个模块要的两样：泛型目录自己，和 `impl.viba` 里的特征类型。

```viba
import stable_val.GetDistanceMethodImpl as GetDistanceMethodImpl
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

稳定值的种类：基本值、模糊字符串、范围。`StableValue` 把每一支列出来，看这一个定义就知道这套词汇表有哪些稳定值；并集本身不参与判定，判定按 `GetDistanceMethod` 走。

```viba
StableValue =
    Oneof
  | nil
  | bool
  | str
  | FuzzyString
  | int
  | float0to1
  | Range1D
  | Range2D
  | Range3D
  | Range4D
```

一维范围：一根轴的两个端点，`$x0` 和 `$x1`。

```viba
Range1D =
    Object
  * $x0 float0to1
  * $x1 float0to1
```

二维范围：x 轴和 y 轴各两个端点。

```viba
Range2D =
    Object
  * $x0 float0to1
  * $x1 float0to1
  * $y0 float0to1
  * $y1 float0to1
```

三维范围：x、y、z 三根轴。

```viba
Range3D =
    Object
  * $x0 float0to1
  * $x1 float0to1
  * $y0 float0to1
  * $y1 float0to1
  * $z0 float0to1
  * $z1 float0to1
```

四维范围：x、y、z、w 四根轴。

```viba
Range4D =
    Object
  * $x0 float0to1
  * $x1 float0to1
  * $y0 float0to1
  * $y1 float0to1
  * $z0 float0to1
  * $z1 float0to1
  * $w0 float0to1
  * $w1 float0to1
```

相等比较：`nil`、`bool`、`str`、`int` 用这个。

```viba
Exact =
    $exact nil
```

编辑距离相似度：`FuzzyString` 用这个。

```viba
EditDistance =
    $edit_distance nil
```

浮点差值相似度：`float0to1` 用这个。

```viba
FloatDistance =
    $float_distance nil
```

每轴交并比的平均值：四个范围用这个。

```viba
RangeIoU =
    $range_iou nil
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

值是不是一个合法的稳定特征：越界的 `$val0to1`、坍缩或越界的范围都在这里拦住。实现留给宿主。

```viba
check_stable_value_valid =
     bool
  <- $env Env
  <- $value Any
  <- { true when the value is a valid feature: $val0to1 in 0..1; every range axis in 0..1 with x0 < x1 }
```

## `GetDistanceMethodImpl/__generic__.viba`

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

value = $exact nil
```

## `GetDistanceMethodImpl/300.viba`

`bool`：相等。

```viba
pattern bool

value = $exact nil
```

## `GetDistanceMethodImpl/400.viba`

`int`：相等。

```viba
pattern int

value = $exact nil
```

## `GetDistanceMethodImpl/500.viba`

`str`：相等。

```viba
pattern str

value = $exact nil
```

## `GetDistanceMethodImpl/600.viba`

`float0to1`：浮点差值。

```viba
pattern $val0to1 float

value = $float_distance nil
```

## `GetDistanceMethodImpl/700.viba`

一维范围：每轴交并比。

```viba
import stable_val.impl as sv

pattern Object * $x0 sv.float0to1 * $x1 sv.float0to1

value = $range_iou nil
```

## `GetDistanceMethodImpl/800.viba`

二维范围：每轴交并比。

```viba
import stable_val.impl as sv

pattern Object * $x0 sv.float0to1 * $x1 sv.float0to1 * $y0 sv.float0to1 * $y1 sv.float0to1

value = $range_iou nil
```

## `GetDistanceMethodImpl/900.viba`

三维范围：每轴交并比。

```viba
import stable_val.impl as sv

pattern Object * $x0 sv.float0to1 * $x1 sv.float0to1 * $y0 sv.float0to1 * $y1 sv.float0to1 * $z0 sv.float0to1 * $z1 sv.float0to1

value = $range_iou nil
```

## `GetDistanceMethodImpl/1000.viba`

四维范围：每轴交并比。

```viba
import stable_val.impl as sv

pattern Object * $x0 sv.float0to1 * $x1 sv.float0to1 * $y0 sv.float0to1 * $y1 sv.float0to1 * $z0 sv.float0to1 * $z1 sv.float0to1 * $w0 sv.float0to1 * $w1 sv.float0to1

value = $range_iou nil
```

## `GetDistanceMethodImpl/1100.viba`

兜底：任何别的类型都没有方法可比。

```viba
pattern A

value = $undefined_distance_method nil
```
