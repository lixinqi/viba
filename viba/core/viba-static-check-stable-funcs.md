# static_check_stable_funcs：这份模块里的函数都是稳定函数吗

## 0. 为什么

研究实验写成稳定函数：人类提某个要求，其余的交给 agent。

1. agent 只拿到一部分公开数据；
2. 它大胆猜想，把猜想写成稳定函数；
3. 静态检查先确认这个函数满足稳定函数的约束（第 2 节）；
4. 在公开数据上跑，把可能的 bug 修掉——训练；
5. 在非公开数据上跑——评估。

最后一步才回答"它稳定吗"。前面几道只是让它有机会稳定：约束在跑之前就验过，公开数据上跑通
不算数——同一个约束在非公开数据上仍然成立，结论才成立。不稳定的部分用 `unstable[...]` 标出来、
稳定部分用 `stable[A]` 标，评估看的是稳定的那部分（第 2.7 节）。

类型里用 `<=` 标稳定参数（[`viba-reference.md`](viba-reference.md) 的运算符表）：`A <- B <= C` 是一个
对 `C` 稳定的函数——`B` 怎么变，结果都不变。

检查读的是源码，不跑：函数链上的 `<=`、模块函数体里 `args.<tag>` 的引用、调用到了谁。函数体在
宿主（`get_func` 那侧），源码里看不见，所以这里查不到它。

## 1. 类型

```viba
static_check_stable_funcs =
    Result[void]
  <- $viba_path list[str]
  <- $importable_module_name (str * { dot-splited module name })
  <- Hint[{
      $viba_path 是找模块的目录列表，$importable_module_name 是点分模块名；模块按运行时同一个 loader 读
      （viba.interpret._Runner），import 在哪里解析得上，这里就在哪里解析。
      答 Ok(nil) 是这份模块里每个函数都是稳定函数；答 $err 是第一条不满足的理由。
    }]
```

## 2. 检查什么

### 2.1 每个函数都要有稳定参数

一个定义，只要它的体是函数链（`A <- B`，或者链），链上就得至少有一个 `<=`。没有稳定参数的函数
可以依赖它收到的任何东西，不算稳定函数。模块自己的 `__decl__` 也算一个函数，同样要有一个 `<=`
（结果标成 `unstable[...]` 的见 2.7）。

```viba
# 对：结果只依赖 $k，$width 怎么变都不影响。
Area =
     float
  <- $env Env
  <- $width float
  <= $k float
```

```viba
# 错：一个 `<=` 都没有，结果可以依赖 $width。
Free =
     float
  <- $env Env
  <- $width float
```

### 2.2 模块函数体只读稳定参数

模块函数体（`__impl__`，以及模块里那些定义取的值）用 `args.<tag>` 取自己的参数：只许读 `$env`
和 `__decl__` 里标了 `<=` 的那些 tag。读一个只收了 `<-` 的 tag 是错的——那个参数可以变，结果就
不只依赖稳定参数了。

```viba
# 对：只读 $k（稳定参数）和 $env。
__decl__ =
     int
  <- $env Env
  <= $k int

args = __get_args__ << __decl__

__impl__ = add << args.env << args.k << 1
```

```viba
# 错：$other 收的是 `<-`，模块函数体不许读它。
__decl__ =
     int
  <- $env Env
  <- $other int
  <= $k int

args = __get_args__ << __decl__

__impl__ = add << args.env << args.other << args.k
```

### 2.3 `$env` 不是稳定参数

环境是跑这次调用的东西，不是结果可以依赖的值：`$env` 那个参数标 `<=` 是错的，写成 `<-`。

```viba
# 错：<= $env Env。
Bad =
     int
  <= $env Env
  <= $k int
```

```viba
# 对：$env 用 <-。
Good =
     int
  <- $env Env
  <= $k int
```

### 2.4 环境不当数据用

`args.env` 可以传给 `$env` 形参，也可以调它的成员；拿到的环境可以再传给别的调用。但把
`args.env.<成员>` 当**值**读（`args.env.viba_path`）是错的：那样能到达下游的东西里就多了一个
不受稳定参数约束的值。

```viba
# 对：环境只当调用用——传给 $env 形参，或者调它的成员。
child = args.env.sub_env << args.env << "child"

__impl__ = sub_env_run << args.env << "run" << f
```

```viba
# 错：把环境的成员当值读。
__impl__ = args.env.viba_path
```

### 2.5 调用要接到稳定函数

一个调用要么接到本模块里带 `<=` 的定义，要么接到 import 进来的模块里带 `<=` 的定义，要么接到
`__decl__` 带 `<=` 的模块（那个模块整个再查一遍），要么是内建算子。源码定不下来的调用
（`args.f << ...`、头不是名字）是错的：没有谁保证它稳定。

```viba
g =
    int
  <- $env Env
  <= $x int

# 对：接到本地带 <= 的 g。
__impl__ = g << args.env << args.k
```

```viba
# 错：头是 args.f，源码定不下来接的是谁。
__impl__ = args.f << args.env
```

```viba
# 错：接到的 h 没有 <=。
h = int <- $env Env <- $x int

__impl__ = h << args.env << args.k
```

### 2.6 调用的实参来自稳定处

稳定调用的每个实参要么来自当前函数的稳定形参（`args.<tag>`），要么来自上游稳定调用的答案，
要么来自 `unstable[...]` 里标了 `stable[A]` 的那一份的 `.value`。字面量和模块自己的 `__decl__`
不算值，也可以给。

一个声明结果是不稳定的稳定调用，它的答案和它的载荷都不能直接当实参。要的是里面标了
`stable[A]` 的那一份：一个 `unstable[FooBarStruct[$stable stable[T]]]` 的答案，实参写
`answer.value.stable.value`——`.value` 拆开 `unstable`，`.stable` 取标了稳定的那一份，
再一个 `.value` 拿到 T。

```viba
# 对：稳定形参、字面量、上游稳定调用的答案。
__impl__ = add << args.env << args.k << (add << args.env << args.k << 1)
```

```viba
report =
     unstable[$name str * $age stable[int]]
  <- $env Env
  <= $k int

# 错：答案本身是 unstable[...]，不能直接当实参。
wrong = add << args.env << args.k << (report << args.env << $k 3)

# 错：载荷里的 $name 也是不稳定的，整份载荷不能当实参。
worst = add << args.env << args.k << (report << args.env << $k 3).value

# 对：取载荷里标了 stable 的那一份，再 .value 拿到 int。
right = add << args.env << args.k << (report << args.env << $k 3).value.age.value
```

### 2.7 稳定函数可以返回 `unstable[T]`

一句话：稳定的整体可以有不稳定的缺口，不稳定的整体可以有稳定的部分。所以稳定函数的声明可以返回
`unstable[T]`（整体不稳定，里面留稳定的部分），也可以返回外层稳定、某个成员是 `unstable[...]`
的积（稳定的整体里留一个缺口）。检查看参数和读法，不看结果类型。

- **稳定的整体，不稳定的缺口**：`Object * $title str * $payload unstable[$name str * $age stable[int]]`
  ——外层积的 `$title` 稳定，`$payload` 是那个缺口，而它自己的 `$age` 又稳定；
- **不稳定的整体，稳定的部分**：`unstable[$name str * $age stable[int]]`——整份记录不稳定，`$age`
  那份稳定；
- 更深的嵌套同理：`stable[$a int * $b unstable[str]]` 的 `$a` 稳定、`$b` 是缺口。

```viba
# 不稳定的整体：答案是 unstable[...]，里面 $age 是稳定部分。
report =
     unstable[$name str * $age stable[int]]
  <- $env Env
  <= $k int
```

```viba
# 稳定的整体里留一个不稳定的缺口。积当结果时要加括号，`<-` 才不会落到最后一个成员上。
card =
    (
        Object
      * $title str
      * $payload unstable[$name str * $age stable[int]]
    )
  <- $env Env
  <= $k int
```

```viba
# 稳定里再套不稳定：$a 稳定，$b 是缺口。
nested =
     stable[$a int * $b unstable[str]]
  <- $env Env
  <= $k int
```

每一层标记都用 `.value` 拆开：

```viba
# report 的答案先 .value 拆开 unstable，取标了 stable 的 $age，再 .value 才是 int。
answer = report << args.env << $k 7

__impl__ = answer.value.age.value
```

### 2.8 稳定形参不能含 `unstable[T]`

稳定形参承诺的是结果可以依赖的那个值；`unstable[T]` 正好是不承诺稳定性的值，所以它不能标
`<=`——不管它在类型里藏得多深（积里、嵌套积里）。这样的参数收 `<-`，它的稳定部分用 `.value`
取出来。

```viba
# 错：<= 的形参是 unstable[int]。
Bad =
     int
  <- $env Env
  <= $k unstable[int]
```

```viba
# 错：藏在内层也不行。
Worse =
     int
  <- $env Env
  <= $k (int * unstable[str])
```

```viba
# 对：不稳定的形参收 <-。
Good =
     int
  <- $env Env
  <- $k unstable[int]
```

## 3. 错误

`$err` 说的是第一条不满足：哪个定义没有稳定参数、哪个定义把 `$env` 标成了稳定参数、哪个定义
把 `unstable[T]` 标成了稳定参数、模块函数体读了哪个非稳定参数、模块函数体把 `args.env.<成员>` 当数据读了、
哪个调用的实参不是来自稳定处、哪个调用接到不稳定的函数、哪个模块读不出来。

报错以 `文件:行:` 开头，指的是出错的那一处：链上的 `<= $env Env` 指那一行 `<=`，读 `args.other`
指那次读，调用接到不稳定的函数指被调函数的定义。模块来自 `.viba.md` 时，行号是文档自己的行号——
节里的行会经 `viba.wiki.markdown.lines_of` 映射回文档。

## 4. 测试

[`tests/test_static_check_stable_funcs.py`](../../tests/test_static_check_stable_funcs.py)。调用层次写在
[`tests/data/static_check_stable_funcs/hierarchy.viba.md`](../../tests/data/static_check_stable_funcs/hierarchy.viba.md)：
一条四层的正例，四条反例，最长的错报本来就是一条调用链（`hierarchy.bad_top: hierarchy.bad_middle:
hierarchy.bad_inner: …`）。第 2 节那两条规则（稳定形参不是 `unstable[T]`、实参来自稳定处）的用例
`unstable_parameter`、`calls_escape_answer`、`calls_escape_value` 也在同一个文件里。
