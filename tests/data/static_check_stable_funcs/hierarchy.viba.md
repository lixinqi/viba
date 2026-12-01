稳定函数检查的调用层次。每一节是一份 `.viba` 文件，合起来是 `hierarchy/` 这个目录。

- 正例主链：`top -> stage1 -> stage2 -> stage3 -> stage4 -> leaf`，六层。
- 反例一：`bad_top -> … -> bad_leaf`，六层，叶子没有 `<=`。
- 反例二：`nonkey_top -> … -> nonkey_stage3`，四层，第四层读 `args.other`。
- 反例三：`dyn_top -> dyn_stage1`，第二层调参数里装着的函数。
- 反例四：`local_top`，自己的 `step` 不稳定。
- 反例五：`member_top` 调 `shared.unstable_func`。
- 反例六：`env_key`、`env_key_local`，把 `$env` 写成稳定参数。
- 反例七：`env_read`，把 `args.env.viba_path` 当数据读。
- 其它正例：`stable_top`（带 tag 和不带 tag 的稳定参数混用）、`env_only`、`types_only`、`member_good`、`cycle_a` / `cycle_b`。

## `top.viba`

正例六层链的第 1 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.stage1

__impl__ = stage1
  << (args.env.sub_env << args.env << "stage1")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `stage1.viba`

正例六层链的第 2 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.stage2

__impl__ = stage2
  << (args.env.sub_env << args.env << "stage2")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `stage2.viba`

正例六层链的第 3 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.stage3

__impl__ = stage3
  << (args.env.sub_env << args.env << "stage3")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `stage3.viba`

正例六层链的第 4 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.stage4

__impl__ = stage4
  << (args.env.sub_env << args.env << "stage4")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `stage4.viba`

正例六层链的第 5 层，再往下一层是 `leaf`。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.leaf

__impl__ = leaf
  << (args.env.sub_env << args.env << "leaf")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `leaf.viba`

正例六层链的第 6 层，也是底：两个稳定参数都读。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

__impl__ = combine << args.env << (scale << args.env << args.n << args.step) << args.step
```

## `bad_top.viba`

反例一六层链的第 1 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.bad_stage1

__impl__ = bad_stage1
  << (args.env.sub_env << args.env << "bad_stage1")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `bad_stage1.viba`

第 2 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.bad_stage2

__impl__ = bad_stage2
  << (args.env.sub_env << args.env << "bad_stage2")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `bad_stage2.viba`

第 3 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.bad_stage3

__impl__ = bad_stage3
  << (args.env.sub_env << args.env << "bad_stage3")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `bad_stage3.viba`

第 4 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.bad_stage4

__impl__ = bad_stage4
  << (args.env.sub_env << args.env << "bad_stage4")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `bad_stage4.viba`

第 5 层，再往下一层是 `bad_leaf`。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.bad_leaf

__impl__ = bad_leaf
  << (args.env.sub_env << args.env << "bad_leaf")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `bad_leaf.viba`

第 6 层：两个参数都是 `<-`，没有 `<=`。

```viba
__decl__ =
    int
  <- $env Env
  <- $n int
  <- $step int

args = __get_args__ << __decl__

__impl__ = args.n
```

## `nonkey_top.viba`

反例二四层链的第 1 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.nonkey_stage1

__impl__ = nonkey_stage1
  << (args.env.sub_env << args.env << "nonkey_stage1")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `nonkey_stage1.viba`

第 2 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.nonkey_stage2

__impl__ = nonkey_stage2
  << (args.env.sub_env << args.env << "nonkey_stage2")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `nonkey_stage2.viba`

第 3 层，再往下一层是 `nonkey_stage3`。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.nonkey_stage3

__impl__ = nonkey_stage3
  << (args.env.sub_env << args.env << "nonkey_stage3")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `nonkey_stage3.viba`

第 4 层：读了非稳定参数 `args.other`。

```viba
__decl__ =
    int
  <- $env Env
  <- $other int
  <= $n int

args = __get_args__ << __decl__

__impl__ = args.other
```

## `dyn_top.viba`

反例三两层链的第 1 层。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int
  <= $step int

scale =
    int
  <- $env Env
  <= $n int
  <= $step int

combine =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

import hierarchy.dyn_stage1

__impl__ = dyn_stage1
  << (args.env.sub_env << args.env << "dyn_stage1")
  << (combine << args.env << (scale << args.env << args.n << args.step) << args.step)
  << args.step
```

## `dyn_stage1.viba`

第 2 层：调了参数里装着的函数。

```viba
__decl__ =
    int
  <- $env Env
  <= $f (int <- $env Env)

args = __get_args__ << __decl__

__impl__ = args.f << args.env
```

## `local_top.viba`

反例四：这一层自己定义的 `step` 没有稳定参数。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

step =
    int
  <- $env Env
  <- $x int

args = __get_args__ << __decl__

__impl__ = step << args.env << args.n
```

## `shared.viba`

两个成员函数：`good_func` 稳定，`unstable_func` 不稳定。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

good_func =
    int
  <- $env Env
  <= $x int

unstable_func =
    int
  <- $env Env
  <- $x int

args = __get_args__ << __decl__

__impl__ = good_func << args.env << args.n
```

## `member_good.viba`

正例：调 `shared.good_func`。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

import hierarchy.shared

__impl__ = shared.good_func << (args.env.sub_env << args.env << "shared") << args.n
```

## `member_top.viba`

反例五：调 `shared.unstable_func`。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

import hierarchy.shared

__impl__ = shared.unstable_func << (args.env.sub_env << args.env << "shared") << args.n
```

## `cycle_a.viba`

正例：和 `cycle_b` 互相调用，两边都稳定。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

import hierarchy.cycle_b

__impl__ = cycle_b << (args.env.sub_env << args.env << "cycle_b") << args.n
```

## `cycle_b.viba`

正例：和 `cycle_a` 互相调用。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

import hierarchy.cycle_a

__impl__ = cycle_a << (args.env.sub_env << args.env << "cycle_a") << args.n
```

## `stable_top.viba`

正例：一个不带 tag 的稳定参数 `<= int`，一个带 tag 的 `<= $b`。

```viba
__decl__ =
    int
  <- $env Env
  <= int
  <= $b int

add_both =
    int
  <- $env Env
  <= $x int
  <= $y int

args = __get_args__ << __decl__

__impl__ = add_both << args.env << args.b << args.b
```

## `env_only.viba`

正例：只读 `$env`，稳定参数一个都不读。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

__impl__ = args.env
```

## `types_only.viba`

正例：只有类型，没有函数。

```viba
Point = Object * $x int * $y int
```

## `env_key.viba`

反例五：`$env` 写成了稳定参数。环境是跑这次调用的东西，不是结果可以依赖的值。

```viba
__decl__ =
    int
  <= $env Env

args = __get_args__ << __decl__

__impl__ = args.env
```

## `env_key_local.viba`

反例六：本地的 `f` 把 `$env` 写成稳定参数，模块自己的 `__decl__` 倒是正常的。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

f =
    int
  <= $env Env

args = __get_args__ << __decl__

__impl__ = args.n
```

## `env_read.viba`

反例七：读 `args.env.viba_path`。环境只用来跑调用，不是结果可以依赖的值。

```viba
__decl__ =
    int
  <- $env Env
  <= $n int

args = __get_args__ << __decl__

__impl__ = add << args.env << args.n << args.env.viba_path
```
