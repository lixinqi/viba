# static_check_pure_funcs：这份模块里的函数都是纯函数吗

类型里用 `<=` 标关键参数（[`viba-reference.md`](viba-reference.md) 的运算符表）：`A <- B <= C` 是一个
对 `C` 纯的函数——`B` 怎么变，结果都不变。这个入口读一份模块，问它里面的函数是不是都满足这条。

不跑。读的是源码：函数链上的 `<=`、模块体里 `args.<tag>` 的引用、调用到了谁。函数体在宿主
（`get_func` 那侧），源码里看不见，所以这里查不到它。

## 1. 类型

```viba
static_check_pure_funcs =
    Result[void]
  <- $viba_path list[str]
  <- $importable_module_name (str * { dot-splited module name })
  <- Hint[{
      $viba_path 是找模块的目录列表，$importable_module_name 是点分模块名；模块按运行时同一个 loader 读
      （viba.interpret._Runner），import 在哪里解析得上，这里就在哪里解析。
      答 Ok(nil) 是这份模块里每个函数都是纯函数；答 $err 是第一条不满足的理由。
    }]
```

## 2. 检查什么

- **每个函数都有 `<=`。** 一个定义，只要它的体是函数链（`A <- B`，或者链），就得至少有一个关键
  参数。没有关键参数的函数可以依赖它收到的任何东西，不算纯。
- **模块体只读关键参数。** 模块体用 `args.<tag>` 取自己的参数；只许读 `$env` 和 `__decl__` 里标了
  `<=` 的那些 tag。`args.b` 在 `b` 不是关键参数时是错的。
- **`$env` 不是关键参数。** 环境是跑这次调用的东西，不是结果可以依赖的值；`<= $env Env` 是错的，
  写成 `<- $env Env`。
- **环境不当数据用。** `args.env` 可以传给 `$env` 形参，也可以调它的成员
  （`args.env.sub_env << args.env << "child"`），但把 `args.env.<成员>` 当值读（`args.env.viba_path`）
  是错的。这样能到达下游关键参数的东西只剩关键形参、字面量和纯调用的结果。
- **调用到的是纯函数。** 一个调用要么接到本模块里带 `<=` 的定义、要么接到 import 进来的模块里带
  `<=` 的定义、要么接到 `__decl__` 带 `<=` 的模块（那个模块整个再查一遍），要么是内建算子。源码定不下
  来的调用（`args.f << ...`、头不是名字）是错的：没有谁保证它纯。

## 3. 错误

`$err` 说的是第一条不满足：哪个定义没有关键参数、哪个定义把 `$env` 标成了关键参数、模块体读了
哪个非关键参数、模块体把 `args.env.<成员>` 当数据读了、哪个调用接不到纯函数、哪个模块读不出来。

报错以 `文件:行:` 开头，指的是出错的那一处：链上的 `<= $env Env` 指那一行 `<=`，读 `args.other`
指那次读，调用接到不纯的函数指被调函数的定义。模块来自 `.viba.md` 时，行号是文档自己的行号——
节里的行会经 `viba.wiki.markdown.lines_of` 映射回文档。

## 4. 测试

[`tests/test_static_check_pure_funcs.py`](../../tests/test_static_check_pure_funcs.py)。调用层次写在
[`tests/data/static_check_pure_funcs/hierarchy.viba.md`](../../tests/data/static_check_pure_funcs/hierarchy.viba.md)：
一条四层的正例，四条反例，最长的错报本来就是一条调用链（`hierarchy.bad_top: hierarchy.bad_middle:
hierarchy.bad_inner: …`）。
