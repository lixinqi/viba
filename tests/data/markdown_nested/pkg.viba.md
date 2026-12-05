一个包文档：`impl.viba` 是普通模块，`types.viba` 用它，`lookup/` 是包里的泛型目录。

## `impl.viba`

```viba
Shape = $val int
```

## `types.viba`

```viba
import pkg.impl as impl
import pkg.lookup as lookup

Range = Object * $x impl.Shape

Method = lookup[int].value
```

## `lookup/__generic__.viba`

```viba
```

## `lookup/100.viba`

模式：参数是 `int` 时答 `$int_method nil`。

```viba
pattern int

value = $int_method nil
```

## `lookup/200.viba`

```viba
pattern A

value = $undefined_method nil
```
