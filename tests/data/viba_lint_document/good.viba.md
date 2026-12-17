# `viba_acp/apis.viba`

## `new_session`

```viba
new_session =
     Session
  <- $env Env
```

### `Session`

```viba
Session =
    Object { 一次会话 }
  * $id (
        SessionId
      * { the session's id }
    )
  * $title (
        str
      * { what it shows }
    )
```
