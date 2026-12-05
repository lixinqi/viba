"""viba.static_check_stable_funcs — is every function of a module a stable function?

    from viba.static_check_stable_funcs import static_check_stable_funcs

    static_check_stable_funcs(["kb"], "report")
    # Ok(None), or Err(the first part of the design that is not stable)

A function is stable when its type chain marks at least one stable parameter with
`<=`: the result depends only on those. `A <- B <= C` is a stable function of C;
B may vary and the answer does not.

The check reads the design, it does not run it:

- Every definition in the module whose body is a function chain must have a key
  parameter (`<=`). A function without one may depend on every argument it is
  given, so it is not stable.
- A stable parameter belongs to the function that declares it. The module function body reads its
  arguments as `args.<tag>`; only the module's own stable tags and `$env` may be
  read there. `args.b` is a mistake when `b` is no stable parameter.
- `$env` is no key: it is the environment that runs the call, not a value the
  result may depend on. `<= $env Env` is a mistake; write `<- $env Env`.
- The environment is no value: `args.env` may be passed to a `$env` parameter,
  and its members may be called (`args.env.sub_env << ...`), but a member read
  as data (`args.env.viba_path`) is a mistake. Everything that can reach a stable
  position is then a stable parameter, a literal, or a call's answer.
- A call must reach a stable function: a definition of this module with stable parameters, a
  definition of an imported module with stable parameters, a module whose `__decl__` has
  stable parameters (checked in turn), or a builtin operator. A call the source cannot
  decide — `args.f << ...`, or a head that is no name — is a mistake: nothing
  promises it stable.
- An argument of a stable call comes from a stable place: a stable parameter
  (`args.<tag>`), a stable call's answer, or the `.value` of a `stable[A]` part
  inside an `unstable[...]` (`.value.stable.value`) — never the unstable answer
  itself, and never its payload: the payload holds unstables too.
- A stable parameter carries no `unstable[T]`, however deep: a value whose
  stability is not promised is no input the result may depend on. It goes in
  with `<-`, and its stable parts are taken out with `.value`.
- A stable function may answer `unstable[T]` (the escape hatch), and the answer
  may be nested: an outer product can stay stable with an `unstable[...]` member
  inside it, and an `unstable[...]` can carry `stable[A]` parts.
- A stable value is a `StableValue` kind: the leaves of the answer — and the `T`
  of every `stable[T]`, however deep — are one of `nil`, `bool`, `str`,
  `FuzzyString`, `int`, `float0to1` and `Region1D` to `Region4D`
  (`viba/builtin/stable_val.viba.md`), or a composite of them. Every leaf under
  an `unstable[...]` is left alone: that part says it is not stable.

An error is `file:line: message`, so it is read where the mistake is. A module
taken from a `.viba.md` document reports the document's own line: the section's
line is mapped back through `viba.wiki.markdown.lines_of`.

`viba_path` and `importable_module_name` are the interpreter's own: the module
is found and read the way a run would find it, through `viba.interpret._Runner`,
so an import resolves where the run would resolve it. Nothing is run.
"""

from __future__ import annotations

from typing import Optional

from viba import viba_ast
from viba.interpret import _Runner, builtin_directory_name
from viba.is_sub_type import is_sub_type
from viba.type import (
    AstNodeType,
    BUILTIN_MODULE,
    CustomModuleType,
    Err,
    Ok,
    Result,
    module_get_type,
)
from viba.wiki import markdown
from viba.wiki.design_walk import call_parts, is_definition

__all__ = ["static_check_stable_funcs"]

# The operators the interpreter answers itself; they read their own arguments
# only, so a stable function may call them.
_INTERPRETER_STABLE = ("__get_args__", "__import__")

# The environment's tag: the parameter that runs the call, never a key.
ENVIRON_TAG = "$env"

_ENV_STABLE_TEXT = ("marks $env as a stable parameter: the environment runs the call, "
                 "it is no value the result may depend on (write it "
                 "`<- $env Env`)")
_UNSTABLE_STABLE_TEXT = ("has a stable parameter whose type is unstable: a stable "
                         "parameter carries no `unstable[T]` (write it with `<-`, or "
                         "take the stable parts out of it with `.value`)")


class StableCheckErr(Exception):
    """The first part of the design that is not a stable function, and where."""

    def __init__(self, message: str, path: str = None, line: int = None):
        super().__init__(message)
        self.message = message
        self.path = path
        self.line = line

    def __str__(self) -> str:
        if self.path is not None and self.line is not None:
            return f"{self.path}:{self.line}: {self.message}"
        if self.path is not None:
            return f"{self.path}: {self.message}"
        return self.message


def static_check_stable_funcs(viba_path, importable_module_name) -> Result:
    """Result[void]: Ok(None), or why this module holds a function that is not stable."""
    problem = _argument_problem(viba_path, importable_module_name)
    if problem is not None:
        return Err(problem)
    runner = _Runner(":".join(viba_path))
    try:
        _Checker(runner).check_module(importable_module_name)
    except StableCheckErr as mistake:
        return Err(str(mistake))
    except Exception as mistake:                  # a module that does not load
        return Err(str(mistake))
    return Ok(None)


def _argument_problem(viba_path, importable_module_name) -> Optional[str]:
    if not isinstance(viba_path, list) or not all(
            isinstance(path, str) for path in viba_path):
        return f"viba_path is a list of directories, not {viba_path!r}"
    if not isinstance(importable_module_name, str) or not importable_module_name:
        return (f"the module name is a dotted string, like 'pkg.mod', "
                f"not {importable_module_name!r}")
    return None


class _Checker:
    """Reads one module, then every module it calls, and asks the three questions."""

    def __init__(self, runner: _Runner):
        self.runner = runner
        self.visited = set()            # module file paths already checked
        self._env_call_heads = set()    # `args.env.member` nodes that are called
        self._documents = {}            # document path -> {section: [(text, line)]}
        self._stable_value = None       # (the `StableValue` body, its module)
        self._stable_value_loaded = False

    def check_module(self, name: str, near=None) -> None:
        self._module(self._load(name, near))

    # ---- where a mistake is ----

    def _position(self, module, node, fallback=None):
        """(path, line) of `node` in `module`; a document's line is the document's."""
        line = getattr(node, "lineno", None)
        if not isinstance(line, int) or line <= 0:
            line = fallback
        if not isinstance(line, int) or line <= 0:
            line = None
        path = getattr(module, "file_path", None)
        if path is not None and path.endswith(".viba.md") and line is not None:
            line = self._document_line(module, path, line)
        return path, line

    def _document_line(self, module, path: str, line: int) -> int:
        sections = self._documents.get(path)
        if sections is None:
            try:
                with open(path, encoding="utf-8") as handle:
                    source = handle.read()
                sections = {name: lines for name, lines in markdown.lines_of(source)}
            except OSError:
                sections = {}
            self._documents[path] = sections
        name = (getattr(module, "name", "") or "").rsplit(".", 1)[-1]
        lines = sections.get(f"{name}.viba")
        if lines is not None and 1 <= line <= len(lines):
            return lines[line - 1][1]
        return line

    # ---- loading ----

    def _load(self, name: str, near, module=None, node=None) -> CustomModuleType:
        loaded = self.runner.imported(name, near)
        if isinstance(loaded, Err):
            raise StableCheckErr(f"cannot read the module {name!r}: {loaded.msg}",
                               *self._position(module, node))
        module_given = loaded.ok_value
        if not isinstance(module_given, CustomModuleType):
            raise StableCheckErr(
                f"{name!r} names a generic: a generic answers an application, "
                f"not a bare name", *self._position(module, node))
        return module_given

    def _module(self, module: CustomModuleType) -> None:
        # One `.viba.md` document holds several modules and all of them carry the
        # document as their file path; the module's own name is what tells them
        # apart (and what a cycle comes back as).
        key = getattr(module, "name", None) or getattr(module, "file_path", None) or id(module)
        if key in self.visited:
            return
        self.visited.add(key)
        label = getattr(module, "name", "") or label_of(module)
        try:
            self._module_body(module)
        except StableCheckErr as mistake:
            raise StableCheckErr(f"{label}: {mistake.message}",
                               mistake.path, mistake.line)

    def _module_body(self, module: CustomModuleType) -> None:
        definitions = [node for node in module.module.body if is_definition(node)]
        local = {definition.name: definition for definition in definitions}
        imports = {}
        for node in module.module.body:
            if isinstance(node, viba_ast.Import):
                local_name = node.alias or node.module.split(".")[-1]
                imports[local_name] = node.module
        for definition in definitions:
            self._function(definition, module)
        for definition in definitions:
            self._markers(definition.body, module, definition.name)
        declaration = local.get("__decl__")
        if declaration is not None:
            self._markers(declaration.body, module, "__decl__")
        body_stable_tags = _stable_tags(local.get("__decl__")) | {"env"}
        for definition in definitions:
            self._reads(definition.body, body_stable_tags, definition.name, module,
                        local, imports)

    # ---- the three questions ----

    def _function(self, definition, module) -> None:
        """Every function definition declares a key: otherwise it is no stable one."""
        if not _is_function(definition.body):
            return
        problem, node = _stability_problem(definition)
        if problem is not None:
            raise StableCheckErr(f"{definition.name} {problem}",
                               *self._position(module, node,
                                               fallback=definition.lineno))
        self._answer(definition, module)

    def _answer(self, definition, module) -> None:
        """A stable function answers a stable value, or the `unstable[...]` escape.

        The stable values are the `StableValue` kinds; an answer that is not one
        of them says nothing a later run can compare, so it is no stable answer.
        An answer holding an `unstable[...]` is the escape the design gives: the
        value says itself that it is not stable.
        """
        answer = _elements(definition.body)[0]
        for leaf in _leaf_types(answer):
            if self._judge(leaf, module) is not False:
                continue
            what = (f"answers {viba_ast.unparse_type(answer)}, which is no stable value"
                    if leaf is answer else
                    f"answers {viba_ast.unparse_type(answer)}, and its leaf "
                    f"{viba_ast.unparse_type(leaf)} is no stable value")
            raise StableCheckErr(
                f"{definition.name} {what}: a stable function answers the stable "
                f"values — {self._stable_value_names()} — or a composite of them; "
                f"answer a value that is not stable with `unstable[...]` (the escape)",
                *self._position(module, leaf, fallback=definition.lineno))

    def _markers(self, node, module, where: str) -> None:
        """Every `stable[T]` marks a stable value: a `T` of the `StableValue` kinds."""
        if _is_stable_type(node) and len(node.args) == 1:
            argument = node.args[0]
            for leaf in _leaf_types(argument):
                if self._judge(leaf, module) is not False:
                    continue
                what = (f"marks {viba_ast.unparse_type(argument)}, which is no stable value"
                        if leaf is argument else
                        f"marks {viba_ast.unparse_type(argument)}, and its leaf "
                        f"{viba_ast.unparse_type(leaf)} is no stable value")
                raise StableCheckErr(
                    f"the `stable[...]` in {where} {what}: a marked part is the "
                    f"stable values — {self._stable_value_names()} — or a composite "
                    f"of them",
                    *self._position(module, leaf))
        for child in viba_ast.iter_child_nodes(node):
            self._markers(child, module, where)

    # ---- the stable values ----

    def _stable_value_type(self):
        """(the `StableValue` body, its module), or None when it cannot be read."""
        if self._stable_value_loaded:
            return self._stable_value
        self._stable_value_loaded = True
        loaded = self.runner.imported("stable_val.types", None)
        if not isinstance(loaded, Ok) or not isinstance(loaded.ok_value,
                                                       CustomModuleType):
            return None
        module = loaded.ok_value
        for node in module.module.body:
            if is_definition(node) and node.name == "StableValue":
                self._stable_value = (node.body, module)
                return self._stable_value
        return None

    def _stable_value_names(self) -> str:
        """The stable value kinds, as the list a reader compares an answer with."""
        target = self._stable_value_type()
        if target is None:
            return "StableValue"
        body = target[0]
        elements = _sum_elements(body) if isinstance(
            body, (viba_ast.Sum, viba_ast.SumChain)) else [body]
        names = [viba_ast.unparse_type(element) for element in elements
                 if not _is_unit_name(element)]
        return ", ".join(names) if names else "StableValue"

    def _judge(self, node, module) -> Optional[bool]:
        """`is_sub_type(node, StableValue)`, or None when it cannot be judged."""
        target = self._stable_value_type()
        if target is None:
            return None
        judged = is_sub_type(AstNodeType(node, module),
                             AstNodeType(target[0], target[1]))
        if isinstance(judged, Err):
            return None
        return judged.ok_value

    def _reads(self, node, stable_tags: set, where: str, module, local, imports) -> None:
        """The module function body may read `$env` and its own stable parameters, and call stable functions."""
        if node is None:
            return
        if isinstance(node, viba_ast.Partial):
            self._call(node, where, module, local, imports, stable_tags)
            head, _arguments = call_parts(node)
            if (isinstance(head, viba_ast.TypeRef)
                    and head.name.startswith("args.env.")):
                # `args.env.sub_env << ...` is the environment's protocol, not a
                # value read out of it.
                self._env_call_heads.add(id(head))
        if isinstance(node, viba_ast.TypeRef) and node.name.startswith("args."):
            parts = node.name.split(".")
            if len(parts) > 2 and parts[1] == "env":
                if id(node) not in self._env_call_heads:
                    raise StableCheckErr(
                        f"the module function body reads {node.name} in {where}: the "
                        f"environment only runs the call, it is no value; pass "
                        f"`args.env` itself, or call an environment member "
                        f"(`args.env.sub_env << ...`)", *self._position(module, node))
            else:
                tag = parts[1]
                if tag not in stable_tags:
                    raise StableCheckErr(
                        f"the module function body reads args.{tag} in {where}, but "
                        f"{tag} is no key parameter (mark it `<=`)",
                        *self._position(module, node))
        if isinstance(node, viba_ast.MemberTaken):
            root, tail = _name_chain(node)
            if root == "args" and tail and tail[0] not in stable_tags:
                raise StableCheckErr(
                    f"the module function body reads args.{tail[0]} in {where}, but "
                    f"{tail[0]} is no key parameter (mark it `<=`)",
                    *self._position(module, node))
        for child in viba_ast.iter_child_nodes(node):
            self._reads(child, stable_tags, where, module, local, imports)

    def _stable_argument(self, node, where: str, module, local, imports,
                         stable_tags) -> None:
        """A call's argument comes from a stable place.

        A stable parameter, a stable call's answer, or the `.value` of a
        `stable[A]` part inside an `unstable[...]` — never the unstable answer
        itself, and never the payload of one: the payload holds unstables too.
        """
        inner = node.type if isinstance(node, viba_ast.Tagged) else node
        source = self._stable_source(inner, stable_tags, local, imports)
        if source is True:
            return
        if source == "unstable":
            raise StableCheckErr(
                f"the argument in {where} is an unstable answer: take a "
                f"`stable[A]` part of it (`.value.stable.value`), not the "
                f"answer or its payload: {viba_ast.unparse_type(inner)}",
                *self._position(module, inner))
        raise StableCheckErr(
            f"the argument in {where} is not from a stable parameter, a stable "
            f"call, or a `stable[A]` part of an unstable answer: "
            f"{viba_ast.unparse_type(inner)}", *self._position(module, inner))

    def _stable_source(self, node, stable_tags, local, imports, seen=None) -> object:
        """True when this piece is a stable value, "unstable" when it is an
        unstable answer (or its payload), False when it is neither."""
        if isinstance(node, viba_ast.Tagged):
            return self._stable_source(node.type, stable_tags, local, imports, seen)
        if isinstance(node, (viba_ast.Constant, viba_ast.Nil, viba_ast.Never,
                             viba_ast.Any)):
            return True
        if isinstance(node, viba_ast.Tuple):
            return all(self._stable_source(element, stable_tags, local, imports,
                                           seen) is True
                       for element in node.elements)
        if isinstance(node, (viba_ast.Product, viba_ast.ProductChain)):
            return all(self._stable_source(factor, stable_tags, local, imports,
                                           seen) is True
                       for factor in _factors(node))
        if isinstance(node, viba_ast.TypeApp):
            return all(self._stable_source(argument, stable_tags, local, imports,
                                           seen) is True
                       for argument in node.args)
        if isinstance(node, viba_ast.MemberTaken):
            base, names = _member_names(node)
            return self._chain_source(base, names, stable_tags, local, imports,
                                      seen)
        if isinstance(node, viba_ast.Partial):
            return self._chain_source(node, [], stable_tags, local, imports, seen)
        if isinstance(node, viba_ast.TypeRef):
            name = node.name
            root, _, rest = name.partition(".")
            names = rest.split(".") if rest else []
            if name == "__decl__":
                return True
            if root == "args":
                if not names:
                    return False
                tag = names[0]
                if tag not in stable_tags and tag != "env":
                    return False
                return True         # a member of a stable value is stable too
            if root in local and root not in (seen or set()):
                return self._chain_source(local[root], names, stable_tags, local,
                                          imports, set(seen or set()) | {root})
            return root in imports or builtin_directory_name(root) is not None
        return False

    def _chain_source(self, base, names, stable_tags, local, imports, seen):
        """The value a base and the members taken off it stand for."""
        if isinstance(base, viba_ast.TypeRef):
            name = base.name
            if name == "__decl__":
                return True
            if name.startswith("args."):
                parts = name.split(".")
                if not (len(parts) >= 2 and (parts[1] in stable_tags
                                             or parts[1] == "env")):
                    return False
                return True
            if name in local and name not in (seen or set()):
                seen = set(seen or set()) | {name}
                return self._chain_source(local[name], names, stable_tags, local,
                                          imports, seen)
            if name in imports or builtin_directory_name(name) is not None:
                return True
            return False
        definition = base if is_definition(base) else None
        body = definition.body if definition is not None else base
        if isinstance(body, viba_ast.Partial):
            return self._call_answer_source(body, names, local, imports)
        if not names:
            return self._stable_source(body, stable_tags, local, imports, seen)
        return self._stable_source(body, stable_tags, local, imports, seen) is True

    def _call_answer_source(self, call, names, local, imports):
        """The value a call's answer (and the members taken off it) stands for."""
        answer = self._answer_type(call, local, imports)
        if answer is None:
            return True             # no design to read: the call check says the rest
        payload = _unstable_payload(answer)
        if payload is not None:
            # An unstable answer: only a `stable[A]` part of it is a stable value.
            rest = names[1:] if names and names[0] == "value" else None
            if rest is None:
                return "unstable"
            if not rest:
                return True if _is_stable_type(payload) else "unstable"
            if _is_stable_type(payload):
                return True
            members = _stable_members(payload)
            return True if rest[0] in members else "unstable"
        if _carries_unstable(answer):
            # An outer stable answer with an unstable part: only the marked parts.
            members = _stable_members(answer)
            if names and names[0] in members:
                return True
            return "unstable"
        return True                 # a stable answer, and its members, are stable

    def _answer_type(self, call, local, imports, module=None):
        """The declared answer of the function this call reaches, or None."""
        head, _arguments = call_parts(call)
        if not isinstance(head, viba_ast.TypeRef):
            return None
        name = head.name
        definition = None
        if name in local:
            definition = local[name]
        elif "." in name:
            owner, _, member = name.partition(".")
            if owner in imports:
                try:
                    loaded = self._load(imports[owner], None)
                except StableCheckErr:
                    return None
                definition = next((node for node in loaded.module.body
                                   if is_definition(node) and node.name == member),
                                  None)
        elif name in imports:
            try:
                loaded = self._load(imports[name], None)
            except StableCheckErr:
                return None
            declaration = _declaration(loaded)
            if declaration is None or not _is_function(declaration.body):
                return None
            return _elements(declaration.body)[0]
        else:
            found = BUILTIN_MODULE.lookup(name)
            if isinstance(found, Ok) and isinstance(found.ok_value, AstNodeType):
                definition = found.ok_value.ast_node
        if definition is None or not _is_function(definition.body):
            return None
        return _elements(definition.body)[0]

    def _call(self, node, where: str, module, local, imports, stable_tags) -> None:
        head, arguments = call_parts(node)
        for argument in arguments:
            self._stable_argument(argument, where, module, local, imports,
                                  stable_tags)
        if isinstance(head, viba_ast.TypeRef):
            self._call_by_name(head.name, where, node, module, local, imports)
            return
        if isinstance(head, viba_ast.MemberTaken):
            owner, member = _member_taken(head)
            if owner is not None:
                self._call_member(owner, member, where, node, module, local, imports)
                return
        raise StableCheckErr(
            f"the call in {where} has no name a check can settle "
            f"({viba_ast.unparse_type(head)}): a stable function may call only "
            f"a stable function", *self._position(module, node))

    def _call_by_name(self, name: str, where: str, call_node, module, local,
                      imports) -> None:
        if "." in name:
            head, _, member = name.partition(".")
            if head == "args":
                if member == "env" or member.startswith("env."):
                    return                  # the environment protocol, not a design step
                raise StableCheckErr(
                    f"the call {name!r} in {where} goes through an argument: "
                    f"a stable function may call only a stable function",
                    *self._position(module, call_node))
            if head in imports:
                self._call_member(head, member, where, call_node, module, local,
                                  imports)
                return
            raise StableCheckErr(
                f"the call {name!r} in {where} is not resolved: a stable function "
                f"may call only a stable function",
                *self._position(module, call_node))
        if name in local:
            self._call_definition(local[name], name, where, module)
            return
        if name in imports:
            self._call_module(imports[name], where, call_node, module)
            return
        if name in _INTERPRETER_STABLE or isinstance(BUILTIN_MODULE.lookup(name), Ok):
            return                          # the builtin vocabulary is stable
        found = module_get_type(module, name)
        if isinstance(found, Ok) and isinstance(found.ok_value, AstNodeType):
            definition = found.ok_value.ast_node
            if is_definition(definition):
                self._call_definition(definition, name, where,
                                      found.ok_value.container_module)
                return
        raise StableCheckErr(
            f"the call {name!r} in {where} is not resolved: a stable function "
            f"may call only a stable function", *self._position(module, call_node))

    def _call_member(self, owner: str, member: str, where: str, call_node,
                     module, local, imports) -> None:
        if owner not in imports:
            raise StableCheckErr(
                f"the call {owner}.{member} in {where} is no member of an "
                f"imported module: a stable function may call only a stable function",
                *self._position(module, call_node))
        called = self._load(imports[owner], getattr(module, "file_path", None),
                            module, call_node)
        definition = next((node for node in called.module.body
                           if is_definition(node) and node.name == member), None)
        if definition is None:
            raise StableCheckErr(
                f"the module {imports[owner]!r} has no {member}: a stable function "
                f"may call only a stable function", *self._position(module, call_node))
        self._call_definition(definition, f"{owner}.{member}", where, called)
        # Only the member being called is checked: the rest of that module is
        # no part of this call (a module called whole is another question).

    def _call_definition(self, definition, name: str, where: str, container) -> None:
        if not _is_function(definition.body):
            raise StableCheckErr(
                f"{name} called in {where} is no function: a stable function may "
                f"call only a stable function",
                *self._position(container, definition))
        problem, node = _stability_problem(definition)
        if problem is not None:
            raise StableCheckErr(
                f"{name} called in {where} {problem}",
                *self._position(container, node, fallback=definition.lineno))

    def _call_module(self, name: str, where: str, call_node, module) -> None:
        called = self._load(name, getattr(module, "file_path", None), module, call_node)
        declaration = _declaration(called)
        if declaration is None or not _key_indexes(declaration.body):
            raise StableCheckErr(
                f"the module {name!r} called in {where} is no stable function "
                f"module: its __decl__ has no key parameter",
                *self._position(called, declaration))
        self._module(called)


# ----------------------------------------------------------------------
# Readings of a definition's chain
# ----------------------------------------------------------------------


def _is_function(node) -> bool:
    return isinstance(node, (viba_ast.Exponent, viba_ast.ExponentChain))


def _stability_problem(definition):
    """(why this function is no stable one, the node to blame), or (None, None)."""
    problem = _env_key_problem(definition.body)
    if problem is not None:
        return _ENV_STABLE_TEXT, problem
    problem = _unstable_key_problem(definition.body)
    if problem is not None:
        return _UNSTABLE_STABLE_TEXT, problem
    if not _key_indexes(definition.body):
        return "is no stable function: no parameter is marked with `<=`", definition
    return None, None


def _key_elements(node):
    """The `<=` parameters of this chain, as the nodes that spell them."""
    if not _is_function(node):
        return []
    indexes = _key_indexes(node)
    elements = _elements(node)
    return [elements[index] for index in indexes if index < len(elements)]


def _unstable_key_problem(node):
    """The first `<=` parameter whose type carries `unstable[...]`, or None.

    A stable parameter promises a value the result may depend on; an
    `unstable[T]` is exactly the value that promise excludes, so it is no stable
    parameter — it goes in with `<-`, and the stable parts are taken out of it.
    """
    for element in _key_elements(node):
        spelled = element.type if isinstance(element, viba_ast.Tagged) else element
        found = _first_unstable(spelled)
        if found is not None:
            return found
    return None


def _sum_elements(node):
    """A sum's branches in source order (a chain, or the binary form)."""
    if isinstance(node, viba_ast.SumChain):
        return list(node.elements)
    if isinstance(node, viba_ast.Sum):
        return _sum_elements(node.left) + _sum_elements(node.right)
    return [node]


_UNIT_NAMES = ("Object", "Oneof", "never")

# The nodes a type is built out of: a leaf has none of them under it.
_TYPE_PARTS = (
    viba_ast.Tagged, viba_ast.Product, viba_ast.ProductChain,
    viba_ast.Sum, viba_ast.SumChain,
    viba_ast.Exponent, viba_ast.ExponentChain, viba_ast.Tuple,
    viba_ast.TypeApp,
)


def _type_parts(node):
    """The types this node is built out of, in source order."""
    if isinstance(node, viba_ast.Tagged):
        return [node.type]
    if isinstance(node, (viba_ast.Product, viba_ast.Sum)):
        return [node.left, node.right]
    if isinstance(node, viba_ast.Exponent):
        return [node.result, node.argument]
    if isinstance(node, (viba_ast.ProductChain, viba_ast.SumChain,
                         viba_ast.ExponentChain, viba_ast.Tuple)):
        return list(node.elements)
    if isinstance(node, viba_ast.TypeApp):
        return list(node.args)
    return []


def _leaf_types(node):
    """The leaf types of a type: the parts a value's own kind is read off.

    A product, a sum, a chain, a tuple and a container are built on top of the
    leaves; an `unstable[...]` says its part is not stable, so it has no leaf to
    check; a unit head carries no value.
    """
    if isinstance(node, viba_ast.HintBlock):
        return []
    if isinstance(node, viba_ast.TypeApp) and node.constructor == "unstable":
        return []
    if isinstance(node, viba_ast.TypeRef) and node.name in _UNIT_NAMES:
        return []
    parts = _type_parts(node)
    if not parts:
        return [node]
    leaves = []
    for part in parts:
        leaves.extend(_leaf_types(part))
    return leaves


def _is_unit_name(node) -> bool:
    """Whether this branch is a unit head — it carries no value, so it is no kind."""
    return isinstance(node, viba_ast.TypeRef) and node.name in _UNIT_NAMES


def _first_unstable(node):
    """The first `unstable[...]` in this type, or None."""
    if isinstance(node, viba_ast.TypeApp) and node.constructor == "unstable":
        return node
    for child in viba_ast.iter_child_nodes(node):
        found = _first_unstable(child)
        if found is not None:
            return found
    return None


def _carries_unstable(node) -> bool:
    """Whether this type has an `unstable[...]` in it, however deep."""
    if isinstance(node, viba_ast.TypeApp) and node.constructor == "unstable":
        return True
    return any(_carries_unstable(child) for child in viba_ast.iter_child_nodes(node))


def _env_key_problem(node):
    """The `<= $env ...` link anywhere in this type, or None."""
    if isinstance(node, viba_ast.PureExponent):
        argument = node.argument
        if isinstance(argument, viba_ast.Tagged) and argument.tag == ENVIRON_TAG:
            return node
    if isinstance(node, viba_ast.PureExponentChain):
        elements = node.elements
        for index in node.keys:
            if 0 <= index < len(elements):
                element = elements[index]
                if (isinstance(element, viba_ast.Tagged)
                        and element.tag == ENVIRON_TAG):
                    return node
    for child in viba_ast.iter_child_nodes(node):
        problem = _env_key_problem(child)
        if problem is not None:
            return problem
    return None


def _key_indexes(node) -> set:
    """The indexes in `elements` whose link is `<=` (1 is the first argument)."""
    if isinstance(node, viba_ast.PureExponentChain):
        return set(node.keys)
    links = []
    current = node
    while isinstance(current, viba_ast.Exponent):
        links.append(isinstance(current, viba_ast.PureExponent))
        current = current.result
    links.reverse()
    return {index for index, is_key in enumerate(links, start=1) if is_key}


def _elements(node):
    """The chain's elements in source order (a chain, or the binary form)."""
    if isinstance(node, viba_ast.ExponentChain):
        return list(node.elements)
    elements = []
    while isinstance(node, viba_ast.Exponent):
        elements.append(node.argument)
        node = node.result
    elements.append(node)
    elements.reverse()
    return elements


def _stable_tags(definition) -> set:
    """The tags of the key parameters the module's `__decl__` declares."""
    if definition is None or not _is_function(definition.body):
        return set()
    keys = _key_indexes(definition.body)
    elements = _elements(definition.body)
    tags = set()
    for index in keys:
        if index < len(elements):
            element = elements[index]
            if isinstance(element, viba_ast.Tagged):
                tags.add(element.tag.lstrip("$"))
    return tags





def _stable_name(name: str, stable_tags) -> bool:
    """`args.<tag>` from a stable tag (or the environment), and nothing else."""
    parts = name.split(".")
    if len(parts) < 2 or parts[0] != "args":
        return False
    return parts[1] in stable_tags or parts[1] == "env"


def _factors(node):
    """A product's factors in source order (a chain, or the binary form)."""
    if isinstance(node, viba_ast.Product):
        return _factors(node.left) + _factors(node.right)
    if isinstance(node, viba_ast.ProductChain):
        return list(node.elements)
    return [node]


def _member_names(node):
    """`a.b.c` -> (a's own node, ['b', 'c'])."""
    names = []
    while isinstance(node, viba_ast.MemberTaken):
        names.append(node.name)
        node = node.owner
    names.reverse()
    return node, names


def _unstable_payload(node):
    """The payload of an `unstable[...]`, or None for every other type."""
    if (isinstance(node, viba_ast.TypeApp) and node.constructor == "unstable"
            and len(node.args) == 1):
        return node.args[0]
    return None


def _is_stable_type(node) -> bool:
    return isinstance(node, viba_ast.TypeApp) and node.constructor == "stable"


def _stable_members(node) -> set:
    """The tags of the members this type marks `stable[...]`."""
    if isinstance(node, viba_ast.Tagged):
        node = node.type
    members = set()
    for factor in _factors(node):
        if isinstance(factor, viba_ast.Tagged) and _is_stable_type(factor.type):
            members.add(factor.tag.lstrip("$"))
    return members


def _name_chain(node) -> tuple:
    """The names of a name chain: `args.env.sub` -> ('args', ['env', 'sub'])."""
    names = []
    while isinstance(node, viba_ast.MemberTaken):
        names.append(node.name)
        node = node.owner
    if isinstance(node, viba_ast.TypeRef):
        names.append(node.name)
    names.reverse()
    if not names:
        return None, []
    return names[0], names[1:]


def _member_taken(node) -> tuple:
    """`owner.member` -> (owner name, member), or (None, member)."""
    if isinstance(node.owner, viba_ast.TypeRef):
        return node.owner.name, node.name
    return None, node.name


def label_of(module: CustomModuleType) -> str:
    return getattr(module, "file_path", None) or "?"


def _declaration(module: CustomModuleType):
    for node in module.module.body:
        if is_definition(node) and node.name == "__decl__":
            return node
    return None
