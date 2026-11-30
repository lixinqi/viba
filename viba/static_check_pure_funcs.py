"""viba.static_check_pure_funcs — is every function of a module a pure function?

    from viba.static_check_pure_funcs import static_check_pure_funcs

    static_check_pure_funcs(["kb"], "report")
    # Ok(None), or Err(the first part of the design that is not pure)

A function is pure when its type chain marks at least one key parameter with
`<=`: the result depends only on those. `A <- B <= C` is a pure function of C;
B may vary and the answer does not.

The check reads the design, it does not run it:

- Every definition in the module whose body is a function chain must have a key
  parameter (`<=`). A function without one may depend on every argument it is
  given, so it is not pure.
- A key belongs to the function that declares it. The module body reads its
  arguments as `args.<tag>`; only the module's own key tags and `$env` may be
  read there. `args.b` is a mistake when `b` is no key.
- `$env` is no key: it is the environment that runs the call, not a value the
  result may depend on. `<= $env Env` is a mistake; write `<- $env Env`.
- The environment is no value: `args.env` may be passed to a `$env` parameter,
  and its members may be called (`args.env.sub_env << ...`), but a member read
  as data (`args.env.viba_path`) is a mistake. Everything that can reach a key
  position is then a key parameter, a literal, or a call's answer.
- A call must reach a pure function: a definition of this module with keys, a
  definition of an imported module with keys, a module whose `__decl__` has
  keys (checked in turn), or a builtin operator. A call the source cannot
  decide — `args.f << ...`, or a head that is no name — is a mistake: nothing
  promises it pure.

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
from viba.interpret import _Runner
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

__all__ = ["static_check_pure_funcs"]

# The operators the interpreter answers itself; they read their own arguments
# only, so a pure function may call them.
_INTERPRETER_PURE = ("__get_args__", "__import__")

# The environment's tag: the parameter that runs the call, never a key.
ENVIRON_TAG = "$env"

_ENV_KEY_TEXT = ("marks $env as a key parameter: the environment runs the call, "
                 "it is no value the result may depend on (write it "
                 "`<- $env Env`)")


class PureCheckErr(Exception):
    """The first part of the design that is not a pure function, and where."""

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


def static_check_pure_funcs(viba_path, importable_module_name) -> Result:
    """Result[void]: Ok(None), or why this module holds a function that is not pure."""
    problem = _argument_problem(viba_path, importable_module_name)
    if problem is not None:
        return Err(problem)
    runner = _Runner(":".join(viba_path))
    try:
        _Checker(runner).check_module(importable_module_name)
    except PureCheckErr as mistake:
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
            raise PureCheckErr(f"cannot read the module {name!r}: {loaded.msg}",
                               *self._position(module, node))
        module_given = loaded.ok_value
        if not isinstance(module_given, CustomModuleType):
            raise PureCheckErr(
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
        except PureCheckErr as mistake:
            raise PureCheckErr(f"{label}: {mistake.message}",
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
        body_keys = _key_tags(local.get("__decl__")) | {"env"}
        for definition in definitions:
            self._reads(definition.body, body_keys, definition.name, module,
                        local, imports)

    # ---- the three questions ----

    def _function(self, definition, module) -> None:
        """Every function definition declares a key: otherwise it is no pure one."""
        if not _is_function(definition.body):
            return
        problem, node = _purity_problem(definition)
        if problem is not None:
            raise PureCheckErr(f"{definition.name} {problem}",
                               *self._position(module, node,
                                               fallback=definition.lineno))

    def _reads(self, node, keys: set, where: str, module, local, imports) -> None:
        """A body may read `$env` and its own keys, and call pure functions."""
        if node is None:
            return
        if isinstance(node, viba_ast.Partial):
            self._call(node, where, module, local, imports)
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
                    raise PureCheckErr(
                        f"the module body reads {node.name} in {where}: the "
                        f"environment only runs the call, it is no value; pass "
                        f"`args.env` itself, or call an environment member "
                        f"(`args.env.sub_env << ...`)", *self._position(module, node))
            else:
                tag = parts[1]
                if tag not in keys:
                    raise PureCheckErr(
                        f"the module body reads args.{tag} in {where}, but "
                        f"{tag} is no key parameter (mark it `<=`)",
                        *self._position(module, node))
        if isinstance(node, viba_ast.MemberTaken):
            root, tail = _name_chain(node)
            if root == "args" and tail and tail[0] not in keys:
                raise PureCheckErr(
                    f"the module body reads args.{tail[0]} in {where}, but "
                    f"{tail[0]} is no key parameter (mark it `<=`)",
                    *self._position(module, node))
        for child in viba_ast.iter_child_nodes(node):
            self._reads(child, keys, where, module, local, imports)

    def _call(self, node, where: str, module, local, imports) -> None:
        head, _arguments = call_parts(node)
        if isinstance(head, viba_ast.TypeRef):
            self._call_by_name(head.name, where, node, module, local, imports)
            return
        if isinstance(head, viba_ast.MemberTaken):
            owner, member = _member_taken(head)
            if owner is not None:
                self._call_member(owner, member, where, node, module, local, imports)
                return
        raise PureCheckErr(
            f"the call in {where} has no name a check can settle "
            f"({viba_ast.unparse_type(head)}): a pure function may call only "
            f"a pure function", *self._position(module, node))

    def _call_by_name(self, name: str, where: str, call_node, module, local,
                      imports) -> None:
        if "." in name:
            head, _, member = name.partition(".")
            if head == "args":
                if member == "env" or member.startswith("env."):
                    return                  # the environment protocol, not a design step
                raise PureCheckErr(
                    f"the call {name!r} in {where} goes through an argument: "
                    f"a pure function may call only a pure function",
                    *self._position(module, call_node))
            if head in imports:
                self._call_member(head, member, where, call_node, module, local,
                                  imports)
                return
            raise PureCheckErr(
                f"the call {name!r} in {where} is not resolved: a pure function "
                f"may call only a pure function",
                *self._position(module, call_node))
        if name in local:
            self._call_definition(local[name], name, where, module)
            return
        if name in imports:
            self._call_module(imports[name], where, call_node, module)
            return
        if name in _INTERPRETER_PURE or isinstance(BUILTIN_MODULE.lookup(name), Ok):
            return                          # the builtin vocabulary is pure
        found = module_get_type(module, name)
        if isinstance(found, Ok) and isinstance(found.ok_value, AstNodeType):
            definition = found.ok_value.ast_node
            if is_definition(definition):
                self._call_definition(definition, name, where,
                                      found.ok_value.container_module)
                return
        raise PureCheckErr(
            f"the call {name!r} in {where} is not resolved: a pure function "
            f"may call only a pure function", *self._position(module, call_node))

    def _call_member(self, owner: str, member: str, where: str, call_node,
                     module, local, imports) -> None:
        if owner not in imports:
            raise PureCheckErr(
                f"the call {owner}.{member} in {where} is no member of an "
                f"imported module: a pure function may call only a pure function",
                *self._position(module, call_node))
        called = self._load(imports[owner], getattr(module, "file_path", None),
                            module, call_node)
        definition = next((node for node in called.module.body
                           if is_definition(node) and node.name == member), None)
        if definition is None:
            raise PureCheckErr(
                f"the module {imports[owner]!r} has no {member}: a pure function "
                f"may call only a pure function", *self._position(module, call_node))
        self._call_definition(definition, f"{owner}.{member}", where, called)
        # Only the member being called is checked: the rest of that module is
        # no part of this call (a module called whole is another question).

    def _call_definition(self, definition, name: str, where: str, container) -> None:
        if not _is_function(definition.body):
            raise PureCheckErr(
                f"{name} called in {where} is no function: a pure function may "
                f"call only a pure function",
                *self._position(container, definition))
        problem, node = _purity_problem(definition)
        if problem is not None:
            raise PureCheckErr(
                f"{name} called in {where} {problem}",
                *self._position(container, node, fallback=definition.lineno))

    def _call_module(self, name: str, where: str, call_node, module) -> None:
        called = self._load(name, getattr(module, "file_path", None), module, call_node)
        declaration = _declaration(called)
        if declaration is None or not _key_indexes(declaration.body):
            raise PureCheckErr(
                f"the module {name!r} called in {where} is no pure function "
                f"module: its __decl__ has no key parameter",
                *self._position(called, declaration))
        self._module(called)


# ----------------------------------------------------------------------
# Readings of a definition's chain
# ----------------------------------------------------------------------


def _is_function(node) -> bool:
    return isinstance(node, (viba_ast.Exponent, viba_ast.ExponentChain))


def _purity_problem(definition):
    """(why this function is no pure one, the node to blame), or (None, None)."""
    problem = _env_key_problem(definition.body)
    if problem is not None:
        return _ENV_KEY_TEXT, problem
    if not _key_indexes(definition.body):
        return "is no pure function: no parameter is marked with `<=`", definition
    return None, None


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
    """The chain's elements in source order (the binary form included)."""
    elements = []
    while isinstance(node, viba_ast.Exponent):
        elements.append(node.argument)
        node = node.result
    elements.append(node)
    elements.reverse()
    return elements


def _key_tags(definition) -> set:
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
