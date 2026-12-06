"""viba.interpret — run a viba module.

A module is a file, and a file is also a function: `__decl__` is that function
(the environment among its parameters), and its output is `__impl__`. Type
inference takes the same file as a type (viba.is_sub_type); computation runs it
(here). A file that wants to be runnable defines `__impl__`; a file that does not
is design only. Inside the module, `args = __get_args__ << __decl__` is what the
call handed over — `args.env` above all.

    from viba.interpret import interpret

    interpret("add_demo.viba", environ)   # -> one VObject: $ok ..., or $err ...

What it answers is the declared `InterpretResult`, as one node of viba data:
`$ok` carries the `__impl__` that came out, `$err` why the run stopped. The
declaration is `viba/interpret_result.viba`, and the answer is judged against it
by `is_interpret_result` (`viba.is_sub_type`). A step that does not answer stops
the run: `$underlying_viba_op_err UnderlyingOpErr` carries the step (its module
path and its function name), the call as the source has it (the environment left
out) and one message that opens with why: `no implementation`, `get_func raised`,
`raised`, or `no leaf`; `$not_implemented_err` is the same payload when nothing
implements that step; `$viba_program_err` is for a program or an environment that
cannot run at all.

A host that has no implementation for a step says so by answering that failure
data — `not_implemented()` — where it would have raised it; what a host answers is
data, and a stop is data. The run fills in the step and the call it knows.

The interpreter is coupled to no function at all: viba ships with no library
functions, and every implementation comes from the environment's compute
side (`EnvironmentCompute.get_func(module_path, func_name)`), which the
caller gives or generates. Whatever that function is, it takes the
environment — every executable function depends on it — and a module's
sub-environment holds the parent's compute, so a chain of modules shares one
implementation source.

The host side, spelled out:

    EnvironmentStorage(cur_storage_path, sub_storage=None, store_root_dir=None)
        where a module's files, sub-modules and snapshots live; `sub(name)`
        hands out a child, made on demand, whose path is `<cur>/<name>`.

    EnvironmentCompute(get_func)
        the implementations: `get_func(module_path, func_name)` returns a
        callable, `None` when that module has no such function, or the
        `not_implemented()` data to say the same thing in its own words. The
        module is the one the step is declared in, as it was imported, and the
        name is the name the step has there, so the host can tell one module's
        `add` from another's.

    Environment(storage, compute, viba_path=None)
        the three together, and `sub_env(name)` / `tmp_env()` for a child —
        which keeps the parent's compute and its module search path.

A host function is called with the arguments already evaluated, in the order
the source has them: a piece of viba data arrives as a `viba.reflect.VObject`,
anything else as itself (the environment among them). It answers with a
`VObject`, or with a plain Python value, which lands as a leaf.

A result has to be replayable, and a host function that is not stable — it
takes its answer from a clock, a random number, a service — is where that is
decided: it takes the snapshot of its answer (`put_snapshot`, or `replayed`
which does both sides), and the next run of the same call finds it and plays
it again (`get_snapshot`). The snapshots live in the environment's storage
(`EnvironmentStorage.store_root_dir`), under the path the call runs at, and
they are serialized viba data, so what was stored can be taken back and checked.
"""

import contextvars
import copy
import hashlib
import inspect
import os
import tempfile
import uuid
from pathlib import Path
from typing import Optional, Union

from viba import serialize, viba_ast
from viba.partial import (file_environment_result_problem, parameters_of,
                          product_elements, names_the_environment)
from viba.reflect import (LITERAL_CTORS, VObject, VibaFunction, VibaReflectError,
                         language_config,
                          access as reflect_access, by_tag)
from viba.pattern import (GENERIC_FILE, GenericModuleType,
                          decide, file_pattern_problem, load_generic,
                          reduce_application, tagged_type_of)
from viba.type import (
    Err,
                       PartialError,
                       ERR_TAG, FAILURE_TAG, NOT_IMPLEMENTED_TAG, OK_TAG,
                       PROGRAM_ERR_TAG,
                       REASON_GET_FUNC_RAISED,
                       REASON_NO_IMPLEMENTATION, REASON_NO_LEAF, REASON_RAISED, AstNodeType,
                       EnvironmentApiInvalidArgumentErr, Frame, InterpretError,
                       Stack, VibaProgramErr, UnderlyingOpErr, ModuleType, Ok, Result,
                       BUILTIN_CONCEPT_DIR, BUILTIN_DIR,
                       BUILTIN_MODULE, CustomModuleType, ENVIRONMENT_API_TAG,
                       NilType, NeverType,
                       builtin_directory_name, takes_a_product as _takes_a_product,
                       custom_module, module_get_type)
from viba.viba_ast.tagged import (FIRST_CASE_INDEX_TAG, GET_ATTR_TAG,
                                  GET_ITEM_TAG, IN_TAG,
                                  INTERPRETER_MEMBER_TAGS, KEYS_TAG, LEN_TAG,
                                  TAGGED_NAME, interpreter_member_chain,
                                  symbol_of, symbol_problem, tag_of,
                                  tagged_node)
from viba.viba_type_descriptor import (SUM, TUPLE, VibaChainDescriptor,
                                        VibaTypeDescriptor, descriptor_of,
                                        descriptor_of_tagged,
                                        descriptor_of_values, empty_pool)
from viba.value import Data, Function, HostValue, Module, Step, Value
from viba.wiki import markdown

# A scalar a host answers belongs to no file: its leaf gets an empty module.
# Parsed once, not once per answer.
_NO_MODULE = custom_module("")

TMP_PREFIX = "tmp_"
RET_NAME = "__impl__"
DEF_NAME = "__decl__"
GET_ARGS_NAME = "__get_args__"
IS_SUB_TYPE_VALUE_NAME = "__is_sub_type_value__"
ENVIRON_TAG = "$env"
ENVIRON_TYPE = "Environment"

# A call whose name travels as data: the interpreter answers the name, so a
# call in the source can be taken anywhere without a module knowing it
# (viba/exec/viba-interpreter.md, the section on `__dyn_call__`).
DYN_CALL_NAME = "__dyn_call__"

# The module a name stands for, taken while the run is going: the interpreter
# answers this name too, and what it gives is the module (the section on
# `__import__` in viba/exec/viba-interpreter.md).
IMPORT_NAME = "__import__"

# What a module given as text is compiled as: `exec` has no file to name in a
# parse error, and this is the label it names instead.
CODE_LABEL = "<viba_code>"

ENV_TYPE = "Env"

# Where a snapshot goes when the storage did not name a store root, and what
# the definition in a snapshot file is called.
DEFAULT_STORE_ROOT = os.path.join(tempfile.gettempdir(), "viba-store")
SNAPSHOT_NAME = "value"
SNAPSHOT_SUFFIX = ".viba"


# ----------------------------------------------------------------------
# The host side of an environment
# ----------------------------------------------------------------------


class EnvironmentStorage:
    """Where a module's files, sub-modules and snapshots live."""

    __slots__ = ("cur_storage_path", "sub_storage", "store_root_dir", "parent")

    def __init__(self, cur_storage_path: str, sub_storage: Optional[dict] = None,
                 store_root_dir: Optional[str] = None,
                 parent: Optional["EnvironmentStorage"] = None):
        self.cur_storage_path = cur_storage_path
        self.sub_storage = dict(sub_storage or {})
        self.store_root_dir = store_root_dir or DEFAULT_STORE_ROOT
        # The storage this one was made from: the directory its own name sits in.
        # `sub` fills it, and a storage the host made by hand has none. This is
        # the data path's own way up, and it is the one a press uses to put the
        # name it makes beside the path it presses — the chain of environments
        # (`get_parent`) is the chain of calls, and a press is no call
        # (viba/exec/viba-interpreter.md, "链上的成员").
        self.parent = parent

    def sub(self, name: str) -> "EnvironmentStorage":
        """The child storage for `name`: `<cur>/<name>`, made on demand."""
        if name not in self.sub_storage:
            path = f"{self.cur_storage_path}/{name}" if self.cur_storage_path else name
            self.sub_storage[name] = EnvironmentStorage(path, None,
                                                       self.store_root_dir, parent=self)
        return self.sub_storage[name]

    def tmp(self) -> "EnvironmentStorage":
        """A child under a name nobody chose, fresh on every call — the way a
        temporary file is. Two module calls then cannot land on one path."""
        while True:
            name = TMP_PREFIX + uuid.uuid4().hex[:12]
            if name not in self.sub_storage:
                return self.sub(name)

    # ---- the store: text under the store root ----

    def get_text(self, file_path: str) -> Optional[str]:
        """The text stored at `file_path`, or None when nothing is there.

        `file_path` is taken under `store_root_dir`, so a snapshot from an
        earlier run (or another process) is found again.
        """
        try:
            return self._store_path(file_path).read_text()
        except FileNotFoundError:
            return None

    def put_text(self, file_path: str, content: str) -> None:
        """Store `content` at `file_path`, making the directories on the way.

        The text lands whole or not at all: it is stored beside the path and then
        renamed onto it. Another process may be taking text from the same path at that
        moment, and half a snapshot is no snapshot.
        """
        path = self._store_path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, staging = tempfile.mkstemp(dir=str(path.parent),
                                           prefix=path.name + ".", suffix=".partial")
        try:
            with os.fdopen(handle, "w") as stream:
                stream.write(content)
            os.replace(staging, path)
        except BaseException:
            os.unlink(staging)
            raise

    def _store_path(self, file_path: str, root_dir: Optional[str] = None) -> Path:
        """`file_path` taken under the store root (or another root of the same
        kind): the parts are taken as the source has them, so a path never escapes it."""
        relative = Path(*[part for part in str(file_path).split("/") if part])
        return Path(root_dir or self.store_root_dir) / relative


class EnvironmentCompute:
    """The implementations: `get_func(module_path, func_name) -> callable|None`."""

    __slots__ = ("get_func",)

    def __init__(self, get_func):
        self.get_func = get_func


class Environment:
    """Storage, compute and the module search path, and the children under it."""

    __slots__ = ("storage", "compute", "viba_path", "sub_env", "tmp_env",
                 "get_root", "get_parent", "get_relative_path",
                 "find_by_relative_path",
                 "compress_env_path", "try_compact",
                 "make_referenced_env", "record_reenact_call",
                 "reenact_reference", "store_reenact_reference",
                 "reenact_calls",
                 "uncompress_relative_path", "parent")

    def __init__(self, storage: EnvironmentStorage, compute: EnvironmentCompute,
                 viba_path=None, parent: Optional["Environment"] = None,
                 uncompress_relative_path: Optional[str] = None):
        self.storage = storage
        self.compute = compute
        # The environment this one was made from, when it was made by `sub_env`
        # or `tmp_env`: the chain it belongs to, which is what `get_parent`,
        # `get_root`, `get_relative_path` and `find_by_relative_path` walk
        # (viba/exec/viba-interpreter.md).
        self.parent = parent
        # Where modules are looked up, like PYTHONPATH: a string of directories,
        # or one path. A module runs under the environment it was handed, so its
        # own imports are looked up where that environment says — which is how a
        # sub-environment keeps the parent's search path along with its compute.
        self.viba_path = viba_path
        # The path a compressed one stands for: `compress_env_path` puts
        # the path it compressed here, and every other environment answers `nil`
        # (the member is a value, not a function: `args.env.uncompress_relative_path`).
        self.uncompress_relative_path = uncompress_relative_path
        # The members a design hangs off the environment are plain functions of
        # the environment itself: nothing is bound to the one they were taken
        # from, so `args.env.sub_env << args.env << "child"` and
        # `$sub_env << args.env << "child"` are the same call (viba/exec/viba-interpreter.md).
        # `find_by_relative_path` is the exception: with `nil` for its root it
        # searches from the environment it was taken off, so each holds its own.
        self.sub_env = sub_env
        self.tmp_env = tmp_env
        self.get_root = get_root
        self.get_parent = get_parent
        self.get_relative_path = get_relative_path
        self.find_by_relative_path = (
            lambda relative_path, root:
            find_by_relative_path(
                _the_relative_path(relative_path),
                _an_environment_or_nil(root, "find_by_relative_path") or self))
        self.compress_env_path = compress_env_path
        # `try_compact` compacts the run it is called in, so the member is a plain
        # function of the environment and the limit, and the run is taken from
        # `_CURRENT_RUN` (the section on the work list below).
        self.try_compact = try_compact
        # Recording and replay (viba/exec/viba-reenact.md): the environment a call
        # was recorded under, and the steps that read it back. The members
        # that carry a reference store are functions of the environment like the
        # others: what they write and read lives under its storage.
        self.make_referenced_env = make_referenced_env
        self.record_reenact_call = record_reenact_call
        self.reenact_reference = reenact_reference
        self.store_reenact_reference = store_reenact_reference
        self.reenact_calls = reenact_calls


def sub_env(environ: "Environment", name) -> "Environment":
    """A child environment: its own storage, the parent's compute.

    `name` is what the viba side gave: a viba data node lands as the leaf it
    carries, so `args.env.sub_env << args.env << "add_demo"` names the module. The
    same name is the same child, handed back again.

    A name may also be given as the pieces the source has it in, so that a data
    path can be read back against the code (`_the_storage_name`):
    `$sub_env << args.env << ("step0" * step0_name * Step0)` is the child named
    `step0/a/add` — where the step stands, the tag it carries and the function
    the call in it names.
    """
    return _child_environment(
        environ, environ.storage.sub(_the_storage_name(name)))


def _the_storage_name(name) -> str:
    """The name a child environment is made under, as the design gives it.

    A name is a string, or the pieces the source has it in joined by `/`, so
    that a data path can be read back against the code:

        $sub_env << args.env << ("step0" * step0_name * Step0)
        # `step0/a/add` — where the step stands, the tag it carries, and the
        # function the call in it names.

    A piece is a string (the name itself), a name (the name it spells), or a
    call (the function that call names). A piece that names no such thing
    contributes nothing: a leaf, a variable reference, `void`.

    One leaf, given as the name itself, is that leaf — a host value with no
    source behind it lands there too (`sub_env(environ, 7)` is the child `7`).
    A name that comes to nothing at all is no name to put on a storage, and says so.
    """
    if isinstance(name, VObject):
        name = name.data
    if not isinstance(name, viba_ast.AST):
        return str(name)
    if isinstance(name, viba_ast.Constant):
        value = name.value
        return value if isinstance(value, str) else viba_ast.unparse_type(name)
    text = _a_name_piece(name)
    if not text:
        raise RuntimeError(
            f"a storage name is a string or pieces of the source that name "
            f"something, and this names nothing: {_one_line(name)}")
    return text


def _a_name_piece(name) -> str:
    """One piece of a storage name, or `""` for a piece that names nothing."""
    if isinstance(name, VObject):
        name = name.data
    if isinstance(name, str):
        return name
    if isinstance(name, viba_ast.Constant):
        value = name.value
        return value if isinstance(value, str) else ""
    if isinstance(name, viba_ast.TypeRef):
        return name.name
    if isinstance(name, viba_ast.Member):
        return _a_tag_text(name.tag)
    if isinstance(name, viba_ast.MemberTaken):
        return viba_ast.source_path(name) or ""
    if isinstance(name, viba_ast.Partial):
        # A call names the function it is of: the chain head, whatever the
        # arguments are.
        head = name.function
        while isinstance(head, viba_ast.Partial):
            head = head.function
        return _a_name_piece(head)
    if isinstance(name, (viba_ast.Product, viba_ast.ProductChain)):
        return "/".join(one for one
                        in (_a_name_piece(piece) for piece in product_elements(name))
                        if one)
    return ""


def _a_tag_text(tag: str) -> str:
    """A tag the source spells (`$a`) as its name (`a`)."""
    return tag[1:] if tag.startswith("$") else tag


def tmp_env(environ: "Environment") -> "Environment":
    """A child environment under a name of its own, fresh every time: no name to
    pick, and no two calls share a storage path."""
    return _child_environment(environ, environ.storage.tmp())


class ReferencedEnvironment(Environment):
    """The replay side of a run: an environment that also points at the recording.

    `reference_store_root_dir` is the store the recording wrote. Only the members
    that read a reference (`reenact_reference`, `reenact_calls`) look there; every
    other read and write stays in this environment's own storage, so the
    recording's store is never written and the replay's own store holds what this
    run computed (viba/exec/viba-reenact.md).
    """

    __slots__ = ("reference_store_root_dir",)

    def __init__(self, storage: EnvironmentStorage, compute: EnvironmentCompute,
                 viba_path=None, parent: Optional["Environment"] = None,
                 uncompress_relative_path: Optional[str] = None,
                 reference_store_root_dir: Optional[str] = None):
        super().__init__(storage, compute, viba_path, parent,
                         uncompress_relative_path)
        self.reference_store_root_dir = reference_store_root_dir


def _child_environment(environ: "Environment", storage: EnvironmentStorage) -> "Environment":
    """The child of `environ` at `storage`: a referenced environment stays one."""
    if isinstance(environ, ReferencedEnvironment):
        return ReferencedEnvironment(storage, environ.compute, environ.viba_path,
                                     parent=environ,
                                     reference_store_root_dir=environ.reference_store_root_dir)
    return Environment(storage, environ.compute, environ.viba_path, parent=environ)


def make_referenced_env(environ, reference_store_root_dir) -> "ReferencedEnvironment":
    """The same environment, with the store a previous recording wrote as its reference.

    The data path and the storage are the given environment's own: the replay has
    to run where the recording ran for a reference to be found (`reenact_reference`
    looks under the same path, in the store named here).
    """
    env = _an_environment(environ, "make_referenced_env")
    root = _text_of(reference_store_root_dir, "make_referenced_env")
    return ReferencedEnvironment(env.storage, env.compute, env.viba_path,
                                 parent=env.parent,
                                 reference_store_root_dir=root)


def _an_environment(value, name: str) -> "Environment":
    """The value as the environment it has to be, or a stop naming the member."""
    if not isinstance(value, Environment):
        raise RuntimeError(f"{name} takes an Environment, not {type(value).__name__}")
    return value


def _an_environment_or_nil(value, name: str) -> Optional["Environment"]:
    """The value as the environment it is, or None where the design gave `nil`.

    A `nil` in the source reaches a host member as the viba data it is, so it is the
    node that says so; anything else has to be an environment.
    """
    if isinstance(value, VObject):
        if isinstance(value.data, viba_ast.Nil):
            return None
        raise RuntimeError(f"{name} takes an Environment or nil, not a value in the source")
    if value is None:
        return None
    return _an_environment(value, name)


def get_root(current) -> Optional["Environment"]:
    """The root of the chain this environment belongs to: its last ancestor.

    Every child knows the parent it was made from (`sub_env`, `tmp_env`), so the
    root is the ancestor that has none. An environment the host made by hand is
    its own root. `nil` in, `nil` out: no environment, no root to find.
    """
    current = _an_environment_or_nil(current, "get_root")
    while current is not None and current.parent is not None:
        current = current.parent
    return current


def get_parent(environ) -> Optional["Environment"]:
    """The environment this one was made from, or None (`nil`) for a chain's root.

    The chain is the one `sub_env` and `tmp_env` make: one environment each time a
    call is handed one of its own. Compressing a data path
    (`compress_env_path`) does not take a link out of it, so this is
    also the chain of calls the interpreter is inside (viba/exec/viba-interpreter.md).
    """
    return _an_environment(environ, "get_parent").parent


def env_chain_length(environ) -> int:
    """How many environments the chain from this one up to its root has.

    One for the environment itself, and one more for each `get_parent` step. The
    interpreter holds its own stack to this length: past
    `$env_chain_length_limit` it turns the calls running now into its work list
    (`try_compact`).
    """
    current = _an_environment(environ, "env_chain_length")
    length = 0
    while current is not None:
        length += 1
        current = current.parent
    return length


def _env_chain_limit(limit) -> int:
    """The chain length limit `try_compact` was given, as an int.

    It is viba data in the source, so a `VObject` arrives here, and the leaf it
    carries has to be a whole number. `true` is no int (`_address_of` takes the
    same two apart), `nil` is none, and a piece with no leaf is none.
    """
    source = limit.data if isinstance(limit, VObject) else limit
    if (isinstance(source, viba_ast.Constant)
            and isinstance(source.value, int) and not isinstance(source.value, bool)):
        return source.value
    if isinstance(source, int) and not isinstance(source, bool):
        return source
    said = _one_line(source) if isinstance(source, viba_ast.AST) else repr(source)
    raise RuntimeError(f"try_compact takes the chain length limit as an int, not {said}")


def get_relative_path(current, root) -> str:
    """`current`'s storage path seen from `root` down: `""` for the root itself.

    This is that path with the root's prefix taken off: `root/a/b` seen from
    `root/a` is `"b"`. A `nil` in the source for the root means the chain's own root,
    and a root that is no ancestor of `current` — the prefix is not there — is a
    program error.
    """
    current = _an_environment(current, "get_relative_path")
    root = _an_environment_or_nil(root, "get_relative_path") or get_root(current)
    here, base = _storage_path(current), _storage_path(root)
    if here == base:
        return ""
    prefix = f"{base}/" if base else ""
    if not here.startswith(prefix):
        raise RuntimeError(f"{here or '<no path>'} is no child of {base or '<no path>'}")
    return here[len(prefix):]


def _the_relative_path(relative_path) -> str:
    """The relative path as the string it is, or a stop saying how to give it.

    It is taken first, before the root: `$find_by_relative_path << args.env << "a/b"`
    puts the environment where the path goes, and saying so is more use than
    reporting the string as a bad root.
    """
    text = relative_path.value if isinstance(relative_path, VObject) else relative_path
    if not isinstance(text, str):
        raise RuntimeError(
            f"find_by_relative_path takes a relative path, not {type(text).__name__}: "
            f"give it as args.env.find_by_relative_path << \"a/b\"")
    return text


def find_by_relative_path(relative_path, root) -> "Environment":
    """The environment `root` reaches by that relative path.

    The path is what `get_relative_path` answers: `""` is the root itself, `a/b`
    is `b` under `a`, and every segment names one child (`.`, `..` name none).
    A root is required here: a relative path has to be taken from somewhere, and
    the member hung on an environment passes itself in where the design gave
    `nil` for it.

    What comes back is **one** environment: the segments name the data path it
    stands for, and they are no calls. The chain of environments is the chain of
    calls (`sub_env`, `tmp_env`, `compress_env_path`) alone, so
    `get_parent` of the answer is the environment the path was walked from,
    however many segments the path has — a path of thirty segments gives one
    link, and `get_relative_path` still names all thirty, because that one goes
    by the data path (viba/exec/viba-interpreter.md, "链上的成员").
    """
    text = _the_relative_path(relative_path)
    base = _an_environment(root, "find_by_relative_path")
    storage = base.storage
    for part in [one for one in text.split("/") if one]:
        if part in (".", ".."):
            raise RuntimeError(f"{text!r} is no relative path: it has a {part!r} segment")
        storage = storage.sub(part)
    if storage is base.storage:
        return base                    # the empty path is that environment itself
    return Environment(storage, base.compute, base.viba_path, parent=base)


def compress_env_path(sup, sub) -> "Environment":
    """The storage path `sub` stands for, compressed into a sibling of `sup`.

    `sup`'s storage path has to be a prefix of `sub`'s, at a name boundary: `sub`
    is under `sup` (`<sup>/…`) or it is a path already pressed from `sup`
    (`<sup>_…`, which is what this function makes). `sub`'s own storage path is
    hashed with SHA-1 and appended to `sup`'s own path as one name,
    `<sup's path>_<40 hex digits>`, so a recursion built this way keeps the same
    path length however deep it goes. The path that was compressed goes
    into the answer's `uncompress_relative_path`, which is how a tool takes the
    original back.

    Only the data path is compressed, and the press goes by the data path: the
    answer's storage hangs in the directory `sup`'s own name sits in
    (`sup.storage.parent`, the path's own way up), and its chain of environments
    is not shortened — its parent is `sub`, the layer it stands for. A press is
    no call, so it takes no link out of the chain of calls (`get_parent`), and it
    looks at no link either.

    The same `sup` and `sub` answer the same path and the same environment; a
    `sup` whose own name sits in no directory (a chain's root) has nowhere to put
    a sibling, which is a stop.
    """
    sup = _an_environment(sup, "compress_env_path")
    sub = _an_environment(sub, "compress_env_path")
    above, under = _storage_path(sup), _storage_path(sub)
    if not under.startswith(f"{above}_") and not under.startswith(f"{above}/"):
        raise RuntimeError(f"{under or '<no path>'} does not begin with "
                           f"{above or '<no path>'}: compress_env_path "
                           f"compresses a path under the sup it is taken from")
    beside = sup.storage.parent
    if beside is None:
        raise RuntimeError(f"{above or '<no path>'} is the root: there is no "
                           f"directory beside it to put the path in")
    digest = hashlib.sha1(under.encode()).hexdigest()
    made = Environment(beside.sub(f"{above.rsplit('/', 1)[-1]}_{digest}"),
                       sup.compute, sup.viba_path, parent=sub)
    made.uncompress_relative_path = under
    return made


# ----------------------------------------------------------------------
# The work list: the calls running now, as calls that can be made again
# ----------------------------------------------------------------------


class _Compact(BaseException):
    """Stop here: the calls running now have to be made from the work list.

    `try_compact` raises this where the chain of environments got too long. It is
    no failure of the program and no failure of a step, so it is no `Exception`:
    a host function and a member of the environment turn every `Exception` into a
    stop of their own (`_Pending._call_host`, `_HostFunction._call`), and this one
    has to reach the run's own call, which is where the work list is worked off
    (`_driven`). What it carries is `cur_stack`: the calls running now, outermost
    first, each with the data path it runs at (`resumable_stack`).
    """

    __slots__ = ("tasks", "environ")

    def __init__(self, tasks: list, environ: "Environment"):
        super().__init__("the chain of environments got too long")
        self.tasks = tasks                 # `_ResumableCall`s, outermost first
        self.environ = environ             # where the chain got too long


class _ResumableCall:
    """One module call of a run, in the form that can make it again.

    What the work list holds is the pair `(current_env_path, call)`: the data path
    the call runs at, and the call itself. The call is kept live — the arguments
    it received, the module, the bindings — rather than serialized, because the
    work list never outlives the run that made it (`viba/resumable.viba`).
    """

    __slots__ = ("runner", "module", "environ", "name", "file", "args", "members",
                 "bindings", "passes_environ", "give_environ", "at")

    def __init__(self, runner: "_Runner", module, environ: "Environment", name: str,
                 file, args, members, bindings, passes_environ: bool,
                 give_environ: bool, at: int):
        self.runner = runner
        self.module = module
        self.environ = environ
        self.name = name
        self.file = file
        self.args = args                   # the product this call received
        self.members = members             # the members it received, environment among them
        self.bindings = bindings
        self.passes_environ = passes_environ
        self.give_environ = give_environ
        self.at = at

    @property
    def current_env_path(self) -> str:
        """The data path this call runs at."""
        return _storage_path(self.environ)

    def restored(self, root: "Environment") -> "Environment":
        """The environment this call runs at, taken back from that data path.

        What comes back stands for the same path with the same storage, and its
        chain is only as long as the path is deep — a pressed path is a few names
        (`compress_env_path`), so a call taken off the work list
        starts with a short chain again and the recursion inside it goes on until
        the chain is too long once more. That is what makes room: the same work,
        the same data paths, on a stack that is short.

        `root` is the chain root the run started from. An environment that is not
        under it — a step of the host handed a chain of its own — is taken back
        from its own root instead.
        """
        try:
            relative = get_relative_path(self.environ, root)
        except RuntimeError:
            root = get_root(self.environ)
            relative = get_relative_path(self.environ, root)
        return find_by_relative_path(relative, root)

    def run(self, environ: "Environment") -> "Result":
        """Make the call at `environ`, at the Python depth the caller is at.

        `environ` is the environment the call's data path stands for, taken back
        from the chain root (`restored`); it is put where the call received its
        environment, so `args.env` is that environment and not the deep one. The
        chain is short now, and what the call answers stays where it was: the same
        storage paths, so every call already answered is found and skipped
        (`_Runner.done`).

        `driving` says a work list is working this call off: it does not start a
        work list of its own, it hands its own chain back the same way (`_driven`).
        """
        members = [(tag, _Host(environ) if _is_environ_value(value) else value)
                   for tag, value in self.members]
        return _run_module(self.runner, self.module, environ, self.name,
                           self.file, args=self.args, members=members,
                           bindings=self.bindings,
                           passes_environ=self.passes_environ,
                           give_environ=self.give_environ, at=self.at,
                           driving=True)


def resumable_stack(runner: "_Runner", environ: "Environment") -> list:
    """The calls running now, outermost first, as `_ResumableCall`s.

    The chain of environments is the stack the interpreter is inside (`get_parent`),
    so every level of it a module call runs at gives one task: the data path there
    (`current_env_path`) and the call running at it. A call running at an
    environment that is not on this chain — a caller may hand a call an environment
    of its own — keeps the place it was entered in, and the run's own call comes
    first either way.
    """
    at_env = {id(record.environ): record for record in runner.running_calls}
    on_the_chain = []
    current = environ
    while current is not None:
        record = at_env.pop(id(current), None)
        if record is not None:
            on_the_chain.append(record)
        current = current.parent
    on_the_chain.reverse()
    elsewhere = [record for record in runner.running_calls
                 if id(record.environ) in at_env]
    return elsewhere + on_the_chain


# The run the interpreter is in. `try_compact` is a member of the environment
# (`viba/builtin.viba`) and what it compacts is the work list of the run it is
# called in, so the run is taken from here: one at a time, and a run started
# inside a host function of another one (`interpret` in a step) has its own.
_CURRENT_RUN = contextvars.ContextVar("viba_run", default=None)


def try_compact(environ, env_chain_length_limit):
    """Compact the run where the chain of environments is longer than the limit,
    and answer the environment it was given.

    The chain is `get_parent`'s (`env_chain_length`), and it is the stack the
    interpreter is inside: one link per call a module call was handed one of its
    own. Past the limit, the calls running now are not made on this stack any
    more — `_Compact` carries them out (`cur_stack`) and the run's own call makes
    them from the work list instead, one at a time, so the Python stack stops
    growing with the recursion. A call that is already answered is not made again:
    its answer is kept under the data path it runs at (`_Runner.done`), and that is
    what makes replaying a call cheap.

    What it compacts is the chain the interpreter is inside, so the environment it
    is given has to be one of the calls running now: an environment the
    interpreter is not inside (a lookup's answer, one an older call was handed, a
    child that no call was made at) names a chain that is not on the system stack
    at all, and asking about it compacts nothing — the environment comes straight
    back.

    What it answers is the environment it was given, so a file can name it and use
    that name where the environment would have gone:

        env = $try_compact << args.env << 32

    That is also how the call is put in order: the name is computed when the piece
    that uses it is, so the compaction point comes before whatever runs at `env`
    (`viba/y_helper.viba` does exactly that, once per layer of a `Y` recursion).
    Below the limit nothing else happens, and a call that stays inside the limit is
    answered with or without a run. A host that calls this member past the limit
    outside a run gets a `RuntimeError` naming that, which is the environment api's
    own refusal.
    """
    current = _an_environment(environ, "try_compact")
    limit = _env_chain_limit(env_chain_length_limit)
    runner = _CURRENT_RUN.get()
    # `compacted_chain_length` is the chain length the window the interpreter is
    # in started from (`_driven` sets it when a call that a compaction put back is
    # made again). A chain that was long once stays long, so the calls put back
    # get `limit` links to grow in again from where the replay starts, and a data
    # path that cannot be pressed shorter does not hand the same calls back
    # forever.
    floor = runner.compacted_chain_length if runner is not None else 0
    if env_chain_length(current) <= max(limit, floor):
        return current
    if runner is None:
        raise RuntimeError(
            "try_compact compacts the run it is called in, and no run is here")
    if not _is_running_there(runner, current):
        # The chain is long, but the interpreter is not inside it: what is on the
        # system stack is another chain, and a compaction would hand back the very
        # calls that are running — the same call, made again, would ask again.
        return current
    raise _Compact(resumable_stack(runner, current), current)


def _is_running_there(runner: "_Runner", environ: "Environment") -> bool:
    """Whether a call running now is running at this environment.

    The chain of environments is the chain of calls, so this is what says the
    interpreter is inside the chain `environ` belongs to. Identity, not the data
    path: an environment taken back from a path stands for the same path and is
    another place on the stack.
    """
    return any(record.environ is environ for record in runner.running_calls)


# ----------------------------------------------------------------------
# Snapshots: what makes a run replayable
# ----------------------------------------------------------------------


def snapshot_path(environ: Environment, name: str = SNAPSHOT_NAME) -> str:
    """Where this call's snapshot lives: `<cur_storage_path>/<name>.viba`,
    taken under the storage's `store_root_dir`."""
    path = _storage(environ).cur_storage_path
    return "/".join(part for part in (path, name + SNAPSHOT_SUFFIX) if part)


def get_snapshot(environ: Environment, name: str = SNAPSHOT_NAME):
    """The value stored for this call, or None when nothing is stored yet.

    A snapshot is serialized viba data: it is parsed and rooted again, so it
    comes back as the viba data it was. What cannot be taken raises — a host
    function's exception is the `VibaProgramErr` the caller sees.
    """
    text = _storage(environ).get_text(snapshot_path(environ, name))
    if text is None:
        return None
    return _snapshot_of(text)


def get_snapshot_from(environ: Environment, name: str, root: str):
    """The snapshot `name` stored under `root`, at this environment's data path.

    The recording's store is read without being written: a replay reads the
    reference it needs out of it, at the path this call runs at now
    (viba/exec/viba-reenact.md).
    """
    text = EnvironmentStorage(_storage(environ).cur_storage_path, None, root).get_text(
        snapshot_path(environ, name))
    if text is None:
        return None
    return _snapshot_of(text)


def _snapshot_of(text: str) -> VObject:
    module = custom_module(text)
    stored = _definition(module, SNAPSHOT_NAME)
    if stored is None:
        raise RuntimeError(f"the snapshot has no {SNAPSHOT_NAME}: {text!r}")
    node = stored.body
    return VObject(reflect_access, descriptor_of(AstNodeType(node, module)), node)


def put_snapshot(environ: Environment, value, name: str = SNAPSHOT_NAME) -> None:
    """Store `value` as this call's snapshot: serialized viba data, so it can
    be taken back and played again."""
    source = serialize.serialize(SNAPSHOT_NAME, viba_data(value))
    if isinstance(source, Err):
        raise RuntimeError(f"cannot snapshot this value: {source.msg}")
    _storage(environ).put_text(snapshot_path(environ, name), source.ok_value)


def replayed(environ: Environment, compute, name: str = SNAPSHOT_NAME):
    """The snapshot of this call, or `compute()` — and then the snapshot.

    A host function that is not stable answers through this, so running the same
    call again answers the value of the first run: the call is idempotent.
    """
    stored = get_snapshot(environ, name)
    if stored is not None:
        return stored
    value = compute()
    put_snapshot(environ, value, name)
    return value


def _storage(environ: Environment) -> EnvironmentStorage:
    storage = getattr(environ, "storage", None)
    if storage is None:
        raise RuntimeError("this environment has no storage to keep a snapshot in")
    return storage


# ----------------------------------------------------------------------
# Recording and replay (viba/exec/viba-reenact.md)
# ----------------------------------------------------------------------


def _text_of(value, name: str) -> str:
    """A str a member was given: a viba leaf, or the host's own string."""
    if isinstance(value, VObject):
        value = value.data
    if isinstance(value, viba_ast.Constant) and isinstance(value.value, str):
        return value.value
    if isinstance(value, str):
        return value
    raise RuntimeError(f"{name} takes a str, not {type(value).__name__}")


def _join_store_path(base: str, rest: str) -> str:
    """A store path under a data path: `root/reenact/<tag>/count.viba`."""
    return "/".join(part for part in (base, rest) if part)


def _stored_count(storage: EnvironmentStorage, path: str) -> int:
    """How many calls a tag has recorded, or 0 before the first one."""
    text = storage.get_text(path)
    if text is None:
        return 0
    try:
        return int(text.strip())
    except ValueError:
        raise RuntimeError(f"the reenact count at {path!r} is no integer: {text!r}")


def _answer_list(values):
    """The answers as one list, which is what `reenact` answers."""
    elements = []
    for value in values:
        data = value.data if isinstance(value, VObject) else viba_data(value).data
        elements.append(data)
    return viba_data(viba_ast.TypeApp("ListLiteral", elements))


def _referenced(environ, name: str):
    """The environment and the store it reads references from."""
    env = _an_environment(environ, name)
    if not isinstance(env, ReferencedEnvironment):
        raise RuntimeError(
            f"{name} runs on a referenced environment: "
            f"make one with make_referenced_env")
    root = env.reference_store_root_dir
    if root is None:
        raise RuntimeError("a referenced environment has no reference store")
    return env, root


def _found(found: bool, value):
    """The answer `reenact_reference` gives: `$found bool * $value Any`."""
    inner = viba_ast.Nil() if value is None else viba_data(value).data
    node = viba_ast.ProductChain([
        viba_ast.Tagged("$found", viba_ast.Constant(bool(found))),
        viba_ast.Tagged("$value", inner)])
    return viba_data(node)


def record_reenact_call(environ, tag, f, args):
    """Record this call of an entry; answer the name its invocation runs under.

    The tag names the entry; the n-th call under it runs at
    `<this data path>/reenact/<tag>/<n>`. The entry and the arguments are stored
    there, so a replay can run the entry again with exactly those arguments
    (viba/exec/viba-reenact.md).
    """
    env = _an_environment(environ, "record_reenact_call")
    tag = _text_of(tag, "record_reenact_call")
    base = _storage(env).cur_storage_path
    count_path = _join_store_path(base, f"reenact/{tag}/count.viba")
    count = _stored_count(_storage(env), count_path)
    _storage(env).put_text(count_path, str(count + 1))
    invocation = sub_env(env, f"reenact/{tag}/{count}")
    put_snapshot(invocation, _entry_name(f), "entry")
    put_snapshot(invocation, args, "args")
    return f"reenact/{tag}/{count}"


def _entry_name(f) -> str:
    """The name a recorded entry is known by: a name is a name, not a value to
    store — a module has no serializable answer."""
    if isinstance(f, VObject):
        f = f.data
    if isinstance(f, viba_ast.TypeRef):
        return f.name
    if isinstance(f, viba_ast.Partial):
        head, _arguments = _call_parts(f)
        return _entry_name(head)
    return str(f)


def reenact_reference(environ, tag):
    """Whether a reference is there, and what it is: `$found bool * $value Any`.

    A referenced environment reads the value recorded under `tag` at this call's
    data path, from the recording's store; a plain one answers `$found false`
    and the wrapper runs the call, whose answer is stored then. A reference that
    is missing in the recording is an error, not something to compute again.
    """
    env = _an_environment(environ, "reenact_reference")
    tag = _text_of(tag, "reenact_reference")
    if isinstance(env, ReferencedEnvironment):
        root = env.reference_store_root_dir
        if root is None:
            raise RuntimeError("a referenced environment has no reference store")
        stored = get_snapshot_from(env, tag, root)
        if stored is None:
            raise RuntimeError(
                f"no reference {tag!r} at {snapshot_path(env, tag)}")
        return _found(True, stored)
    return _found(False, None)


def store_reenact_reference(environ, tag, value):
    """Store a reference's answer; a replay hands back what it read, unwritten."""
    env = _an_environment(environ, "store_reenact_reference")
    tag = _text_of(tag, "store_reenact_reference")
    if isinstance(env, ReferencedEnvironment):
        return value
    put_snapshot(env, value, tag)
    return value


def reenact_calls(environ, tag, entry):
    """Run every call recorded under `tag` again, and answer their answers.

    The environment is the `reenact` module's own layer; the recording's base is
    its parent (the replay's caller). Each call runs at the path it ran at in the
    recording, in this environment's store, with the entry the caller handed
    over. What each call answers is kept at that path as `answer.viba`, and the
    answers are returned in recorded order (viba/exec/viba-reenact.md).
    """
    env = _an_environment(environ, "reenact_calls")
    if not isinstance(env, ReferencedEnvironment):
        raise RuntimeError(
            "reenact_calls runs on a referenced environment: "
            "make one with make_referenced_env")
    root = env.reference_store_root_dir
    if root is None:
        raise RuntimeError("a referenced environment has no reference store")
    tag = _text_of(tag, "reenact_calls")
    base_env = env.parent
    if base_env is None:
        raise RuntimeError("reenact_calls needs the layer above it as the recording's base")
    base = _storage(base_env).cur_storage_path
    count = _stored_count(EnvironmentStorage(base, None, root),
                          _join_store_path(base, f"reenact/{tag}/count.viba"))
    answers = []
    for index in range(count):
        invocation = sub_env(base_env, f"reenact/{tag}/{index}")
        path = _join_store_path(base, f"reenact/{tag}/{index}/args.viba")
        text = EnvironmentStorage(base, None, root).get_text(path)
        if text is None:
            raise RuntimeError(f"no recorded call at {path!r}")
        answer = _run_entry(entry, invocation, _snapshot_of(text))
        put_snapshot(invocation, answer, "answer")
        answers.append(answer)
    return _answer_list(answers)


def _run_entry(entry, environ: Environment, arguments):
    """Run the entry a call was recorded through, at `environ`, with `arguments`.

    The entry is viba data carried from the replay program (a name or a call, and
    the module its names resolve in). It is run the way the recording ran it —
    `apply << $f entry << $args arguments` — so the call lands on the same data
    path the recording's call did, which is what a reference is read by. Running
    it here is the interpreter's own call, made from a host member the way a lazy
    argument is run from one.
    """
    if not isinstance(entry, VObject):
        raise RuntimeError(
            "the entry is a name or a call given to reenact, and this is no such value")
    runner = _CURRENT_RUN.get()
    if runner is None:
        raise RuntimeError("reenact runs inside a run, and none is here")
    if isinstance(arguments, VObject):
        args_node = arguments.data
    elif isinstance(arguments, viba_ast.AST):
        args_node = arguments
    else:
        args_node = viba_data(arguments).data
    call = viba_ast.Partial(
        viba_ast.Partial(viba_ast.TypeRef("apply"),
                         viba_ast.Tagged("$f", entry.data)),
        viba_ast.Tagged("$args", args_node))
    module = entry.data_module or _NO_MODULE
    caller = _Activation(runner, module, environ, "reenact", None)
    answered = caller._apply_without_environ(call, (), _Host(environ), ())
    if isinstance(answered, Ok):
        value = answered.ok_value
        if isinstance(value, _VibaData):
            return value.node
        if isinstance(value, _Host):
            return value.obj
        return value
    if isinstance(answered, Err):
        raise RuntimeError(answered.msg)
    raise _Raised(answered)


def viba_data(value) -> VObject:
    """A host value as viba data.

    A `VObject` as it is; an AST piece a host built (a product of tags and
    literals, say) gets the design the source gives it; a scalar becomes its leaf.
    """
    if isinstance(value, VObject):
        return value
    if isinstance(value, viba_ast.AST):
        return VObject(reflect_access,
                        descriptor_of(AstNodeType(value, _NO_MODULE)), value)
    if value is not None and not isinstance(value, (bool, int, float, str)):
        raise RuntimeError(f"cannot take {type(value).__name__} as viba data: "
                           f"only a VObject, an AST piece, a scalar, or None")
    node = viba_ast.Nil() if value is None else viba_ast.Constant(value)
    return VObject(reflect_access, descriptor_of(AstNodeType(node, _NO_MODULE)), node)


def _is_never(value) -> bool:
    """Whether `value` is the additive unit `never`."""
    return isinstance(value, _VibaData) and isinstance(value.node.data, viba_ast.Never)


def _is_nil(value) -> bool:
    """Whether `value` is the multiplicative unit `nil`."""
    return isinstance(value, _VibaData) and isinstance(value.node.data, viba_ast.Nil)


def _one_line(node) -> str:
    """A piece as one line: error messages are clearer without the layout."""
    return " ".join(viba_ast.unparse_type(node).split())


def _builtin_unit(node):
    """The builtin unit type `node` spells, if it names one."""
    if isinstance(node, viba_ast.Nil):
        return NilType
    if isinstance(node, viba_ast.Never):
        return NeverType
    if not isinstance(node, viba_ast.TypeRef):
        return None
    builtin = BUILTIN_MODULE.lookup(node.name)
    if isinstance(builtin, Ok) and isinstance(builtin.ok_value, (NilType, NeverType)):
        return type(builtin.ok_value)
    return None


def _tagged_piece(body, tag):
    """The piece in the source of the `$tag` member of a product, or None.

    `body` is a definition node or the product in the source of it (the builtin
    library's `builtin` concept among them). None when the product has no such
    member.
    """
    product = body.body if isinstance(body, viba_ast.TypeDefinition) else body
    for factor in product_elements(product):
        if isinstance(factor, viba_ast.Tagged) and factor.tag == "$" + tag:
            return factor.type
    return None


def _builtin_member_data(inner, name=None):
    """A builtin member's piece in the source as viba data: the call it stands for.

    It belongs to no file of its own, so its names resolve in the builtin
    library (`int`, `Env` and the rest of `viba/builtin.viba`). A member that is
    a function chain is a function value: it carries its name and the builtin
    module, so a call on the value runs the member the host implements.
    """
    function = (VibaFunction(name, BUILTIN_MODULE)
                if name is not None
                and isinstance(inner, (viba_ast.Exponent, viba_ast.ExponentChain))
                else None)
    return Ok(_VibaData(VObject(
        reflect_access,
        descriptor_of(AstNodeType(inner, BUILTIN_MODULE)), inner,
        function=function)))


def _never_viba_data():
    """The `never` value as viba data."""
    node = viba_ast.Never()
    return _VibaData(VObject(reflect_access,
                              descriptor_of(AstNodeType(node, _NO_MODULE)), node))


def _sum_branches(node):
    """The branches of a sum in the source, flattened from the left-nested `|` tree."""
    if isinstance(node, viba_ast.Sum):
        return _sum_branches(node.left) + _sum_branches(node.right)
    if isinstance(node, viba_ast.SumChain):
        return list(node.elements)
    return [node]


# ----------------------------------------------------------------------
# Values
# ----------------------------------------------------------------------


def _descriptor_module(descriptor):
    """The module a descriptor's names resolve in, or None when it holds none.

    A name means what it means in the module that gave it (`F` is one file's
    import and nothing in another), so every piece carries that module. It sits
    on the descriptor's resolvable type: a descriptor is built *from* one, so it
    holds the module rather than showing it as an attribute of its own.
    """
    if descriptor is None:
        return None
    source_module = getattr(descriptor, "container_module", None)
    if source_module is None:
        resolvable = getattr(descriptor, "resolvable_type", None)
        source_module = getattr(resolvable, "container_module", None)
    return source_module


def _source_module_of(node):
    """The module where a node's names in the source resolve, taken from its descriptor."""
    return _descriptor_module(getattr(node, "descriptor", None))


class _VibaData(Data):
    """A piece of viba data with its design: a `VObject`.

    It also carries **the module that gave it**, **the names a decision bound**
    for the file it appears in (`bindings`), **the values that call was given**
    for a call stored as a value (`given`), and **the members it was built
    from** for a product built out of values (`members`). All four are what lets
    a piece travel: a name resolves in the module it appears in, a name a
    decision bound still stands for the argument part it was bound to, a call's
    arguments are the values it received rather than their text taken again
    somewhere else, and a product's members are the very values they were built
    from — each with its own module — rather than their text taken again in the
    module that piled them up.
    """

    __slots__ = ("node", "source_module", "given", "bindings", "members", "module")

    def __init__(self, node: VObject, source_module=None, given=None,
                 bindings=None, members=None, module=None):
        self.node = node
        self.source_module = source_module if source_module is not None else _source_module_of(node)
        self.given = given                 # [(tag, _VibaData | None)], a kept call's arguments
        self.bindings = bindings           # {name: _VibaData}: the decision that owns this text
        self.members = members             # [(tag, _VibaData)]: a product's members as values
        # The module this value is a reference to, when it is one (`args.f`): the
        # value system carries the module itself, so a member is taken from it
        # rather than by looking its name up in the module it was spelled in.
        self.module = module

    def design(self):
        """The design this value stands for.

        Its own piece's design, except when the value is a reference to a module:
        then it is the module as a function — its `__decl__` — which is what a
        call of it means. A module that declares none has no design here.
        """
        if self.module is not None:
            return _module_design(self.module)
        return self.node.descriptor


class _Host(HostValue):
    """Anything the host handed over: the environment, a host value."""

    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj


class _Member:
    """`$tag` at the head of a chain: the member `$tag` of the value given first.

    The chain gives that value first (`$sub_env << args.env << "c"`), and giving
    it is what takes the member: the first argument is never an argument of the
    member itself. A tag is not a value, so this only ever stands at the head of
    a chain and is gone as soon as the chain has run (viba/exec/viba-interpreter.md).
    """

    __slots__ = ("tag",)

    def __init__(self, tag):
        self.tag = tag


class _Given:
    """An argument on its way to a call: its tag and its value."""

    __slots__ = ("tag", "value")

    def __init__(self, tag, value):
        self.tag = tag
        self.value = value


class _Raised(Exception):
    """A `Result` a getter has to cross a host call with.

    The host boundary speaks exceptions, so a getter that stops carries the
    whole answer — the program error, the stop, the failure — and the call
    hands that answer back unchanged: what stopped is the argument that was
    asked for, not the host function that asked.
    """

    def __init__(self, result):
        super().__init__(repr(result))
        self.result = result


class _Getter:
    """One argument in the source of a lazy call, not computed where it appears.

    A slot spelled as a function type — `$get_v (T <- $env Environment)` — is
    handed one of these instead of a value: the argument is serialized, and the
    host runs it when and where it wants it. A host that never calls it never
    computes it at all.

    **At most once**: the answer, value or stop, is worked out on the first call
    and handed back on every later one, so asking twice cannot make a side effect
    happen twice.
    """

    __slots__ = ("activation", "node", "scope", "answer",
                 "file", "source_module", "name", "origin")

    def __init__(self, activation, node, scope=()):
        self.activation = activation
        self.node = node
        self.scope = scope                  # the block the argument appears in
        self.answer = None                  # the Result, once it is worked out
        self.file = activation.file         # the module that gave the argument
        self.source_module = activation.module       # where the module it came from has its names
        self.origin = activation            # the activation that gave it: its args are there
        self.name = activation.name

    def __call__(self):
        if self.answer is None:
            self.answer = _taking_a_design(
                lambda: self.activation.evaluate(self.node, self.scope))
        if not isinstance(self.answer, Ok):
            raise _Raised(self.answer)
        return _argument_value(self.answer.ok_value)


def _in_scope(scope, name):
    """The value `name` is bound to in this scope, or None (a value is never
    None: `nil` is viba data)."""
    for frame in reversed(scope):
        if name in frame:
            return frame[name]
    return None


def _kept_as_its_own_tag(tag, value):
    """A piece given to a slot that is not named `tag`: the piece keeps its tag.

    A product of one member is spelled as that member (`$x 1`), so a piece whose
    tag names no parameter is still a product of one member: it lands in the slot
    that takes a product, and what the call received comes back as `$tag <value>`
    — otherwise the tag would be left behind at the call site, and a decision over
    the product (viba/core/viba-pattern.md) would see the bare member.
    """
    if tag is None or not isinstance(value, _VibaData):
        return value
    node = viba_ast.Tagged(tag, value.node.data)
    descriptor = descriptor_of_tagged(tag, value.node.descriptor, node, value.source_module)
    # A piece that stands for a function keeps standing for it when it is tagged:
    # `$x twice` is that function under a tag, not a different thing.
    return _VibaData(VObject(reflect_access, descriptor, node,
                             function=value.node.function),
                     source_module=value.source_module, given=value.given,
                     bindings=value.bindings)


def _takes_the_rest(source) -> bool:
    """Whether a parameter spelled like this takes the rest of the arguments: `...`.

    Such a parameter holds one product: `__decl__ = Any <- $f Any <- $args ...` is
    called `Y << f << $a 1 << $b 2`, and `args.args` comes back as `$a 1 * $b 2`.
    """
    return isinstance(source, viba_ast.Ellipsis)


def _the_members(value):
    """Every member of a piece as (the tag it appears under, the member itself).

    A product built out of values answers the very values it was built from, each
    with its own module and its own arguments. A product that is only text has its
    members taken from that text: the factors it is spelled as, each under the
    module its own descriptor records — a piece that is no product is its own one
    member, and a member of a one-member product (`$a 1`) keeps the tag that
    spells it.
    """
    if value.members is not None:
        return list(value.members)
    data = value.node.data
    if isinstance(data, (viba_ast.Product, viba_ast.ProductChain)):
        factors = product_elements(data)
        elements = getattr(value.node.descriptor, "elements", ())
    else:
        factors, elements = [data], [value.node.descriptor]
    members = []
    whole = len(factors) == 1
    for index, factor in enumerate(factors):
        descriptor = elements[index] if index < len(elements) else value.node.descriptor
        tag = None
        if isinstance(factor, viba_ast.Tagged):
            tag, inner = factor.tag, factor.type
            under_the_tag = getattr(descriptor, "tagged_type", None)
            descriptor = (under_the_tag if under_the_tag is not None
                          else descriptor_of(AstNodeType(inner, value.source_module)))
        else:
            inner = factor
        # A one-member piece is the member itself: it keeps what it was given and
        # the function it stands for. A member of a longer product is its own piece,
        # and what it carries is what it was built with.
        members.append((tag, _VibaData(
            VObject(reflect_access, descriptor, inner,
                    function=value.node.function if whole else None),
            source_module=value.source_module or _descriptor_module(descriptor),
            given=value.given if whole else None,
            bindings=value.bindings,
            module=value.module if whole else None,
            members=value.members if whole else None)))
    return members


def _member_under_tag(value, tag):
    """The member `value` carries under this tag as a value, or None.

    The member is handed back as it was built: what a piece was given stays with
    it, so a member taken out of a product needs no text taken again in the module
    doing the taking.
    """
    for member_tag, member in _the_members(value):
        if member_tag == tag:
            return member
    return None


def _member_modules(value):
    """The module each member of a product built out of values was spelled in, or None.

    A product that is only text has no such per-member modules: every member means
    what it means in the module the product's text appears in, and None says so.
    """
    if not isinstance(value, _VibaData) or value.members is None:
        return None
    return [member.source_module for _tag, member in value.members]


def _one_more_member(product, tag, value, source_module):
    """(the product with one more member, None), or (None, a stop).

    A parameter spelled `...` holds one product, so an argument that joins it after
    the first has to become a member of that product — which is the same product the
    same arguments make when they are spelled as one (`<< ($a 1 * $b 2)`). Its members
    are viba data, so an argument that is none cannot join it.
    """
    if not isinstance(product, _VibaData) or not isinstance(value, _VibaData):
        return None, VibaProgramErr(
            "a parameter spelled '...' holds one product, so what joins it has to be "
            "viba data: this argument is not")
    members = [*_the_members(product), (tag, value)]
    kept = [member for _tag, member in members]
    nodes = [viba_ast.Tagged(one, member.node.data) if one else member.node.data
             for one, member in members]
    chain = viba_ast.ProductChain(nodes)
    return _VibaData(VObject(reflect_access,
                              descriptor_of_values(chain, source_module, kept), chain),
                     source_module=source_module, bindings=product.bindings,
                     members=members), None


def _is_get_args_call(node) -> bool:
    """Whether this definition body is the call that takes a call's arguments:
    `__get_args__ << __decl__`."""
    return (isinstance(node, viba_ast.Partial)
            and isinstance(node.function, viba_ast.TypeRef)
            and node.function.name == GET_ARGS_NAME)


def _substituted(node, scope):
    """A piece in the source with the names this call bound put in their place.

    Viba data is taken as it stands, so a name a decision bound
    (viba/core/viba-pattern.md) has to be put in before the piece travels on:
    what the answer says is the type the decision made, not the parameter name
    the chosen file happened to use. Only names the scope binds are touched —
    everything else stays the file's own text — and a scope that binds nothing
    (every call but a decision) leaves the piece as it is.
    """
    if not scope:
        return node
    return _NameSubstitution(scope).visit(copy.deepcopy(node))


class _NameSubstitution(viba_ast.NodeTransformer):
    """`_substituted`'s walk: a bound name becomes the type bound to it."""

    def __init__(self, scope):
        self.scope = scope

    def visit_TypeRef(self, node):
        bound = _in_scope(self.scope, node.name)
        if not isinstance(bound, _VibaData):
            return node
        return bound.node.data


def _addressed(node):
    """(tag, inner) of an argument in the source: the tag it is addressed by, if any."""
    if isinstance(node, viba_ast.Tagged):
        return node.tag, node.type
    return None, node


def _argument_value(value):
    """What a host function is handed.

    Viba data arrives as its node, a viba function as a Python callable (the
    host calls it like any other function: the values it is called with are
    nodes or host objects, and the answer is a node or a host object), and
    anything else as itself — the environment among them.
    """
    if not isinstance(value, Value):
        return value
    data = value.data()
    if data is not None:
        # The value system says what data a value stands for; a piece that
        # names things keeps the module its names resolve in, so the host may
        # hand it back and the names are still names of the file that
        # spelled them (`reenact` runs an entry by its value).
        if isinstance(value, _VibaData):
            node = data
            if node.data_module is None and value.source_module is not None:
                data = VObject(node._access, node.descriptor, node.data, node.path,
                               data_module=value.source_module, function=node.function)
        return data
    if isinstance(value, _HostFunction):
        return value.as_callable()
    if isinstance(value, _Host):
        return value.obj
    return value


def _given_value(value):
    """A value a host handed back into a call: a node, a scalar, or an object."""
    if isinstance(value, _HostArgument):
        return _VibaData(VObject(reflect_access,
                                  descriptor_of(AstNodeType(value.node, value.module)),
                                  value.node))
    if isinstance(value, _VibaData):
        return value
    answer = _answer("a host argument", value)
    if isinstance(answer, VibaProgramErr):
        raise RuntimeError(answer.msg)
    return answer.ok_value


def _as_given_value(value):
    """A value a step answered: a `Result` that was carried through as a value,
    or the value itself. Nothing else can reach a host."""
    if isinstance(value, (Ok, Err)):
        return value.ok_value if isinstance(value, Ok) else value
    return value


def _taking_a_design(take):
    """Take a design, with a refusal of it as the program error it is.

    The judgment layer refuses a design it cannot make sense of by raising a
    `PartialError` (`viba/partial.py`): an argument that does not fit the slot a
    declaration puts it at, a definition that is no function type, a symbol that
    is not one. A run takes designs too — the bindings a decision pulled out, a
    piece's descriptor — and a refusal there is this program's business, so it
    comes back as a `VibaProgramErr` and not as an exception out of the run.
    """
    try:
        return take()
    except PartialError as refused:
        return VibaProgramErr(str(refused))


def _stopped(result) -> bool:
    """True when a step carried no value on: a `VibaProgramErr`, or a `Failure`.

    `VibaProgramErr` says this program or environment cannot run; a `Failure`
    says one step did not answer — nothing implements it (`$not_implemented_err`) or
    it broke (`$underlying_viba_op_err`). Both stop the chain, and both travel
    back to the caller as they are.
    """
    return not isinstance(result, Ok)


def _not_implemented(module_path: str, full_qualified_func_name: str,
                     call) -> UnderlyingOpErr:
    """What `get_func` answers nothing to: this step has no implementation.

    The step, the call it was about and why are all in it (`msg` is the reason
    itself here), so that call can be taken up again from this result alone,
    without going through the run again.
    """
    return UnderlyingOpErr(REASON_NO_IMPLEMENTATION, module_path,
                           full_qualified_func_name, call,
                           tag=NOT_IMPLEMENTED_TAG)


def _completed(answered: UnderlyingOpErr, module_path: str,
               full_qualified_func_name: str, call) -> UnderlyingOpErr:
    """What a failure a host handed back is completed into.

    A host that says so need not know where it stands: the run fills in the step
    and the call it was about, keeps whatever the host did give, and answers
    under the tag the host gave — `NOT_IMPLEMENTED_TAG` for "I have no
    implementation for that call".

    What the failure already carries is kept: a host that passes on a failure
    raised further in (one that names its own step, or carries its own call) is
    not relabelled here, so a failure stays about where it stopped.
    """
    return UnderlyingOpErr(answered.msg,
                           answered.module_path or module_path,
                           answered.full_qualified_func_name or full_qualified_func_name,
                           answered.call if answered.call is not None else call,
                           tag=answered.tag)


# ----------------------------------------------------------------------
# What a run answers, as viba data
# ----------------------------------------------------------------------

# The declared result, and the file it appears in (viba/exec/viba-interpreter.md,
# "一次执行会得到什么"): what the failure side stands for comes from there, so `$msg`,
# `$module_path`, `$call` and the rest are addressable by tag, and a result can be
# judged against the declaration it is held to (`is_interpret_result`). The value
# side takes what it stands for from the value itself, which is the only place its type is
# known.
RESULT_MODULE_NAME = "interpret_result"
RESULT_TYPE_NAME = "InterpretResult"
_RESULT_FILE = Path(__file__).with_name(f"{RESULT_MODULE_NAME}.viba")


def _the_result_module() -> CustomModuleType:
    """The module `viba/interpret_result.viba` gives: where the result is declared.

    It is no module of any run — nothing imports it, no name is bound to it, and
    every name it uses is either its own definition or a builtin one — so a
    `CustomModuleType` over the parsed file is all it takes. It is loaded here
    rather than by a run, the way `builtin.viba` is (`viba/type.py`).
    """
    return CustomModuleType(viba_ast.parse(_RESULT_FILE.read_text()),
                            name=RESULT_MODULE_NAME,
                            file_path=str(_RESULT_FILE), root=str(BUILTIN_DIR))


_RESULT_MODULE = _the_result_module()
_INTERPRET_RESULT = AstNodeType(viba_ast.TypeRef(RESULT_TYPE_NAME), _RESULT_MODULE)
_INTERPRET_ERROR = descriptor_of(
    AstNodeType(viba_ast.TypeRef("InterpretError"), _RESULT_MODULE))
_UNDERLYING_OP_ERR = descriptor_of(
    AstNodeType(viba_ast.TypeRef("UnderlyingOpErr"), _RESULT_MODULE))

# The members of each declared object, by the tags they appear under.
_MEMBER_TAGS = {
    "msg": "$msg",
    "stack": "$stack",
    "file_path": "$file_path",
    "lineno": "$lineno",
    "module_path": "$module_path",
    "full_qualified_func_name": "$full_qualified_func_name",
    "call": "$call",
    "api_name": "$api_name",
    "args": "$args",
}


def not_implemented(msg: str = "", module_path: str = "",
                    full_qualified_func_name: str = "",
                    call=None) -> VObject:
    """What a step answers with when it has no implementation: the failure data.

    A host says this instead of raising: `get_func` answers it where it would
    answer `None`, and an implementation answers it where it would answer a
    value. A host need not know where it stands — whatever is left out, the run
    fills in with the step and the call it knows:

        def get_func(module_path, func_name):
            if (module_path, func_name) == ("service_b", "b_scale"):
                return not_implemented()      # this step has no implementation
            return None                       # ... and neither does any other

    `msg` is the sentence it answers with, empty for the run's own
    (`no implementation`). The node is the same data the result carries, so it
    can be serialized, kept, and taken back (`viba/exec/viba-interpreter.md`).
    """
    return _failure_viba_data(NOT_IMPLEMENTED_TAG, msg, module_path,
                              full_qualified_func_name, call)


def is_interpret_result(value) -> bool:
    """Is this piece of viba data a resident of the declared `InterpretResult`?

    The declaration is `viba/interpret_result.viba`, and the judgment is
    `is_sub_type` — the same one the type layer takes every other design with. So
    what `interpret` and `exec` answer can be checked against the definition their
    callers take; a declaration that drifts from the answer, or an answer that
    drifts from it, shows up as a `False` here:

        answer = interpret("demo.viba", environ)
        assert is_interpret_result(answer)

    The head is checked as well as judged: the piece has to be one of the two
    branches (`$ok`, `$err`). The judgment alone takes a sum leniently — a piece
    that fits a branch's payload fits the branch, and the `$ok` payload is `Any` —
    so the tag is what says which branch this is.

    `value` is a node, an AST piece, or a scalar — whatever `viba_data` takes. A
    piece that is no resident is `False`, and a declaration this layer cannot take
    is no resident either.
    """
    given = viba_data(value)
    piece = given.data
    if not (isinstance(piece, viba_ast.Tagged)
            and piece.tag in (OK_TAG, ERR_TAG)):
        return False
    from viba.is_sub_type import is_sub_type      # the judgment, as everywhere else
    judged = is_sub_type(AstNodeType(piece, _RESULT_MODULE), _INTERPRET_RESULT,
                             config=language_config)
    return isinstance(judged, Ok) and judged.ok_value is True


def _failure_viba_data(tag: str, msg: str, module_path: str,
                       full_qualified_func_name: str, call) -> VObject:
    """One `UnderlyingOpErr` as viba data, under the tag given."""
    return _tagged_viba_data(tag, _members_viba_data([
        (_MEMBER_TAGS["msg"], viba_data(msg)),
        (_MEMBER_TAGS["module_path"], viba_data(module_path)),
        (_MEMBER_TAGS["full_qualified_func_name"],
         viba_data(full_qualified_func_name)),
        (_MEMBER_TAGS["call"], viba_data(call)),
    ]))


def _result_viba_data(answer) -> VObject:
    """What `interpret` and `exec` answer: the declared `InterpretResult` itself.

        InterpretResult =
            Oneof
          | $ok Any
          | $err InterpretError

    `$ok` carries the answer, `$err` why it stopped. The value side is taken from
    the value (what it stands for is the only thing that knows its type), so that
    branch's descriptor is the answer's own; the failure side is taken from the
    declaration (`viba/interpret_result.viba`), which is also what
    `is_interpret_result` judges the answer against.
    """
    if isinstance(answer, Ok):
        payload = answer.ok_value
        chosen = viba_ast.Tagged(OK_TAG, payload.data)
        ok_branch = _branch_descriptor(OK_TAG, payload.descriptor, payload.data)
        err_branch = _declared_branch(ERR_TAG)
    else:
        payload = _error_viba_data(answer)
        chosen = viba_ast.Tagged(ERR_TAG, payload.data)
        ok_branch = _declared_branch(OK_TAG)
        err_branch = _branch_descriptor(ERR_TAG, _INTERPRET_ERROR, payload.data)
    return VObject(reflect_access,
                    VibaTypeDescriptor(SUM, VibaChainDescriptor(
                        empty_pool(), AstNodeType(chosen, _RESULT_MODULE),
                        [ok_branch, err_branch])),
                    chosen)


def _branch_descriptor(tag: str, inner: VibaTypeDescriptor, piece):
    """One branch of the result's sum: the tag, and what is under it.

    The piece is the one that is really there — the answer, or the stop's own.
    """
    return descriptor_of_tagged(tag, inner, viba_ast.Tagged(tag, piece),
                                _RESULT_MODULE)


def _declared_branch(tag: str) -> VibaTypeDescriptor:
    """The branch a result is *not* on: taken as `viba/interpret_result.viba` gives it.

    A result carries one branch, and the design still has both, so the other
    what the branch stands for comes from the declaration itself — the piece is the one the
    file gives there (`$ok Any`, `$err InterpretError`), not a value from this
    run.
    """
    definition = _RESULT_MODULE.lookup_local(RESULT_TYPE_NAME)
    if not isinstance(definition, Ok):
        raise TypeError(f"cannot take {RESULT_TYPE_NAME}: {definition.msg}")
    for branch in _sum_branches(definition.ok_value.ast_node.body):
        if isinstance(branch, viba_ast.Tagged) and branch.tag == tag:
            return descriptor_of_tagged(
                tag, descriptor_of(AstNodeType(branch.type, _RESULT_MODULE)),
                branch, _RESULT_MODULE)
    raise TypeError(f"{RESULT_TYPE_NAME} declares no branch {tag}")


def _error_viba_data(error) -> VObject:
    """One `InterpretError` as viba data: the tag it answers under, and its members.

    An `Err` that is no `InterpretError` — a design check that refused the design
    — is answered as `$viba_program_err`: the program is what is wrong, and there
    is no stack to name.
    """
    if isinstance(error, Err) and not isinstance(error, InterpretError):
        return _tagged_viba_data(PROGRAM_ERR_TAG, _members_viba_data([
            (_MEMBER_TAGS["msg"], viba_data(error.msg)),
            (_MEMBER_TAGS["stack"], _stack_viba_data([])),
        ]))
    if isinstance(error, VibaProgramErr):
        return _tagged_viba_data(PROGRAM_ERR_TAG, _members_viba_data([
            (_MEMBER_TAGS["msg"], viba_data(error.msg)),
            (_MEMBER_TAGS["stack"], _stack_viba_data(error.stack)),
        ]))
    if isinstance(error, UnderlyingOpErr):
        return _tagged_viba_data(error.tag, _members_viba_data([
            (_MEMBER_TAGS["msg"], viba_data(error.msg)),
            (_MEMBER_TAGS["module_path"], viba_data(error.module_path)),
            (_MEMBER_TAGS["full_qualified_func_name"],
             viba_data(error.full_qualified_func_name)),
            (_MEMBER_TAGS["call"], viba_data(error.call)),
        ]))
    if isinstance(error, EnvironmentApiInvalidArgumentErr):
        return _tagged_viba_data(ENVIRONMENT_API_TAG, _members_viba_data([
            (_MEMBER_TAGS["msg"], viba_data(error.msg)),
            (_MEMBER_TAGS["api_name"], viba_data(error.api_name)),
            (_MEMBER_TAGS["args"], viba_data(error.arguments)),
        ]))
    raise TypeError(f"no viba data for {type(error).__name__}")


def _stack_viba_data(stack) -> VObject:
    """The call chain as viba data: `list[Frame]`, one object per call site."""
    frames = [_members_viba_data([
        (_MEMBER_TAGS["file_path"], viba_data(frame.file_path)),
        (_MEMBER_TAGS["lineno"], viba_data(frame.lineno)),
    ]) for frame in stack]
    node = viba_ast.TypeApp("ListLiteral", [frame.data for frame in frames])
    return VObject(reflect_access,
                    descriptor_of(AstNodeType(node, BUILTIN_MODULE)), node)


def _members_viba_data(members) -> VObject:
    """The members of one declared object, as viba data: each under its tag."""
    node = viba_ast.ProductChain([viba_ast.Tagged(tag, member.data)
                                  for tag, member in members])
    return VObject(reflect_access,
                    descriptor_of_values(node, _NO_MODULE,
                                         [_VibaData(member)
                                          for _tag, member in members]),
                    node)


def _tagged_viba_data(tag: str, inner: VObject) -> VObject:
    """One branch of a sum, as viba data: the tag, and the piece under it."""
    node = viba_ast.Tagged(tag, inner.data)
    return VObject(reflect_access,
                    descriptor_of_tagged(tag, inner.descriptor, node, _NO_MODULE),
                    node)


def _handed_back_failure(answer):
    """The failure a host handed back, as the run takes it; None when there is none.

    A host answers the failure data itself — `not_implemented()` above, or the
    same piece given by hand — where it would have raised it: from `get_func`
    (where `None` says the same thing without words) or from the implementation
    of a step while it runs. The two tags a step answers under are the ones this
    takes; anything else a host answers is a value.

    What it gave is taken in the declaration (`$msg`, `$module_path`,
    `$full_qualified_func_name`, `$call`), one member at a time: the tag is what
    says whose object it is, and the members under it are the declared ones.
    """
    piece = answer.data if isinstance(answer, VObject) else answer
    if not (isinstance(piece, viba_ast.Tagged)
            and piece.tag in (NOT_IMPLEMENTED_TAG, FAILURE_TAG)):
        return None
    node = VObject(reflect_access, _UNDERLYING_OP_ERR, piece.type)
    reason = (REASON_NO_IMPLEMENTATION if piece.tag == NOT_IMPLEMENTED_TAG
              else REASON_RAISED)
    call = _node_member(node, "call")
    if call is not None and isinstance(call.data, viba_ast.Nil):
        call = None            # left empty: the run's own call takes its place
    return UnderlyingOpErr(_text_member(node, "msg") or reason,
                           _text_member(node, "module_path"),
                           _text_member(node, "full_qualified_func_name"),
                           call,
                           tag=piece.tag)


def _text_member(node: VObject, member: str) -> str:
    """The str one declared member carries, or '' when it is not in the source."""
    given = reflect_access.get(node, by_tag(_MEMBER_TAGS[member]))
    if not isinstance(given, Ok) or given.ok_value is None:
        return ""
    leaf = reflect_access.leaf(given.ok_value)
    if isinstance(leaf, Ok) and isinstance(leaf.ok_value, str):
        return leaf.ok_value
    return ""


def _node_member(node: VObject, member: str):
    """The piece one declared member carries, as viba data, or None."""
    given = reflect_access.get(node, by_tag(_MEMBER_TAGS[member]))
    if not isinstance(given, Ok) or given.ok_value is None:
        return None
    return viba_data(given.ok_value)



# ----------------------------------------------------------------------
# interpret
# ----------------------------------------------------------------------


def interpret(viba_main_file: str, environ: Environment, get_file=None,
              list_files=None) -> VObject:
    """Run `viba_main_file` with `environ`; its `__impl__` is the answer.

    What it answers is the declared result, as **one node of viba data** —
    `viba/interpret_result.viba` is that declaration, and the node is what it
    takes and serializes as:

        $ok (<the answer>)                      # what the run answered
        $err ($not_implemented_err (...))       # ... or why it stopped

    Its signature, as a viba type (`Environment` and `VObject` are the two names
    it does not define; viba/exec/viba-interpreter.md says what each branch carries):

        interpret =
            InterpretResult
          <- $viba_main_file str
          <- $environ Environment

    Every member of that piece is addressed by its tag, so nothing has to be taken
    over: `answer.by_tag("$ok")` is the answer, `answer.by_tag("$err")` the stop,
    and the stop's own members are one more `by_tag` down (`$msg`, `$module_path`,
    `$full_qualified_func_name`, `$call`). A `ProgramErr`
    carries the chain of calls this run was in; a `UnderlyingOpErr` names the step
    (`module_path`, `full_qualified_func_name`), the call in the form that can be
    run again
    (`call`, the name as data, the environment left out) and why (`msg`, which
    opens with the reason); an `EnvironmentApiInvalidArgumentErr` names the api
    (`api_name`) and what it was given (`args`, the environment left out).

    A run answers data, so an answer that is no data is no answer: the environment
    is the call's rule rather than a value, and a run that would answer one (or
    another host value) stops with a `$viba_program_err` instead.

    Two names a run answers itself are `__dyn_call__`, a call whose name is
    data — what `$call` is spelled as, and what a module may give directly —
    and `__import__`, which takes a module while the run is going (`d =
    __import__ << args.env << "a.b.c"`); both are in
    viba/exec/viba-interpreter.md, under their own sections.

    The module given as text rather than named by a file is `exec`: the same entry,
    the same environment and the same way of taking files, with the text itself as its first
    argument. That module has no file and no name of its own.

    Where modules are looked up is the environment's business
    (`Environment.viba_path`): the directories are searched in order for
    `<name>.viba` (a dotted name as a path), and the directory of the file that
    gave the import is searched first. The builtin directory — `viba/`, where
    `builtin.viba`, `Y.viba` and `y_helper.viba` live — is the last stop, so a module
    reaches the package's own vocabulary without naming it. A child environment
    keeps the parent's search path, so a module's own imports are looked up
    where the run says.
    """
    problem = _run_problem("interpret", environ, get_file, list_files)
    if problem is not None:
        return _result_viba_data(problem)
    answer = _Runner(environ.viba_path, get_file,
                     list_files).run_file(viba_main_file, environ)
    return _finished(answer)


def exec(viba_code: Union[str, VObject], environ: Environment, get_file=None,
         list_files=None) -> VObject:
    """Run the module `viba_code` gives with `environ`; its `__impl__` is the `Ok` value.

    The same entry as `interpret` — the same environment, the same way of taking files,
    the same answer — with the module given as text rather than named by a file:

        exec =
            InterpretResult
          <- $viba_code (str | VObject)
          <- $environ Environment

    The module travels either as its text or as the viba data that already
    is the module: the text is parsed here, a node is run as it stands — nothing is
    given as text to be taken back. A node that is no module tree is this run's
    `__impl__`, and this run hands it the environment, which is what running a
    `$call` is (`error.call` is a closure of type `Any <- $env Env`).

    Nothing is taken for that module, and it has neither a name nor a file of its
    own: what it imports is looked up on the environment's search path (there is
    no directory beside it), the outermost frame of `$stack` carries no file, and
    a module given as text is compiled as `<viba_code>` — which is what a parse
    error names (viba/exec/viba-interpreter.md).
    """
    if not isinstance(viba_code, (str, VObject)):
        return _result_viba_data(VibaProgramErr(
            f"exec needs a module — its text or a node — not "
            f"{type(viba_code).__name__}"))
    problem = _run_problem("exec", environ, get_file, list_files)
    if problem is not None:
        return _result_viba_data(problem)
    runner = _Runner(environ.viba_path, get_file, list_files)
    answer = (runner.run_code(viba_code, environ) if isinstance(viba_code, str)
              else runner.run_node(viba_code, environ))
    return _finished(answer)


def _run_problem(entry: str, environ: Environment, get_file, list_files):
    """Why this run cannot start, or None.

    The environment and the two ways of taking files are the same whichever
    entry point was called, so they are checked once, here: `entry` is the name
    to say it under.
    """
    if not isinstance(environ, Environment):
        return VibaProgramErr(f"{entry} needs an Environment")
    if environ.viba_path is not None and not isinstance(environ.viba_path,
                                                       (str, os.PathLike)):
        return VibaProgramErr(
            f"viba_path is a string of directories (or one path), "
            f"not {type(environ.viba_path).__name__}")
    if get_file is not None and not callable(get_file):
        return VibaProgramErr(
            f"get_file is a function (or None), not {type(get_file).__name__}")
    if list_files is not None and not callable(list_files):
        return VibaProgramErr(
            f"list_files is a function (or None), not {type(list_files).__name__}")
    return None


def _finished(answer) -> VObject:
    """What a run answered, as the `InterpretResult` node.

    A run answers data, so what is no data is no answer: a Python callable is a
    function still waiting for arguments, and the environment — or any other host
    value — is the call's rule rather than a value. Either one stops the run with
    a `$viba_program_err`, the same way a chain in the source is refused when it would
    answer the environment (`viba/partial.py`).
    """
    if isinstance(answer, Ok):
        value = answer.ok_value
        if callable(value):
            answer = VibaProgramErr(
                "the run answered a function that is still waiting for arguments")
        elif isinstance(value, Environment):
            answer = VibaProgramErr(
                f"the run answered the environment: {ENV_TYPE} is the call's rule "
                f"rather than a value")
        elif not isinstance(value, VObject):
            answer = VibaProgramErr(
                f"the run answered a host value ({type(value).__name__}), "
                f"which is no viba data")
    return _result_viba_data(answer)


class _Runner:
    """One run: the files it has loaded, and where it looks for more."""

    def __init__(self, viba_path=None, get_file=None, list_files=None):
        text = "" if viba_path is None else os.fspath(viba_path)
        self.paths = [Path(p) for p in text.split(":") if p]
        self.get_file = get_file
        self.list_files = list_files
        self.by_path: dict = {}        # normalized path -> module
        self.documents: dict = {}      # normalized document path -> {name: text}
        self.by_name: dict = {}        # module name -> module
        self.path_of: dict = {}        # module name -> file it was loaded from
        # One storage path is one call: a running path is a cycle; an answered path
        # repeats its answer. The other one: the same module with the same arguments still running
        # is "no progress", also a cycle: the same input is computed inside it and cannot stop.
        self.running: list = []        # (path, module name, arguments) calls that are running
        self.done: dict = {}           # path -> (module name, answer) calls that were answered
        self.computing: list = []      # (module, definition) being computed, innermost last
        # The calls running now, as calls that can be made again: one per entry of
        # `running`, in the same order (outermost first). This is the stack the
        # interpreter turns into its work list when it gets too deep.
        self.running_calls: list = []  # `_ResumableCall`s, outermost first
        # The work list: calls taken off the system stack, to be made one at a
        # time (`_driven`). `held_paths` is what data path each of them waits at,
        # so a call waiting there is still "running" for the cycle checks and the
        # same call is never queued twice.
        self.global_resumable_stack: list = []
        self.held_paths: dict = {}     # data path -> the `_ResumableCall` waiting there
        # The chain length the interpreter last compacted at: a chain no longer
        # than this one is no reason to compact again, which is what keeps a chain
        # that cannot be pressed shorter (a data path with no compression in it)
        # from handing the same calls back forever.
        self.compacted_chain_length: int = 0

    def run_file(self, file: str, environ: Environment) -> Result:
        path = Path(file)
        source, problem = self._source(path)
        if problem is not None:
            return VibaProgramErr(problem)
        if source is None:
            return VibaProgramErr(f"no such file: {file}")
        module = self._file_of(path, path.stem, source, file_path=str(path))
        if _stopped(module):
            return module
        return _run_module(self, module.ok_value, environ, path.stem, str(path))

    def run_code(self, viba_code: str, environ: Environment) -> Result:
        """Run a module given as text, not taken from a file.

        It is compiled where it stands, under the label `<viba_code>`: that is
        what a compile error names, and the only place a path would be. It is
        remembered under no name and no path, and the run's outermost frame has
        no file — this module is no file anyone could import. Its imports are
        looked up on the search path alone: there is no directory beside it
        (`near=""`).
        """
        module = self._module_of(Path(CODE_LABEL), CODE_LABEL, viba_code, near="")
        if _stopped(module):
            return module
        return _run_module(self, module.ok_value, environ, "", None)

    def run_node(self, node: VObject, environ: Environment) -> Result:
        """Run viba data as the module, without serializing it and taking it back.

        Data that is a module tree is that module: it runs the way one given as
        source does. Anything else is this module's `__impl__`, and this run hands the
        environment to what that answers when it still wants one — a `$call` is
        a closure of type `Any <- $env Env`, so `exec(error.call, environ)` is
        the call that error carried, run again.

        Like a module given as text, it is compiled under the label `<viba_code>`
        (there is nothing to parse, so nothing names it), it is remembered under
        no name and no path, and its imports are looked up on the search path
        alone.
        """
        module = self._node_of(node, Path(CODE_LABEL))
        if _stopped(module):
            return module
        return _run_module(self, module.ok_value, environ, "", None,
                           give_environ=True)

    # ---- where the source comes from ----

    def _source(self, path: Path):
        """(source, problem): the file's text, or why it cannot be taken.

        `source` is None when that path has no file at all — the caller then
        looks somewhere else — and `problem` says the path was there and
        could not be used (it cannot be taken, or the host broke).
        """
        if self.get_file is not None:
            try:
                source = self.get_file(str(path))
            except FileNotFoundError:
                return None, None
            except Exception as exc:            # the host's business, reported
                return None, f"get_file({path}) raised {exc!r}"
            if source is None:
                return None, None
            if not isinstance(source, str):
                return None, (f"get_file({path}) answered "
                              f"{type(source).__name__}, not the file's text")
            return source, None
        try:
            return path.read_text(), None
        except FileNotFoundError:
            return None, None
        except OSError as exc:
            return None, f"cannot take {path}: {exc}"

    def _key(self, path: Path) -> str:
        """What tells one file from another: the path, normalized. Not
        resolved — a host's file need not be on this filesystem at all."""
        return os.path.normpath(str(path))

    def _file_of(self, path: Path, name: str, source: str, file_path=None,
                 root=None, near=None):
        """Parse one source, remember it under its path, bind it to `name`.

        A path whose file is `__generic__.viba` is no module at all: it is the
        marker of a generic, and what is built for it is the whole directory —
        every pattern file numbered inside it (viba/core/viba-pattern.md). A Markdown file
        is the same: the document is a directory, its sections are the files
        (viba/wiki/markdown.py).

        `file_path` and `root` are what the module records about where it came
        from: the file it was taken from, and the search root it was found under
        (viba/type.py, `CustomModuleType.module_path`). `near` is the file whose
        directory imports are looked in first; None is the path itself.
        """
        key = self._key(path)
        if key not in self.by_path:
            built = self._module_of(path, name, source, near=near,
                                    file_path=file_path, root=root)
            if _stopped(built):
                return built
            self.by_path[key] = built.ok_value
        return self._bind(self.by_path[key], path, name)

    def _module_of(self, path: Path, name: str, source: str, near=None,
                   file_path=None, root=None):
        """The module one file gives: parsed, and remembered under its path only.

        No name is bound to it here: a module of the builtin directory is loaded
        without being imported, and binding its name would make a later `import`
        of that name answer this file wherever it appears.

        `near` is the file whose directory this module's own imports are looked
        for in first; None is that file's own path, which is what every module
        with a file is, and "" is a module with no directory beside it.
        """
        if path.name == GENERIC_FILE:
            return self._generic_of(path, name, file_path, root)
        if path.suffix == ".md":
            return self._generic_of_markdown(path, name, source, root)
        try:
            tree = viba_ast.parse(source)
        except SyntaxError as exc:
            return VibaProgramErr(f"cannot parse {path}: {exc}")
        return self._built(path, tree, near, name=name, file_path=file_path,
                           root=root)

    def _node_of(self, node: VObject, path: Path):
        """The module one piece of viba data gives: the data is the module.

        Nothing is parsed and nothing is serialized: data that is a module tree
        (`viba_ast.Module`) is that module, and anything else is the `__impl__`
        of a module with no definitions of its own. It is compiled where it
        stands, under the label `<viba_code>`.
        """
        data = node.data
        tree = (data if isinstance(data, viba_ast.Module)
                else viba_ast.Module(body=[viba_ast.TypeDefinition(RET_NAME, data)]))
        return self._built(path, tree, "", name=CODE_LABEL)

    def _built(self, path: Path, tree, near, name="", file_path=None, root=None):
        """The module a parse tree gives, remembered under its path only.

        The tree is already parsed (or already built): this is where the two
        sides — the text one file gives, and the viba data a node carries —
        meet, so both run under one set of rules. `near` is the file whose
        directory this module's own imports are looked for in first; None is
        that file's own path, which is what every module with a file is, and ""
        is a module with no directory beside it.
        """
        problem = file_environment_result_problem(tree)
        if problem is not None:
            return VibaProgramErr(f"{path}: {problem}")
        problem = file_pattern_problem(tree, path.name)
        if problem is not None:
            return VibaProgramErr(f"{path}: {problem}")
        imports = {stmt.alias or stmt.module: stmt.module
                   for stmt in tree.body if isinstance(stmt, viba_ast.Import)}
        # The module knows how to find its own imports: the descriptor/judgment layers need that
        # (they do not go through `_Runner.imported`); finding modules by file is run's call.
        # The tree parsed above is the module: one file is parsed once.
        beside = str(path) if near is None else near
        module = CustomModuleType(tree, name=name, file_path=file_path, root=root)
        module.module_environment = lambda asked, near=beside: self.imported(asked, near)
        module.imports = imports
        return Ok(module)

    def builtin_module(self, name: str):
        """The module of the builtin directory named `name`, or None when there is none.

        What sits beside `builtin.viba` (`Y.viba`, `apply.viba`,
        `sub_env_run.viba`) is part of the builtin library, so these names are
        taken from every module without an import. Its error, or None when the
        directory has no such file. Nothing is bound to the name: an `import` of
        it still finds whatever it always found.
        """
        place = BUILTIN_DIR / f"{name}.viba"
        key = self._key(place)
        if key not in self.by_path:
            source, problem = self._source(place)
            if problem is not None:
                return VibaProgramErr(problem)
            if source is None:
                return None
            built = self._module_of(place, name, source, file_path=str(place),
                                    root=str(BUILTIN_DIR))
            if _stopped(built):
                return built
            self.by_path[key] = built.ok_value
        return Ok(self.by_path[key])

    def _generic_of(self, path: Path, name: str, file_path=None, root=None):
        """The generic a `__generic__.viba` marker stands for: its directory.

        The patterns are files like any other: each is parsed by
        `_file_of`, so its own imports are its own and its own definitions
        resolve in it. `name` is what the generic was imported as, and each
        file is named under it by its order.
        """
        generic = load_generic(
            str(path.parent), name, self._source_text, self._list_files,
            lambda entry_path, entry_name, text: self._file_of(
                Path(entry_path), entry_name, text, file_path=entry_path,
                root=str(path.parent)))
        if _stopped(generic):
            return generic
        self.by_path[self._key(path)] = generic.ok_value
        return self._bind(generic.ok_value, path, name)

    def _generic_of_markdown(self, path: Path, name: str, source: str, root=None):
        """The directory a Markdown document stands for, taken as a generic.

        A document is a directory (viba/wiki/markdown.py): its sections are the
        directory's files, and when the section `__generic__.viba` is among
        them the directory is a generic, so the files are its patterns. Each
        pattern is parsed by `_file_of`, and the document's own directory is
        where their imports are looked for first.
        """
        try:
            files = markdown.files_of(source)
        except SyntaxError as exc:
            return VibaProgramErr(f"cannot parse {path}: {exc}")
        by_name = {file_name: text for file_name, text in files}

        def source_of(file_path: str):
            return by_name.get(os.path.basename(file_path))

        def listing(_directory: str):
            return Ok(sorted(by_name))

        def module_of(entry_path: str, entry_name: str, text: str):
            return self._file_of(Path(entry_path), entry_name, text,
                                 near=str(path), root=str(path.parent))

        generic = load_generic(str(path), name, source_of, listing, module_of)
        if _stopped(generic):
            return generic
        self.by_path[self._key(path)] = generic.ok_value
        return self._bind(generic.ok_value, path, name)

    def _source_text(self, file_path: str):
        """One file's text for the generic loader: None when there is none."""
        source, _problem = self._source(Path(file_path))
        return source

    def _list_files(self, directory: str):
        """The names directly inside a directory, or why they cannot be taken."""
        if self.list_files is not None:
            try:
                names = self.list_files(directory)
            except FileNotFoundError:
                return VibaProgramErr(f"cannot take {directory}: no such directory")
            except Exception as exc:            # the host's business, reported
                return VibaProgramErr(f"list_files({directory}) raised {exc!r}")
            if names is None:
                return VibaProgramErr(f"cannot take {directory}: no such directory")
            if not isinstance(names, (list, tuple)):
                return VibaProgramErr(
                    f"list_files({directory}) answered {type(names).__name__}, "
                    f"not the names inside it")
            return Ok([str(one) for one in names])
        if self.get_file is not None:
            return VibaProgramErr(
                f"cannot take {directory}: a host that serves the files itself "
                f"serves the names inside a directory too (list_files)")
        try:
            return Ok(os.listdir(directory))
        except OSError as exc:
            return VibaProgramErr(f"cannot take {directory}: {exc}")

    def _bind(self, module, path: Path, name: str):
        self.by_name[name] = module
        self.path_of[name] = str(path)
        return Ok(module)

    def imported(self, name: str, near: Optional[str], paths=None):
        """The module `name`: loaded, or found next to `near`, or on the path.

        `paths` is the search path to use; None is this run's own
        (`Environment.viba_path`). A run-time `__import__` may be given an
        environment of its own, and that environment's path is the one it looks
        through (`viba/exec/viba-interpreter.md`, the section on `__import__`).
        """
        if name in self.by_name:
            return Ok(self.by_name[name])
        for base in self._bases(near, paths):
            found = self._in_base(base, name)
            if found is not None:
                return found
        where = f"next to {near} and on VIBA_PATH" if near else "on VIBA_PATH"
        return VibaProgramErr(f"module {name!r} not found ({where})")

    def _bases(self, near: Optional[str], paths=None) -> list:
        """The directories a name is looked for in, in order: the directory of
        the file that gave the import first, then VIBA_PATH in order, then the
        builtin directory (`BUILTIN_DIR`) and the directory of the `builtin.`
        names (`BUILTIN_CONCEPT_DIR`). The same directory twice is asked once.

        `paths` is the VIBA_PATH to take; None is this run's own.
        """
        bases = []
        if near:
            parent = Path(near).parent
            # A section of a document is a virtual path under the document file:
            # its imports look in the document, not in the directory the section
            # names inside it — `demo/estimate.viba` is no `demo/` beside the
            # document, and a sibling section is a section of the same document.
            parts = parent.parts
            for index in range(len(parts) - 1, -1, -1):
                if parts[index].endswith(".viba.md"):
                    parent = Path(*parts[:index + 1])
                    break
            bases.append(parent)
        bases.extend([*(self.paths if paths is None else paths),
                      BUILTIN_DIR, BUILTIN_CONCEPT_DIR])
        out = []
        for base in bases:
            if base not in out:
                out.append(base)
        return out

    def _in_base(self, base: Path, name: str):
        """The module `name` under `base`, or None when it is not there.

        A directory may be written as one Markdown document — `<dir>.viba.md`,
        its sections are the directory's files (`viba/wiki/markdown.py`). The
        document wins over the directory: a file of `<dir>/` is not read when
        the document is there, and a name inside it comes from its sections.
        """
        parts = name.split(".")
        if base.name.endswith(".viba.md"):
            # The base is a document standing for a directory: its sections are
            # the directory's files, so a file in it imports its siblings by
            # their names (`viba/wiki/markdown.py`).
            sections, problem = self._sections(base)
            if problem is not None:
                return VibaProgramErr(problem)
            if sections is None:
                return None
            # The document stands for the directory it is named after: the name
            # takes that directory's own name first, and the rest is the file
            # inside it — `demo/estimate.viba` for `stable_val.demo.estimate`.
            stem = base.name[: -len(".viba.md")]
            rest = parts[1:] if parts and parts[0] == stem else parts
            section = "/".join(rest) + ".viba"
            if not rest or section not in sections:
                return None
            return self._module_of_section(base, section, sections[section],
                                           name, base)
        # The nearest directory whose document holds the name: the document may
        # write a subdirectory too — its section `b/c.viba` is the module
        # `a.b.c` — and a subdirectory of sections carrying `__generic__.viba`
        # is a generic. The document replaces the directory it stands for, so
        # the first one found decides: when it does not hold the name, the name
        # is not there, and the farther documents are not asked.
        for count in range(len(parts) - 1, -1, -1):
            directory = base.joinpath(*parts[:count])
            document = Path(f"{directory}.viba.md")
            sections, problem = self._sections(document)
            if problem is not None:
                return VibaProgramErr(problem)
            if sections is None:
                continue
            rest = "/".join(parts[count:])
            if f"{rest}/{GENERIC_FILE}" in sections:
                return self._generic_in_document(document, rest, name, sections)
            section = f"{rest}.viba"
            if section not in sections:
                return None             # the document is the directory: not here
            return self._module_of_section(document, section, sections[section],
                                           name, base)
        rel = base.joinpath(*parts)
        # The module file, its own document (a directory's other form), the
        # directory itself, and one file named with the dots.
        places = []
        for place in (Path(f"{rel}.viba"), Path(f"{rel}.viba.md"),
                      rel / GENERIC_FILE, base / f"{name}.viba",
                      base / f"{name}.viba.md"):
            if place not in places:
                places.append(place)
        for place in places:
            cached = self.by_path.get(self._key(place))
            if cached is not None:
                return self._bind(cached, place, name)
            source, problem = self._source(place)
            if problem is not None:
                return VibaProgramErr(problem)
            if source is None:
                continue                # no file here: the next place
            if place.name.endswith(".viba.md"):
                sections, problem = self._sections(place, source)
                if problem is not None:
                    return VibaProgramErr(problem)
                if GENERIC_FILE not in sections:
                    return None         # a directory's document, and no generic
            return self._file_of(place, name, source, file_path=str(place),
                                 root=str(base))
        return None

    def _sections(self, document: Path, source: Optional[str] = None):
        """(name -> text) of a document, None when there is no such file, and
        the problem when it is there and cannot be read."""
        key = self._key(document)
        cached = self.documents.get(key)
        if cached is not None:
            return cached, None
        if source is None:
            source, problem = self._source(document)
            if problem is not None:
                return None, problem
            if source is None:
                return None, None
        try:
            sections = {name: text for name, text in markdown.files_of(source)}
        except SyntaxError as exc:
            return None, f"cannot parse {document}: {exc}"
        self.documents[key] = sections
        return sections, None

    def _generic_in_document(self, document: Path, prefix: str, name: str,
                             sections):
        """The generic a document's sections give: the directory `prefix` in it.

        The same generic a directory of those files would give: the section
        `prefix/__generic__.viba` is the marker, and the sections directly under
        `prefix/` are its pattern files.
        """
        inside = {}
        for file_name, text in sections.items():
            if not file_name.startswith(f"{prefix}/"):
                continue
            one = file_name[len(prefix) + 1:]
            if "/" in one:
                continue                # a directory deeper: not a pattern file
            inside[one] = text
        if GENERIC_FILE not in inside:
            return None

        def source_of(file_path: str):
            return inside.get(os.path.basename(file_path))

        def listing(_directory: str):
            return Ok(sorted(inside))

        def module_of(entry_path: str, entry_name: str, text: str):
            return self._file_of(Path(entry_path), entry_name, text,
                                 near=str(document), root=str(document.parent))

        virtual = Path(document) / prefix
        generic = load_generic(str(virtual), name, source_of, listing, module_of)
        if _stopped(generic):
            return generic
        self.by_path[self._key(virtual)] = generic.ok_value
        return self._bind(generic.ok_value, virtual, name)

    def _module_of_section(self, document: Path, section: str, text: str,
                           name: str, base: Path):
        """One file of a document, taken as the module `name`: a virtual path
        `<document>/<section>`, so its key is its own and its imports look in
        the directory the document stands for."""
        virtual = Path(document) / section
        cached = self.by_path.get(self._key(virtual))
        if cached is not None:
            return self._bind(cached, virtual, name)
        # The section's imports look in the directory the document stands for —
        # the document's own — not in the subdirectory the section names inside
        # it: `demo/estimate.viba` is no directory `demo/` beside the document.
        return self._file_of(virtual, name, text, file_path=str(document),
                             root=str(base), near=str(document))


def _stack(runner: _Runner) -> Stack:
    """The calls running now, outermost first: each frame is a call site.

    A frame is the file a call appears in and the line it is on, so the
    second frame of a chain is the call that entered the second module, spelled
    in the first one's file. The outermost frame is the main file itself, which
    no one called: its line is 0.
    """
    frames: Stack = []
    for index, entry in enumerate(runner.running):
        file, at = entry[3], entry[4]
        if index == 0:
            frames.append(Frame(file or "", 0))
        else:
            frames.append(Frame(runner.running[index - 1][3] or "", at or 0))
    return frames


def _run_module(runner: _Runner, module: ModuleType, environ: Environment,
               name: str, file: Optional[str], args=None, members=None,
               bindings=(), passes_environ=False, at: int = 0,
               give_environ=False, driving=False) -> Result:

    """The module as a function: the environment in, `__impl__` out.

    A module that declares `__decl__` is called with its parameters as well; `args`
    is the product they were given as. A `$env Env` parameter among them is the
    environment the module takes as `args.env` (`args = __get_args__ << __decl__`).

    A module whose `__decl__` gives no `$env Env` parameter was handed the
    environment as a piece of its own (`passes_environ`): it is no member of this
    call, and the call this module's body answers wants it — so it is given to
    that call below, in this module's own activation, where the body's own names
    still stand for what the caller gave.

    A module that is one piece of viba data rather than a program was handed the
    environment it runs with (`give_environ`): the call it answers never had an
    environment cut off from it, so this run is the one that gives it one. Same
    place, same rule; the difference is where the call came from.

    The module the host runs has no caller to give its arguments, so the
    environment it is handed is the only member of that product.

    The storage path a module runs under is where the host's steps are handed an
    environment, so two activations under one path cannot be told apart. No two module calls may share one — the caller gives each call
    a sub-environment of its own.

    A call that is too deep is not made on the caller's stack. The chain of
    environments is the stack the interpreter is inside, and a module that asks
    (`try_compact`) stops the run where that chain gets too long: the calls
    running now are taken off the stack into the run's work list and made again
    from there, one at a time (`_driven`). `driving` says a call is being made
    that way, so it does not start a work list of its own.
    """

    def stopped(result):
        """A stopped result, carrying the chain it happened in (the first stamp
        wins: the innermost call is the one that knows)."""
        if isinstance(result, VibaProgramErr) and not result.stack:
            result.stack = _stack(runner)
        return result

    def the_value() -> Result:
        """What the module's body answers, environment given and finished."""
        activation = _Activation(runner, module, environ, name, file, args,
                                 members=members, bindings=bindings)
        # The body's own chain is left unfinished: a call it answers may still be
        # waiting for the environment, which is given to it below.
        value = stopped(_taking_a_design(
            lambda: activation.evaluate(ret.body, (), finish=False)))
        if not _stopped(value) and isinstance(value.ok_value, (_Pending, _DynCall)):
            current = value.ok_value
            if isinstance(current, _DynCall):
                # A call whose name is data: its environment either appears on
                # the chain or it is a closure, and `_finish_dyn` says which. A
                # module that is one piece of data gives it the environment this
                # run has; a module in the source leaves it a closure.
                value = stopped(activation._finish_dyn(
                    current, environ if give_environ else None))
            else:
                pending = current
                if (passes_environ or give_environ) and pending.takes_environ():
                    # This module's `__decl__` gives no `$env Env` parameter: the environment
                    # it was given is not one of its members, and the call its body answers is
                    # the one that still wants it — `apply << f << args << env` is
                    # `f << 1 << 2 << env`.
                    handed = environ
                    if pending.kind == "module" and pending.declares_environ():
                        # That call is a module that gives `$env Env`, so the environment it
                        # is handed is the one it runs in — and this call is running in ours.
                        # It gets one of its own, named by the module it is spelled as (the
                        # same rule that gives a module with no `$env Env` its own).
                        handed = sub_env(environ, pending.source)
                    given = pending.give(ENVIRON_TAG, _Host(handed))
                    if _stopped(given):
                        return stopped(given)
                    pending = given.ok_value
                value = stopped(activation._finish(pending))
            if not _stopped(value) and (isinstance(value.ok_value, _HostFunction)
                                        or not isinstance(value.ok_value,
                                                          (_VibaData, _Host))):
                value = stopped(VibaProgramErr(
                    f"{name}.{RET_NAME} is a function still waiting for arguments"))
        if _stopped(value):
            return value
        answer = _argument_value(value.ok_value)
        runner.done[path] = (name, answer)
        return Ok(answer)

    if file is None:
        file = runner.path_of.get(name)     # a module called through an import
    ret = _definition(module, RET_NAME)
    if ret is None:
        return stopped(VibaProgramErr(
            f"module {name!r} has no {RET_NAME}: it is design, not a program"))
    params, problem = _module_params(module)
    if problem is not None:
        return stopped(VibaProgramErr(f"module {name!r}: {problem}"))
    if members is None:
        members = [(ENVIRON_TAG, _Host(environ))]
    if args is None:
        args = _VibaData(viba_data(None))
    path = _storage_path(environ)
    signature = _call_signature(members)
    for seen, running_name, running_signature, _file, _at in runner.running:
        if seen == path:
            return stopped(VibaProgramErr(
                f"the storage path {path!r} is already running a call, so {name!r} "
                f"cannot run there too: give each module call a sub-environment of "
                f"its own (args.env.sub_env << args.env << ...)"))
        if running_name == name and running_signature == signature:
            return stopped(VibaProgramErr(
                f"module {name!r} is already running with the same arguments: "
                f"a module call cycle"))
    if path in runner.held_paths:
        # The call at this path is not running: it is waiting on the work list,
        # which is where a call that got too deep was put. Running here too would
        # be two calls at one path, which is the mistake the check above reports.
        return stopped(VibaProgramErr(
            f"the storage path {path!r} is already running a call, so {name!r} "
            f"cannot run there too: give each module call a sub-environment of "
            f"its own (args.env.sub_env << args.env << ...)"))
    if path in runner.done:
        answered_as, answered = runner.done[path]
        if answered_as == name:
            # One storage path, one module: the same sub-computation asked a second time, so
            # hand back the answer it gave.
            return Ok(answered)
        return stopped(VibaProgramErr(
            f"module {name!r} was handed the storage path {path!r}, which "
            f"another module call already used: give each module call a "
            f"sub-environment of its own (args.env.sub_env << args.env << ...)"))

    def call_here() -> Result:
        """The call itself: it is running for as long as its body is."""
        call = _ResumableCall(runner, module, environ, name, file, args, members,
                              bindings, passes_environ, give_environ, at)
        runner.running.append((path, name, signature, file, at))
        runner.running_calls.append(call)
        try:
            return the_value()
        finally:
            runner.running.pop()
            runner.running_calls.pop()

    if driving or runner.running:
        # A call inside another one, or a call the work list is making: the stack
        # it is in is the one it was entered with, so it keeps its own entry there.
        return call_here()
    # The run's own call. It is no call inside another one, so it holds no entry
    # of its own here: the work list is worked off first and this call is made
    # again at the end of it (`_driven`), which is what puts it on the stack.
    call = _ResumableCall(runner, module, environ, name, file, args, members,
                          bindings, passes_environ, give_environ, at)
    token = _CURRENT_RUN.set(runner)
    try:
        return _driven(runner, call)
    finally:
        _CURRENT_RUN.reset(token)


def _hold(runner: _Runner, tasks) -> None:
    """Put a chain of calls back on the work list, outermost first, once each.

    A call waiting there is not running, so the path check does not see it, and
    `held_paths` is what keeps both "one call per storage path" and the work list
    itself from growing with every replay.
    """
    for task in tasks:
        path = task.current_env_path
        if path in runner.held_paths:
            continue
        runner.global_resumable_stack.append(task)
        runner.held_paths[path] = task


def _driven(runner: _Runner, own: _ResumableCall) -> Result:
    """Work the run's work list off first, then make the run's own call again.

    The work list is `runner.global_resumable_stack`: calls that were taken off
    the system stack when the chain of environments got too long (`try_compact`).
    The interpreter always takes the innermost call off it and makes it at this
    Python depth — that is what keeps the system stack from growing with the
    recursion. A call that gets too deep again hands its own chain back
    (`_Compact`), and what was answered in the meantime is not made again: a
    call's answer is kept under the data path it ran at (`_Runner.done`), so a
    replay of a module body finds every call below it already answered.

    When the list is empty, the run's own call is made again the same way — every
    call below it is answered by then — and what it answers is what the run
    answers. Its chain heads the chain a compaction hands back, so it is taken
    out of that chain and kept as the call this loop ends on.
    """
    stack = runner.global_resumable_stack
    root = get_root(own.environ)
    # The run's own call is made where the run was handed an environment: nothing
    # was taken off the stack yet, so there is nothing to take back. A call that a
    # compaction put back starts from the environment its data path stands for
    # (`restored`), which is short again.
    # The run's own call starts where it was handed an environment, with the limit
    # as the only rule (`compacted_chain_length` is 0 there). Every replay starts
    # from the short chain its data path stands for, and that is the chain
    # `try_compact` measures from (`runner.compacted_chain_length`).
    own_environ = own.environ
    while True:
        while stack:
            task = stack.pop()
            runner.held_paths.pop(task.current_env_path, None)
            task_environ = task.restored(root)
            runner.compacted_chain_length = env_chain_length(task_environ)
            try:
                result = task.run(task_environ)
            except _Compact as compact:
                _hold(runner, compact.tasks)
                continue
            if _stopped(result):
                return result
        try:
            return own.run(own_environ)
        except _Compact as compact:
            own_path = own.current_env_path
            rest = []
            for task in compact.tasks:
                if task.current_env_path == own_path:
                    own = task          # this call again, as this chain has it
                else:
                    rest.append(task)
            _hold(runner, rest)
            own_environ = own.restored(root)
            runner.compacted_chain_length = env_chain_length(own_environ)


def _call_signature(members) -> tuple:
    """What a call's arguments are, as one comparable thing.

    The same path twice is the same call; this is what tells a call that made
    no progress from one that did — a module running with the same arguments
    again has the same inputs it already has. The environment is not one of
    those inputs: it is the path the call runs at, which the path guard already
    answers, so two calls that differ only in the environment they were handed
    are the same call with the same arguments.
    """
    if not members:
        return ()
    return tuple(_signature_of(value) for _tag, value in members
                 if not _is_environ_value(value))


def _signature_of(value) -> str:
    """One argument, spelled the same way every time."""
    if isinstance(value, _VibaData):
        return viba_ast.unparse_type(value.node.data)
    return type(value).__name__


def _module_name_of(module) -> str:
    """The name a module was loaded as (`foo.bar`), or "" when it records none.

    It is what a step of that module is asked under and what its whole name starts
    with (`CustomModuleType.name`).
    """
    return getattr(module, "name", "")


def _module_path_of_name(name: str) -> str:
    """A module name taken as a path: `foo.bar` is `/foo/bar`."""
    return "/" + name.replace(".", "/") if name else ""


def _module_path_of(module) -> str:
    """The path of the module a step is declared in, as that module records it.

    The module knows where it came from — the file it was taken from and the search
    root it was found under — so this is that, taken as one string
    (`CustomModuleType.module_path`); a module that records none of it answers the
    empty string rather than a guess (viba/exec/viba-interpreter.md).
    """
    return getattr(module, "module_path", "")


def _storage_path(environ: Environment) -> str:
    """The path the host is handed for this environment."""
    storage = getattr(environ, "storage", None)
    return getattr(storage, "cur_storage_path", "") if storage else ""


def _ends_with_name(environ: Environment, name: str) -> bool:
    """Whether this environment's data path already ends in that name."""
    path = _storage_path(environ)
    return path == name or path.endswith("/" + name)


def _module_params(module: ModuleType):
    """(params, problem) for a module's `__decl__`, or (None, None) for none.

    `__decl__` is the module taken as a function: the result first, then the
    call's parameters in source order — `__decl__ = int <- $env Env <- $a int`
    is a module answering an int, asking for an environment and an `$a`. Each
    parameter comes back as (tag, the type in the source, is the environment, argument
    slot); the slot counts arguments only, so the environment has none: giving
    it is what runs the call, it is not an argument.

    A module that runs may declare one environment parameter, tagged `$env` — or
    declare none. A call gives the environment either way: to that parameter when
    the source has it, and otherwise with a `<<` of its own, which lands in no
    parameter. Giving it is what runs the call, and it takes no argument slot.

    With that parameter the environment is one of the call's members and the body
    takes it as `args.env`. Without it the environment is no member — the body
    cannot give `args.env` — and it is handed on instead: the call this module
    answers still wants an environment, and `_run_module` gives it that one.

    A module's answer is never the environment itself — a file that gives such a
    function is refused where it is taken (`file_environment_result_problem`).
    """
    definition = _definition(module, DEF_NAME)
    if definition is None:
        return None, None
    body = definition.body
    if not isinstance(body, (viba_ast.Exponent, viba_ast.ExponentChain)):
        return None, (f"{DEF_NAME} is not a function type: {viba_ast.unparse_type(body)}")
    params = parameters_of(body)
    envs = [one for one in params if one[2]]
    if len(envs) > 1:
        return None, (f"{DEF_NAME} has {len(envs)} {ENVIRON_TAG} {ENV_TYPE} parameters: "
                      f"a module that runs takes exactly one")
    for _tag, source, _is_env, _slot in envs:
        if not names_the_environment(source):
            return None, (f"the {ENVIRON_TAG} parameter of {DEF_NAME} must be "
                          f"{ENV_TYPE}, not {viba_ast.unparse_type(source)}")
    return params, None


def _module_arg_slots(module: ModuleType):
    """(slots, problem) for a module's arguments: its `__decl__` less the
    environment parameter, which is the call's rule rather than an argument."""
    params, problem = _module_params(module)
    if problem is not None:
        return None, problem
    if params is None:
        if _definition(module, RET_NAME) is None:
            return [], None                  # design only: it never runs
        return None, (f"module has no {DEF_NAME}: a module that runs declares its "
                      f"parameters there")
    return ([(tag, source) for tag, source, is_env, _slot in params if not is_env],
            None)


def _viba_data_factors(node: VObject):
    """The factors of a product viba data, in source order."""
    data = node.data
    if isinstance(data, (viba_ast.Product, viba_ast.ProductChain)):
        return product_elements(data)
    return [data]


_MODULE_DESIGNS: dict = {}


def _module_design(module):
    """The design of a module as a function: its `__decl__`, taken once.

    A module's declaration is the type a call of it stands for; it is built the
    first time a value that refers to the module is asked for its design, and
    kept with the module, so a run does not build it again.
    """
    key = id(module)
    kept = _MODULE_DESIGNS.get(key)
    if kept is not None and kept[0] is module:
        return kept[1]
    declaration = _definition(module, DEF_NAME)
    design = (descriptor_of(AstNodeType(declaration.body, module))
              if declaration is not None else None)
    _MODULE_DESIGNS[key] = (module, design)
    return design


def _definition(module: ModuleType, name: str):
    """The definition this name stands for: the last one the source has under it."""
    found = None
    for node in module.module.body:
        if getattr(node, "name", None) == name:
            found = node
    return found


class _Activation:
    """One module running with one environment."""

    def __init__(self, runner: _Runner, module: ModuleType, environ: Environment,
                 name: str, file: Optional[str], args=None, members=None,
                 bindings=None):
        self.runner = runner
        self.module = module
        self.environ = environ
        self.name = name
        self.file = file
        self.args = args                     # argument product (`__get_args__` answers it)
        self.path = _storage_path(environ)   # the storage path this call runs on
        self.signature = _call_signature(members)   # what this call received
        # Each member this call received stays as it was handed in (each remembers the
        # module it came from): `args.a` is "the value this call received", not the value taken back out of a node
        # it was pressed into.
        #
        # An activation no caller gave arguments for (taking another module's definition, the text
        # the host hands back) receives only the environment: that product has `env` as its only
        # member, the same as a module call receives.
        self.members = members if members is not None else [(ENVIRON_TAG, _Host(environ))]
        if args is None:
            args = _VibaData(viba_data(None))
        self.args = args
        # Which part of the arguments this file's parameter names are bound to when a decision
        # picks it (viba/core/viba-pattern.md): those names hold in every evaluation here, including the one
        # inside its own definition — names the file gave elsewhere are still taken here.
        self.bindings = bindings or {}
        self.defined: dict = {}

    # ---- expressions ----

    def evaluate(self, node, scope=(), finish=True):
        """Result: the value this piece gives — or why the chain stopped: an
        `VibaProgramErr`, or a step that has no implementation anywhere here.

        A literal or a unit, a tuple, and a product whose members are values —
        `$x 1 * $y 2` is such a piece, the same spelling its type would have.
        A product's members are values (`_product`): a name in one is the value
        the name stands for, a call in one keeps the environment it is owed and
        stays a staged piece, and a type in one stays the piece the type layer
        reads. A sum is not data: which branch would it be.

        `scope` is the frames around this piece in the source; nothing binds a name
        inside an expression, so a definition's own body runs with the empty
        scope. A module a decision picked is the one exception: its parameter
        names are bound for every piece it gives (`self.bindings`), including
        the bodies of its own definitions.
        """
        if self.bindings:
            scope = (self.bindings,) + tuple(scope)
        if isinstance(node, (viba_ast.Constant, viba_ast.Nil, viba_ast.Never,
                             viba_ast.Any, viba_ast.Tuple, viba_ast.Tagged)):
            node = _substituted(node, scope)
            if (isinstance(node, viba_ast.Tagged)
                    and not self._is_type_expression(node.type)):
                # A tag over a value: the value is what it holds, so the piece
                # carries the computed value (`$val0to1 (ratio << …)` holds 0.2),
                # not the call that computed it.
                inner = self.evaluate(node.type, scope)
                if _stopped(inner):
                    return inner
                return Ok(_VibaData(_tagged_viba_data(node.tag, inner.ok_value.node),
                                    source_module=self.module))
            return Ok(_VibaData(VObject(reflect_access, self._descriptor(node), node)))
        if isinstance(node, (viba_ast.Product, viba_ast.ProductChain)):
            return self._product(node, scope)
        if isinstance(node, (viba_ast.Sum, viba_ast.SumChain)):
            return self._sum(node, scope)
        if isinstance(node, viba_ast.Partial):
            return self._apply_chain(node, scope, finish)
        if isinstance(node, viba_ast.TypeApp):
            return self._generic_application(node, scope)
        if isinstance(node, viba_ast.TypeRef):
            return self._resolve(node.name, scope)
        if isinstance(node, viba_ast.MemberTaken):
            # `a.b` is the dotted name it was: taken as a name, it takes the name path. When the
            # left side is an application, it takes the member the application picked; any
            # other left side is a value, and the member is taken from it.
            path = viba_ast.source_path(node)
            if path is not None:
                return self._resolve(path, scope)
            if isinstance(node.owner, viba_ast.TypeApp):
                return self._application_member(node, scope)
            owner = self.evaluate(node.owner, scope)
            if _stopped(owner):
                return owner
            return self._take_named_member(owner.ok_value, node.name)
        if isinstance(node, viba_ast.HintBlock):
            return VibaProgramErr("a hint block is documentation: it is not a value")
        return VibaProgramErr(f"cannot compute {type(node).__name__}")

    def _shorthand_chain(self, node, scope=()):
        """`list_obj[i]` / `dict_obj[key]`: the chain the shorthand stands for.

        A name no generic answers to is a value, and one bracket's arguments are
        the addresses: `xs[1]` is `$get_item << xs << $env nil << 1` and
        `table["k"]` is `$get_item << table << $env nil << "k"` (viba/core/viba-style.md, the
        containers section), so what it stands for is that chain, built here and
        taken the way any chain is. The environment is `nil` because this chain is
        built here: the member takes that parameter the way every call does, and
        no answer of the six is computed from it, so `nil` runs this chain where
        it stands (viba/exec/viba-interpreter.md).

        The name is taken first: a name this run can take nothing into — a name
        nothing defines, a type's name spelled where a value goes — is no taking of
        this layer's, and the stop it answers with (which names it) is the answer.
        """
        container = self._resolve(node.constructor, scope)
        if _stopped(container):
            return container
        chain = viba_ast.Partial(viba_ast.Member(GET_ITEM_TAG),
                                 viba_ast.Tagged(ENVIRON_TAG, viba_ast.Nil()))
        chain = viba_ast.Partial(chain, viba_ast.TypeRef(node.constructor))
        for argument in node.args:
            chain = viba_ast.Partial(chain, argument)
        return self._apply_chain(chain, scope)

    def _descriptor(self, node):
        return descriptor_of(AstNodeType(node, self.module))

    def _product(self, node, scope=()):
        """Evaluate a product: its members are values, and nil disappears.

        The judgment takes a product this way (`is_sub_type`): an untagged member that
        stands for a product is that product's own members, and the product unit is no
        member. So `tagged[step3_name, value3] * vars3` is the flat product of four
        members, and every one of them is taken by its tag the same way — the value is
        what its type says it is.

        A member is evaluated here: a name in it is the value the name stands for,
        so `$f args.f` holds the module and `$type func_type` runs the declaration
        echo when the product is made. Two members stay pieces: a call (it is owed
        an environment still, and giving it one is what runs it) and a type (it has
        no value, the type layer reads the piece).
        """
        kept = []
        for factor in product_elements(node):
            if _builtin_unit(factor) is NilType:
                continue
            tag, inner = _addressed(factor)
            if isinstance(inner, viba_ast.Partial):
                # A call given in a product is owed an environment still: it stays
                # the piece it is (a staged call), not a call made here.
                kept.append((tag, _VibaData(VObject(
                    reflect_access,
                    descriptor_of(AstNodeType(inner, self.module)), inner))))
                continue
            # A product's members are values: a name in one is the value the name
            # stands for, not the name as text (`$f args.f` holds the module). A
            # member that is a type has no value to compute — the type layer reads
            # the piece it is spelled as.
            value = self.evaluate(inner, scope)
            if _stopped(value) and self._is_type_expression(inner):
                kept.append((tag, _VibaData(VObject(
                    reflect_access,
                    descriptor_of(AstNodeType(inner, self.module)), inner))))
                continue
            if _stopped(value):
                return value
            answered = value.ok_value
            if _is_never(answered):
                return Ok(_never_viba_data())
            if _is_nil(answered):
                continue
            if tag is not None:
                kept.append((tag, answered))
                continue
            for member in self._inlined_members(answered):
                kept.extend(_the_members(member))
        if not kept:
            return Ok(_VibaData(viba_data(None)))
        if len(kept) == 1 and kept[0][0] is None:
            return Ok(kept[0][1])
        chain = viba_ast.ProductChain([
            viba_ast.Tagged(tag, value.node.data) if tag is not None
            else value.node.data
            for tag, value in kept])
        members = [value for _tag, value in kept]
        return Ok(_VibaData(VObject(reflect_access,
                                    descriptor_of_values(chain, self.module, members),
                                    chain),
                            members=kept))

    def _is_type_expression(self, node, seen=None) -> bool:
        """Whether this piece is a type expression rather than a value to compute.

        A type is the unit (`nil`, `never`, `Any`), a builtin type name (`int`,
        `str`, `list[int]`…), a definition that gives a type, a sum, or a product.
        A literal, a call, or a name a value is bound to is a value. `seen` keeps
        a definition chain that goes round from being followed forever.
        """
        if isinstance(node, (viba_ast.Any, viba_ast.Nil, viba_ast.Never,
                             viba_ast.Sum, viba_ast.SumChain,
                             viba_ast.Product, viba_ast.ProductChain)):
            return True
        if isinstance(node, viba_ast.Tagged):
            return self._is_type_expression(node.type, seen)
        if isinstance(node, viba_ast.TypeApp):
            return node.constructor in ("list", "set", "dict")
        if not isinstance(node, viba_ast.TypeRef):
            return False
        name = node.name
        if isinstance(BUILTIN_MODULE.lookup(name), Ok):
            return True
        definition = _definition(self.module, name)
        if definition is None:
            return False
        seen = set() if seen is None else seen
        if name in seen:
            return False
        seen.add(name)
        return self._is_type_expression(definition.body, seen)

    def _inlined_members(self, piece):
        """The members this piece contributes to the product it is a factor of.

        A piece that is a product contributes its own members — the members the
        judgment sees in a product (`is_sub_type`): the source form `A * B` is two members,
        and `A * X` where X stands for a product is that product's members after A.
        A tagged member stays one member however the source spells its value: `$x (A * B)`
        is taken out by its tag, and its value is that product.
        """
        data = piece.node.data
        if not isinstance(data, (viba_ast.Product, viba_ast.ProductChain)):
            return [piece]
        source_module = piece.source_module or self.module
        return [_VibaData(VObject(reflect_access,
                                   descriptor_of(AstNodeType(member, source_module)),
                                   member),
                          source_module=piece.source_module, bindings=piece.bindings)
                for member in product_elements(data)]

    def _sum(self, node, scope=()):
        """Evaluate a sum in the source, dropping the branches that answered never.

        A sum here is `if/else`: each branch answers either its value or never.
        The branches that answered never are the ones not taken, so they are
        dropped; what is left is the taken branch. None left means every branch
        dropped — the whole sum is never.
        """
        kept = []
        for branch in _sum_branches(node):
            if _builtin_unit(branch) is NeverType:
                continue                        # the chain head, not a branch
            value = self.evaluate(branch, scope)
            if _stopped(value):
                return value
            answered = value.ok_value
            if _is_never(answered):
                continue
            kept.append(answered)
        if not kept:
            return Ok(_never_viba_data())
        if len(kept) == 1:
            return Ok(kept[0])
        elements = [branch.node.data for branch in kept]
        chain = viba_ast.SumChain(elements)
        return Ok(_VibaData(VObject(reflect_access, self._descriptor(chain), chain)))

    def _imports(self) -> dict:
        """The file's import table: what each import binds, and the module it
        names (`import a.b as c` binds c, `import a.b` binds a.b)."""
        return {stmt.alias or stmt.module: stmt.module
                for stmt in self.module.module.body
                if isinstance(stmt, viba_ast.Import)}

    def _resolve(self, name: str, scope=()):
        bound = _in_scope(scope, name)
        if bound is not None:
            return Ok(bound)
        if name == GET_ARGS_NAME:
            # The arguments this call received: give it an environment and it answers them.
            # The deduction layer takes the same name and gets the product type of that call's
            # parameters (viba/exec/viba-interpreter.md).
            return Ok(_GetArgs(self))
        if name == IS_SUB_TYPE_VALUE_NAME:
            # The judgment, with the sub type first and the sup type second: no
            # environment is part of this call, the way `__get_args__` has none.
            return Ok(_IsSubType())
        if name == IMPORT_NAME:
            # `__import__ << env << "a.b.c"`: the module, taken while the run is
            # going, through the environment the call was given.
            return Ok(_Import(self))
        if name == DEF_NAME:
            # Taken as a type `__decl__` is the module's own function chain; taken as
            # a value it is that same chain in the source, which is what `__get_args__`
            # is given.
            definition = _definition(self.module, DEF_NAME)
            if definition is not None:
                node = definition.body
                return Ok(_VibaData(VObject(
                    reflect_access,
                    descriptor_of(AstNodeType(node, self.module)), node)))
        definition = _definition(self.module, name)
        if definition is not None:
            return self._value_of_definition(name, definition, self.module)
        bound = self._imported_name(name)
        if bound is not None:
            module_name, rest = bound
            imported = self.runner.imported(module_name, self.file)
            if _stopped(imported):
                return imported
            if rest:
                return self._member_of(imported.ok_value, module_name, rest, name)
            node = viba_ast.TypeRef(name)
            return Ok(_VibaData(VObject(
                reflect_access, descriptor_of(AstNodeType(node, self.module)), node),
                module=imported.ok_value))
        module_name = builtin_directory_name(name)
        if module_name is not None:
            # A module of the builtin directory taken as a value: the name it is,
            # resolved where it appears (`sub_env_run` among them).
            found = self.runner.builtin_module(module_name)
            if found is not None:
                if _stopped(found):
                    return found
                node = viba_ast.TypeRef(name)
                return Ok(_VibaData(VObject(
                    reflect_access, descriptor_of(AstNodeType(node, self.module)), node),
                    module=found.ok_value))
        member = self._runtime_module_member(name, scope)
        if member is not None:
            return member
        member = self._tagged_member(name, scope)
        if member is not None:
            return member
        builtin = self._builtin_member(name)
        if builtin is not None:
            return builtin
        builtin = self._builtin_bare_member(name)
        if builtin is not None:
            return builtin
        member = self._environment_member(name, scope)
        if member is not None:
            return member
        return VibaProgramErr(f"no definition named {name!r} in module {self.name!r}")

    def _runtime_module_member(self, name: str, scope=()):
        """`d.Target`: a definition of the module a run-time import answered.

        `d` is the name the program bound the module to (`d = __import__ << …`),
        and `d.Target` is what that module defines under `Target` — taken as a
        value here, and as the call it stands for when it heads a chain
        (`_member_target`). None when the head is no module a run-time import
        answered, so the name is taken the way it always was.
        """
        found = self._runtime_module_at(name, scope)
        if found is None:
            return None
        if _stopped(found):
            return found
        module, rest = found.ok_value
        if isinstance(module.module, GenericModuleType):
            # A generic is no name space: its files answer applications, and a
            # member is taken of the file one application picks (`d[T].X`).
            return VibaProgramErr(
                f"{module.name!r} is a generic: a member is taken of an "
                f"application ({module.name}[T].{rest})")
        return self._member_of(module.module, module.name, rest, name)

    def _runtime_module_at(self, name: str, scope=()):
        """(the module, the member name) when the head of `name` is one.

        `Ok` of that pair, a stop when the head is a definition that did not
        answer — the name is then that stop's business — and None when the head
        is no such name, so the caller takes the name the way it always did.
        """
        head, dot, rest = name.rpartition(".")
        if not dot or not head:
            return None
        if _definition(self.module, head) is None:
            return None       # no definition to answer it: not a module, not a stop
        value = self._resolve(head, scope)
        if _stopped(value):
            return value
        if not isinstance(value.ok_value, _ImportedModule):
            return None
        return Ok((value.ok_value, rest))

    def _tagged_member(self, name: str, scope=()):
        """`args.a`: the `$a` member of a product this module names.

        A dotted name is a member of an imported module (`demo.print`), which is
        settled before this; when the head is not an import, it is the tag of a
        member of the product the head stands for — the arguments of the call
        among them (`args.a`). None when the head is no such value, so the
        caller reports the name the way it always did.
        """
        head, dot, tag = name.rpartition(".")
        if not dot or not head:
            return None
        value = self._resolve(head, scope)
        if _stopped(value) or not isinstance(value.ok_value, _VibaData):
            return None
        wanted = "$" + tag
        if value.ok_value is self.args:
            given = self._as_given(wanted)
            if given is not None:
                return Ok(given)
            if wanted == ENVIRON_TAG and not self.declares_environ():
                # The environment is no member of a call whose `__decl__` gives no
                # `$env Env` parameter: it runs that call instead of entering it.
                return VibaProgramErr(
                    f"module {self.name!r} declares no {ENVIRON_TAG} {ENV_TYPE} "
                    f"parameter: its body cannot use args.env")
        for factor in _viba_data_factors(value.ok_value.node):
            if isinstance(factor, viba_ast.Tagged) and factor.tag == wanted:
                member = _member_under_tag(value.ok_value, wanted)
                if member is not None:
                    return Ok(member)
        module = self._module_named_by(value.ok_value)
        if module is not None:
            if _stopped(module):
                return module
            return self._member_of(module.ok_value, value.ok_value.node.data.name,
                                   tag, name)
        if tag == DEF_NAME:
            declaration = self._function_declaration(value.ok_value)
            if declaration is not None:
                return Ok(declaration)
        return VibaProgramErr(f"{head!r} has no member tagged {wanted!r}")

    def _function_declaration(self, value):
        """The declaration chain of a function value, or None when it is no function.

        A function value says which function it is (`VibaFunction`): its
        declaration is that definition's chain — for a builtin operator the
        member's own signature — taken the way a module's `__decl__` is, as one
        type piece. A value that is no function, or whose definition has no chain
        in the source, answers None.
        """
        if not isinstance(value, _VibaData):
            return None
        function = value.node.function
        if not isinstance(function, VibaFunction):
            # A function type taken as a value is its own declaration: `add` is
            # the builtin member's chain, and the chain is what a reader records.
            if isinstance(value.node.data, (viba_ast.Exponent,
                                            viba_ast.ExponentChain)):
                return value
            return None
        module = function.module
        operator = getattr(module, "operator", None)
        if operator is not None:
            body = operator(function.name)
        else:
            definition = _definition(module, function.name)
            body = definition.body if definition is not None else None
        if not isinstance(body, (viba_ast.Exponent, viba_ast.ExponentChain)):
            return None
        given = [tag for tag, _kept in (value.given or [])]
        if given:
            # A closure: the declaration is what giving it the kept arguments left
            # — the slots already given are gone from the chain, and what they were
            # given is written beside it.
            body = _remaining_chain(body, given)
            for hint in _binding_hints(value.given):
                body = viba_ast.Exponent(body, viba_ast.HintBlock(hint))
        return _VibaData(VObject(reflect_access,
                                 descriptor_of(AstNodeType(body, module)),
                                 body),
                         source_module=module)

    def _imported_name(self, name: str):
        """(module name, rest) when `name` is given through an import."""
        imports = self._imports()
        if name in imports:
            return imports[name], ""
        for prefix in sorted(imports, key=len, reverse=True):
            if name.startswith(prefix + "."):
                return imports[prefix], name[len(prefix) + 1:]
        return None

    def _defined(self, name: str, definition):
        """The value this definition stands for, computed once.

        A definition that is asked for while it is still being computed is a
        definition that goes round: one file's definitions may not form a cycle,
        so this is a program error — recursion is what two files do, and it is
        the module call that carries it (viba/exec/viba-interpreter.md).
        """
        if name in self.defined:
            return self.defined[name]
        mine = (self.name, name, self.signature)
        if mine in self.runner.computing:
            return VibaProgramErr(self._goes_round(name))
        self.runner.computing.append(mine)
        try:
            value = self._compute(name, definition)
        finally:
            self.runner.computing.pop()
        self.defined[name] = value
        return value

    def _goes_round(self, name: str) -> str:
        """What went round, as the path that came back to `name`.

        Inside one file this is the rule: a file's own definitions may not form
        a cycle, which is why a file alone cannot recurse. Across files the
        design is left alone — two files may call each other — but a run that
        comes back to a definition still being computed has nowhere to stop, so
        it is reported rather than left to the interpreter's own stack.
        """
        mine = (self.name, name, self.signature)
        path = self.runner.computing[self.runner.computing.index(mine):] + [mine]
        # The same module with the same arguments still computing means no progress: one file's
        # definitions may not go round. Two **different** modules taking from each other is "the run
        # came back to where it started"; calls differing only in arguments are two calls, not a
        # cycle (that is how a fixed point unfolds).
        if len({module for module, _defined, _signature in path}) == 1:
            source = " -> ".join(defined for _module, defined, _signature in path)
            return (f"{source}: one file's definitions may not go round — "
                    f"recursion takes two files")
        source = " -> ".join(f"{module}.{defined.split('.')[-1]}"
                              for module, defined, _signature in path)
        return f"{source}: the run came back to where it started"

    def _compute(self, name: str, definition):
        # A function name does not come through here: taken as a value it is the closure it stands
        # for (see `_value_of_definition`), taken as a chain head it is a call (see `_pending_of`).
        return self.evaluate(definition.body)

    def _member_of(self, module, module_name: str, rest: str, source: str = ""):
        """`demo.print`: a member of an imported module, taken as a value.

        `rest` may go deeper than one name: a module holds definitions and
        modules of its own (`foo.bar.foobar`), and a member is taken the way the
        module spells it — the first name first, the rest from what that name
        answers. The value is computed in the module the definition belongs to
        (that is where its own names resolve), while a closure made of it is
        spelled the way the caller gave it.
        """
        first, dot, more = rest.partition(".")
        definition = _definition(module, first)
        if definition is None:
            # A module of its own (`import bar` inside the module): the name is
            # that module when it is imported here.
            imported = self._nested_module(module, first)
            if imported is None:
                return VibaProgramErr(f"module {module_name!r} has no {rest!r}")
            if _stopped(imported):
                return imported
            if not dot:
                return Ok(self._module_value(imported.ok_value, first, module))
            return self._member_of(imported.ok_value,
                                   getattr(imported.ok_value, "name", first),
                                   more, source)
        if first == DEF_NAME:
            # The declaration is not a call to make: it is the chain the module
            # declares, spelled the way that module spells it.
            node = definition.body
            value = Ok(_VibaData(VObject(
                reflect_access,
                descriptor_of(AstNodeType(node, module)), node), source_module=module))
        else:
            other = _Activation(self.runner, module, self.environ, module_name,
                                self.runner.path_of.get(module_name))
            value = other._value_of_definition(first, definition, module,
                                               source_module=self.module,
                                               source=source or first)
        if not dot:
            return value
        if _stopped(value):
            return value
        return self._take_named_member(value.ok_value, more, source)

    def _module_value(self, module, name: str, source_module):
        """A module taken as a value: the name it is, spelled where it is spelled.

        A member that is a module (`foo.bar` with `bar` imported inside `foo`)
        stands for that module, the same value `import` hands over; the module it
        was spelled in travels with it, so the name resolves where it was written.
        """
        node = viba_ast.TypeRef(name)
        return _VibaData(VObject(
            reflect_access,
            descriptor_of(AstNodeType(node, source_module)), node), module=module)

    def _take_named_member(self, value, rest: str, source: str = ""):
        """`rest` taken from a value: a tagged member, or a module's own name."""
        first, dot, more = rest.partition(".")
        tag = "$" + first
        if isinstance(value, _VibaData):
            for factor in _viba_data_factors(value.node):
                if isinstance(factor, viba_ast.Tagged) and factor.tag == tag:
                    member = _member_under_tag(value, tag)
                    if member is not None:
                        if not dot:
                            return Ok(member)
                        return self._take_named_member(member, more, source)
            module = self._module_named_by(value)
            if module is not None:
                if _stopped(module):
                    return module
                return self._member_of(module.ok_value, value.node.data.name,
                                       rest, source)
            if first == DEF_NAME:
                declaration = self._function_declaration(value)
                if declaration is not None:
                    return Ok(declaration)
        return VibaProgramErr(f"no member {rest!r} to take from it")

    def _nested_module(self, module, name: str):
        """The module `name` inside `module` when that module imports it, else None."""
        imports = {stmt.alias or stmt.module: stmt.module
                   for stmt in module.module.body
                   if isinstance(stmt, viba_ast.Import)}
        if name not in imports:
            return None
        return self.runner.imported(imports[name], getattr(module, "file_path", None))

    def _application_member(self, node, scope=()):
        """`g[T].value`: take a member of the file that application picked.

        A generic application answers the chosen file itself (module semantics), so taking a
        member is taking one of its definitions in that file; a parameter a `pattern` line
        pulled out still holds in its own module, so this taking is done in an activation
        carrying those bindings (viba/core/viba-pattern.md).
        """
        source, modules, parts = self._application_piece(node.owner, scope)
        decision, _host_name = self._application_decision(source, modules, parts, scope)
        if _stopped(decision):
            return decision
        chosen = decision.ok_value
        if chosen is None:
            return VibaProgramErr(f"cannot compute {type(node.owner).__name__}")
        definition = _definition(chosen.module, node.name)
        if definition is None:
            return VibaProgramErr(
                f"module {chosen.entry.name!r} has no {node.name!r}")
        # The activation this definition stands for carries the bindings the decision pulled out: a
        # `pattern` name the file gave still means the call site's argument, inside its own
        # definition (viba/core/viba-pattern.md).
        other = _Activation(self.runner, chosen.module, self.environ,
                            chosen.entry.name, chosen.entry.path,
                            bindings=self._generic_bindings(chosen))
        # The name the member is spelled under is the one the caller gave: the
        # arguments a decision bound are put in, so `g[f, f].value` names the
        # parts the call site handed over, not the parameter names.
        source = viba_ast.MemberTaken(source, node.name)
        return other._value_of_definition(
            node.name, definition, chosen.module, source_module=self.module,
            source=source)

    def _application_member_target(self, node, scope=()):
        """`g[T].type` at a chain head: a definition of the chosen file, and that chain is
        this step's call."""
        source, modules, parts = self._application_piece(node.owner, scope)
        decision, host_name = self._application_decision(source, modules, parts, scope)
        if _stopped(decision):
            return decision
        chosen = decision.ok_value
        if chosen is None:
            return None
        definition = _definition(chosen.module, node.name)
        if definition is None:
            return VibaProgramErr(
                f"module {chosen.entry.name!r} has no {node.name!r}")
        body = _substituted(definition.body, (self._generic_bindings(chosen),))
        if not isinstance(body, (viba_ast.Exponent, viba_ast.ExponentChain)):
            return None                     # the member is a value: this name is not a call
        source_name = f"{_one_line(node.owner)}.{node.name}"
        # The implementation is looked up under the generic's own name (as in
        # `_generic_target`); the name in the source goes only into errors and messages.
        return self._func_pending(node, source_name, chosen.module, body,
                                  host_name, source_module=self.module)

    def _value_of_definition(self, name, definition, owner_module, source_module=None,
                             source=None):
        """A name taken as a value: a function is the closure it stands for, which
        is spelled as the name itself. Everything else is its body, computed.

        `name` is the local definition (the name this module knows it by, which
        is also how the cycle guard counts it); `source` is how the caller spelled
        it, which is what a closure made of it says.
        """
        source_module = source_module or self.module
        body = definition.body
        if isinstance(body, (viba_ast.Exponent, viba_ast.ExponentChain)):
            node = (source if isinstance(source, viba_ast.AST)
                    else viba_ast.TypeRef(source or name))
            # This value *is* the function: `owner_module` is the module that
            # defines it, whichever file the caller spelled the name in. What
            # carries that is the value itself (a `VibaFunction`), not the text.
            return Ok(_VibaData(VObject(
                reflect_access, descriptor_of(AstNodeType(node, source_module)), node,
                function=VibaFunction(definition.name, owner_module)),
                source_module=source_module))
        return self._defined(name, definition)

    def declares_environ(self) -> bool:
        """Whether this module's `__decl__` gives a `$env Env` parameter.

        With it the environment is a member of the call and the body uses it as
        `args.env`; without it the environment ran the call and is no member.
        """
        params, _problem = _module_params(self.module)
        return any(is_env for _tag, _source, is_env, _slot in (params or []))

    def _as_given(self, tag):
        """This call's member with that tag, exactly as it was given — or None.

        The arguments this call received are kept as they came in, each
        remembering the module its name appears in; the member is that very
        value, handed back as it is, and wrapping it again would lose that.
        """
        for member_tag, member in self.members:
            if member_tag == tag:
                return member
        return None

    def _in_container(self, container, asked):
        """Whether the piece is in the container: an element, or a key for a dict.

        `container` is the value the chain asks about and `asked` is the piece to
        look for. A list, a set and a tuple hold elements, so the answer is
        whether one of them is spelled the way that piece is; a dict holds keys,
        and the key is the string the protocol hands keys over as. Anything else
        is a program error: the piece named is not a container, this is no viba
        data, or a dict was asked about something that is no key.
        """
        if not isinstance(container, _VibaData) or not isinstance(asked, _VibaData):
            return VibaProgramErr(
                "an element is looked for in viba data, and this is no viba data")
        node = container.node
        unfolded = reflect_access.unfold(node.descriptor)
        kind = reflect_access.container_kind(unfolded)
        if kind == "dict":
            key = _symbol_text(asked)
            if key is None:
                return VibaProgramErr(
                    "a dict holds keys, and a key is the string the protocol "
                    "hands keys over as")
            return Ok(_VibaData(viba_data(key in node.keys())))
        if kind in ("list", "set") or unfolded.kind == TUPLE:
            wanted = viba_ast.unparse_type(asked.node.data)
            found = any(viba_ast.unparse_type(one.data) == wanted for one in node)
            return Ok(_VibaData(viba_data(found)))
        return VibaProgramErr(
            "`$in` asks about a list, a set, a tuple or a dict, and this is "
            "none of them")

    def _first_case_index(self, arguments, func_arg_types):
        """`$first_case_index`: the first case whose parameter product type
        takes the arguments, or a `DispatchError`. The argument product is the
        module call's own, environment included; the environment is no argument
        of a case, so it is left out of the product the judgment sees."""
        from viba.is_sub_type import is_sub_type
        if not isinstance(arguments, _VibaData) or not isinstance(func_arg_types, _VibaData):
            return VibaProgramErr(
                "$first_case_index takes the arguments and a list of case types")

        def descriptor_of_member(member):
            descriptor = getattr(member, "descriptor", None)
            if descriptor is None:
                descriptor = getattr(getattr(member, "node", None), "descriptor", None)
            return getattr(descriptor, "resolvable_type", None)

        member_types = [one for tag, member in _the_members(arguments)
                        if tag != ENVIRON_TAG
                        for one in [descriptor_of_member(member)] if one is not None]
        if not member_types:
            return VibaProgramErr("$first_case_index got no argument to judge")
        if len(member_types) == 1:
            args_type = member_types[0]
        else:
            args_type = AstNodeType(
                viba_ast.ProductChain([one.ast_node for one in member_types]),
                arguments.source_module)

        for index, item in enumerate(func_arg_types.node):
            case_type = getattr(getattr(item, "descriptor", None),
                                "resolvable_type", None)
            if case_type is None:
                # A case type that is a unit (`Any`, `nil`, `never`) carries no
                # descriptor of its own; the piece as the source has it is the
                # type, so that is what the judgment sees.
                case_type = AstNodeType(
                    item.data,
                    func_arg_types.source_module or arguments.source_module)
            judged = is_sub_type(args_type, case_type, config=language_config)
            if isinstance(judged, Err):
                return judged
            if judged.ok_value:
                return Ok(_VibaData(viba_data(index)))
        return Ok(_VibaData(_tagged_viba_data(
            "$dispatch_error_message", viba_data("no handler matches"))))

    def _container_len(self, container):
        """How many pieces `$len` counts: elements for a list, a set or a
        tuple, keys for a dict (`viba/core/data/viba-reflect.md`, `VibaLength`).

        What is counted is the container itself, and a piece that holds none — a
        leaf, a product, a sum — is a program error. A `dict` is counted by its
        keys, so a dict of three pairs is three.
        """
        if not isinstance(container, _VibaData):
            return VibaProgramErr(
                "a container is counted, and this is no viba data")
        node = container.node
        unfolded = reflect_access.unfold(node.descriptor)
        if (reflect_access.container_kind(unfolded) not in ("list", "set", "dict")
                and unfolded.kind != TUPLE):
            return VibaProgramErr(
                "`$len` counts a list, a set, a tuple or a dict, and this is "
                "none of them")
        counted = reflect_access.length(container.node)
        if _stopped(counted):
            return counted          # the reflect side names what a counted piece is
        return Ok(_VibaData(viba_data(counted.ok_value),
                            source_module=container.source_module,
                            bindings=container.bindings))

    def _container_keys(self, container):
        """The keys `$keys` gives, as a list of strings: the dict's own keys,
        in the order the implementation keeps them (`viba/core/data/viba-reflect.md`, `VibaKeys`).

        A piece that is no dict is a program error, and so is a dict whose keys
        are not literals: this walks the source form, and a key that is not one
        has nothing to hand over under that name.
        """
        if not isinstance(container, _VibaData):
            return VibaProgramErr(
                "the keys of a container are taken, and this is no viba data")
        unfolded = reflect_access.unfold(container.node.descriptor)
        if reflect_access.container_kind(unfolded) != "dict":
            return VibaProgramErr(
                "`$keys` gives the keys of a dict, and this is not one")
        keys = reflect_access.keys(container.node)
        if _stopped(keys):
            return keys             # a key that is no literal says so itself
        node = viba_ast.TypeApp("ListLiteral",
                                [viba_ast.Constant(key) for key in keys.ok_value])
        return Ok(_VibaData(viba_data(node)))

    def _take_item(self, container, address):
        """The element `$get_item` takes: by position, or by key for a dict.

        `container` is the value the chain took the element out of, and `address`
        is the value that says which element — an int for the pieces taken by
        position (a list, a set, a tuple), a str for a dict, which is what the
        protocol's own addressing takes (`$at_index int`, `$at_key str`,
        viba/core/data/viba-reflect.md). Anything else is a program error: the piece that was
        named is not a container, or the address is of the other kind.
        """
        if not isinstance(container, _VibaData):
            return VibaProgramErr(
                "an element is taken out of viba data, and this is no viba data")
        kind, asked = _address_of(address)
        if kind is None:
            return VibaProgramErr(
                "an element is taken by position (an int) or by key (a str), "
                "and this is neither")
        try:
            taken = (container.node.at_index(asked) if kind == "index"
                     else container.node.at_key(asked))
        except VibaReflectError as failed:
            return VibaProgramErr(str(failed))
        return Ok(_VibaData(taken, source_module=container.source_module,
                            bindings=container.bindings))

    def _take_member(self, member, value):
        """The member `$tag` of the value the chain gave first.

        An environment hands over the function it hangs off itself — the same
        thing `args.env.sub_env` takes, only reached from the value the chain was
        given. A product hands over the piece its tag names. Anything else
        keeps no members here.
        """
        tag = member.tag
        name = tag[1:]
        if _is_environ_value(value):
            try:
                attributed = getattr(value.obj, name)
            except AttributeError:
                return VibaProgramErr(f"the environment has no {name!r}")
            if not callable(attributed):
                # A member that is a value, not a function: `uncompress_relative_path`
                # is a string or `nil`, and taking it hands that value over.
                return _answer(f"the environment's {name}", attributed)
            # The value the member is taken from is also what the member is
            # given first (`sub_env(environ, name)`): `$sub_env << args.env <<
            # "child"` is `args.env.sub_env << args.env << "child"`. It does not
            # travel, so it is no piece of the arguments the error records.
            return Ok(_HostFunction(name, attributed,
                                    slots=_required_arguments(attributed),
                                    given=[value.obj], pieces=[(None, None)]))
        if isinstance(value, _VibaData):
            if value is self.args:
                given = self._as_given(tag)
                if given is not None:
                    return Ok(given)
            for factor in _viba_data_factors(value.node):
                if isinstance(factor, viba_ast.Tagged) and factor.tag == tag:
                    member = _member_under_tag(value, tag)
                    if member is not None:
                        return Ok(member)
            module = self._module_named_by(value)
            if module is not None:
                if _stopped(module):
                    return module
                return self._member_of(module.ok_value, value.node.data.name, name, "")
            if name == DEF_NAME:
                declaration = self._function_declaration(value)
                if declaration is not None:
                    return Ok(declaration)
            return VibaProgramErr(f"no member tagged {tag!r} to take from it")
        return VibaProgramErr(f"{type(value).__name__} has no member tagged {tag!r}")

    def _module_named_by(self, value):
        """The module a value that is a module reference names, or None.

        `args.f` is the module a caller passed, and what the value keeps is the
        module's name and the module it was spelled in (`source_module`): the
        name is looked up in that module's imports, then among the builtin
        directory's modules. `Ok` of the module, a stop when it does not load.
        """
        if not isinstance(value, _VibaData):
            return None
        if value.module is not None:
            return Ok(value.module)
        node = value.node.data
        if not isinstance(node, viba_ast.TypeRef):
            return None
        if getattr(value.node, "function", None) is not None:
            # A function value is the call it stands for, not the module its name
            # happens to match: `foo.x` with a definition `foo` shadowing an
            # import `foo` is no module member.
            return None
        source_module = value.source_module or self.module
        imports = {stmt.alias or stmt.module: stmt.module
                   for stmt in source_module.module.body
                   if isinstance(stmt, viba_ast.Import)}
        name = node.name
        if name in imports:
            module_name = imports[name]
        else:
            module_name = builtin_directory_name(name)
            if module_name is None:
                return None
        return self.runner.imported(module_name,
                                    getattr(source_module, "file_path", None))

    def _environment_member(self, name: str, scope=()):
        """`args.env.sub_env`: a member of the environment this module names.

        The environment is a host value, and what a design hangs off it are
        plain functions of the environment itself, so the value the member is
        taken from is also what it is given first:
        `args.env.sub_env << args.env << "child"` is the same call as
        `$sub_env << args.env << "child"`. None when the head is no environment,
        so the caller reports the name the way it always did.
        """
        head, dot, rest = name.rpartition(".")
        if not dot or not head:
            return None
        value = self._resolve(head, scope)
        if _stopped(value) or not _is_environ_value(value.ok_value):
            return None
        environ = value.ok_value.obj
        try:
            member = getattr(environ, rest)
        except AttributeError:
            return VibaProgramErr(f"the environment has no {rest!r}")
        if not callable(member):
            # A member that is a value, not a function: `args.env.uncompress_relative_path`
            # is a string or `nil`, and taking it hands that value over.
            return _answer(f"the environment's {rest}", member)
        return Ok(_HostFunction(rest, member, slots=_required_arguments(member)))

    # ---- calls ----

    def _generic_bindings(self, chosen):
        """The chosen file's parameter names, as the types they were bound to.

        Each is viba data spelled where the argument appears, so the names
        inside it resolve where the caller gave them.
        """
        return {
            name: _VibaData(VObject(
                reflect_access,
                descriptor_of(AstNodeType(bound.ast_node, bound.container_module)),
                bound.ast_node), source_module=bound.container_module)
            for name, bound in chosen.bindings.items()}

    def _argument_pieces(self, node, scope):
        """(nodes, modules, parts): how a decision takes this application's arguments.

        A name this call bound stands for the argument part that stood at the
        call site (`_generic_bindings`): the part is taken as *that* node, in the
        module it appears in — a name is only a name, and the file that
        names it need not be the file that gave what it stands for
        (viba/core/viba-pattern.md). Every other argument is taken here, where it is
        appears, as the source has it.

        `parts` names, for each argument, the module each of its members was
        spelled in — a product built out of values keeps its members as values,
        each with its own module, so a decision over that product takes a member
        in the module that member came from rather than in the one that piled the
        members up. None where an argument is no such product.

        Returns (None, None, None) when no argument is such a name: the
        application is then taken exactly as it stands.
        """
        nodes, modules, parts = [], [], []
        bound = False
        for argument in node.args:
            value = self._bound_value(argument, scope)
            if value is None:
                value = self._product_member_given(argument)
            if value is None:
                nodes.append(argument)
                modules.append(self.module)
                parts.append(None)
                continue
            bound = True
            nodes.append(value.node.data)
            modules.append(_module_in_source(value) or self.module)
            parts.append(_member_modules(value))
        return (nodes, modules, parts) if bound else (None, None, None)

    def _product_member_given(self, argument):
        """`args.args`: the part this call was handed for that member, or None.

        A member of the call's own argument product, spelled by name
        (`args.args`, `args.a`), stands for what the caller gave in that slot:
        the decision over it is made over that part, in the module it was
        put in — which is how `apply_impl[args.args]` sees the product the
        caller declared (viba/core/viba-pattern.md). None when the piece in the source is no
        such member.
        """
        path = viba_ast.source_path(argument)
        head, dot, tag = path.rpartition(".") if path else ("", "", "")
        if not dot:
            return None
        definition = _definition(self.module, head)
        if definition is None or not _is_get_args_call(definition.body):
            return None
        return self._as_given("$" + tag)

    def _bound_value(self, argument, scope):
        """The value this call bound the argument in the source to, or None.

        The decision that owns this activation's text is asked last, so a name it
        bound wins over a frame the caller carried in.
        """
        if not isinstance(argument, viba_ast.TypeRef):
            return None
        frames = (tuple(scope) + (self.bindings,)
                  if self.bindings else tuple(scope))
        found = _in_scope(frames, argument.name)
        return found if isinstance(found, _VibaData) else None

    def _application_piece(self, node, scope):
        """(the node the decision is made over, the module of each argument, its members' modules).

        `node` is the application in the source; a bound argument is put in as the
        part it stands for, so the decision sees what the call site gave.
        """
        nodes, modules, parts = self._argument_pieces(node, scope)
        if nodes is None:
            return node, None, None
        return viba_ast.TypeApp(node.constructor, nodes), modules, parts

    def _application_decision(self, source, modules, parts, scope=()):
        """(the decision for this application, the name the host finds it under).

        A constructor that is no definition of its own is decided the way it
        always was (`reduce_application`). A constructor a run-time `__import__`
        answered with a generic is decided over that generic, with the arguments
        in the source (`decide`) — and the implementation is found under the
        generic's own name, whichever definition the module was bound to: `d[T]`
        asks the host for `g`, the name the generic has.
        """
        generic = self._runtime_generic(source, scope)
        if generic is None:
            return (reduce_application(source, self.module, modules, parts),
                    source.constructor)
        return (decide(generic, source.args, self.module,
                       argument_modules=modules, argument_parts=parts),
                generic.name)

    def _runtime_generic(self, node, scope=()):
        """The generic a run-time `__import__` answered and this application uses, or None.

        None when the constructor is no definition of this module, or the
        definition answered something that is no generic — the application is
        then decided the way it always was (a generic's own name included).
        """
        if not isinstance(node, viba_ast.TypeApp):
            return None
        name = node.constructor
        if not isinstance(name, str):
            return None
        definition = _definition(self.module, name)
        if definition is None:
            return None
        if not isinstance(definition.body, (viba_ast.Partial, viba_ast.TypeRef)):
            # Only a call chain or an alias can answer a module; a type or a
            # generic of the module's own is decided the way it always was.
            return None
        value = self._resolve(name, scope)
        if _stopped(value) or not isinstance(value.ok_value, _ImportedModule):
            return None
        module = value.ok_value.module
        return module if isinstance(module, GenericModuleType) else None

    def _generic_application(self, node, scope=()):
        """`gen[A, B]`: the chosen file's `__decl__`, taken where it is.

        The decision is static — over the arguments in the source, in the module that
        gave them (viba/core/viba-pattern.md) — and what it picks is a file and a
        binding: `__decl__` with this file's parameter names standing for the
        argument parts the patterns extracted. That type is then taken the way
        the same text spelled here would be taken: the bindings are the scope
        the chosen file's own definitions run under, and a literal is the value
        it is. A constructor that is no generic is no value, the way it never
        was (`list[int]` included).

        When the chosen `__decl__` is a function chain, what the application
        stands for is that call — the same way a definition whose body is a
        function chain stands for its own call — so the value is the
        application serialized, and giving it arguments takes it as the call
        it is (`_generic_target`).

        `tagged` is not a directory of files: it is the builtin tag
        constructor, and its symbol is taken as a value here (`_tagged_data`).
        """
        if node.constructor == TAGGED_NAME:
            return self._tagged_data(node, scope)
        if node.constructor in LITERAL_CTORS:
            # A container literal is viba data as it stands: its members are spelled
            # pieces, the way a product's are, and what it is is the container its
            # constructor spells (`ListLiteral[1, 2]` is a list). Naming that
            # constructor in a *type* expression is the other form of the same
            # text: there it is the resident of `list[a | b | c]` (viba/type.viba).
            # A name a decision bound stands for the argument part it was bound to,
            # so it is put in before the pieces are taken: `ListLiteral[A * B]` in a
            # chosen file is the list of that argument's types, not of its names.
            node = _substituted(node, scope)
            return Ok(_VibaData(VObject(reflect_access, self._descriptor(node), node)))
        source, modules, parts = self._application_piece(node, scope)
        decision, _host_name = self._application_decision(source, modules, parts, scope)
        if _stopped(decision):
            return decision
        chosen = decision.ok_value
        if chosen is None:
            applied = self._definition_generic(node, scope)
            if applied is not None:
                return applied
            # No generic answers to that name, so `A[b]` is no generic application:
            # it is the shorthand of an element taken, `$get_item << A << b`
            # (viba/core/viba-style.md, the containers section).
            return self._shorthand_chain(node, scope)
        if chosen.body is None:
            # This file gives no `__decl__`: it answers its own module, so a member must be taken
            # before there is anything to take.
            return VibaProgramErr(
                f"{chosen.entry.path} answers a module: take one of its members by "
                f"name, `{_one_line(node)}.value`")
        if isinstance(chosen.body, (viba_ast.Exponent, viba_ast.ExponentChain)):
            # The application serialized is the call it stands for: the names
            # in it are the ones this file gave, so the decision that owns them
            # travels with it (`_VibaData.bindings`).
            return Ok(_VibaData(VObject(
                reflect_access,
                descriptor_of(AstNodeType(node, self.module)), node),
                source_module=self.module, bindings=self.bindings or None))
        other = _Activation(self.runner, chosen.module, self.environ,
                            chosen.entry.name, chosen.entry.path,
                            bindings=self._generic_bindings(chosen))
        return other.evaluate(chosen.body)

    def _definition_generic(self, node, scope=()):
        """`List[T]`: the application of a generic defined in the module (`List[T] = …`); it
        is that generic with the parameters substituted in.

        The arguments appear in the caller's own file, so after substitution the taking
        happens here in the caller (a directory generic in viba/core/viba-pattern.md goes through the
        decision; this one is a generic defined inside a module)."""
        resolved = module_get_type(self.module, node.constructor)
        if not (isinstance(resolved, Ok)
                and isinstance(resolved.ok_value, AstNodeType)):
            return None
        target = resolved.ok_value.ast_node
        if not isinstance(target, viba_ast.GenericDefinition):
            return None
        params = list(target.generic_params or [])
        if len(params) != len(node.args):
            return VibaProgramErr(
                f"{node.constructor!r} takes {len(params)} parameters, "
                f"not {len(node.args)}")
        # The definition appears in its own file and the arguments here at the caller: the
        # parameters are bound to "the data the caller gave" and taken in the definition's own
        # file (the same path as a decision's bindings).
        bindings = {
            param: _VibaData(VObject(
                reflect_access,
                descriptor_of(AstNodeType(argument, self.module)), argument))
            for param, argument in zip(params, node.args)}
        other = _Activation(self.runner, resolved.ok_value.container_module,
                            self.environ, node.constructor, self.file,
                            bindings=bindings)
        return other.evaluate(target.body)

    def _tagged_data(self, node, scope=()):
        """`tagged[S, T]`: the tag the symbol value spells, as viba data.

        `S` is taken here rather than given: a `pattern` line extracted the
        symbol from a tag and a decision handed it over as a string, so this is
        the one place a tag comes out of computation (viba/core/viba-pattern.md). The
        symbol has to be one — letters, digits and `_`, not starting with a
        digit — and the answer is the tag itself, so what the decision built is
        a type in the source like any other.
        """
        if len(node.args) not in (1, 2):
            return VibaProgramErr(
                f"{TAGGED_NAME} takes one argument (the symbol) or two (the symbol "
                f"and the type it marks), not {len(node.args)}")
        taken = self.evaluate(node.args[0], scope)
        if _stopped(taken):
            return taken
        text = _symbol_text(taken.ok_value)
        if text is None:
            return VibaProgramErr(
                f"{TAGGED_NAME} asks for a symbol (a string), not "
                f"{_one_line(node.args[0])}")
        symbol = symbol_of(text)
        if symbol is None:
            return VibaProgramErr(symbol_problem(text))
        # The type the tag marks appears in the chosen file, so the names a
        # decision bound have to be put in before the tag travels on.
        arguments = [node.args[0]] + [_substituted(argument, scope)
                                      for argument in node.args[1:]]
        built = tagged_node(symbol, arguments)
        # A member does not stand alone, so what it stands for stays the application it
        # is spelled as while the value is the member itself: the chain head is
        # what takes it (`_target_and_arguments`).
        described = node if isinstance(built, viba_ast.Member) else built
        return Ok(_VibaData(VObject(
            reflect_access, descriptor_of(AstNodeType(described, self.module)), built),
            source_module=self.module))

    def _apply_chain(self, node, scope=(), finish=True, member=None):
        """Give the arguments in the source to what stands at the head of the chain.

        The chain nests left: `((f << a) << b) << c` is taken by walking the
        spine, which meets c first. It is taken apart into (head, arguments in
        source order), the head is resolved, and then each argument is given in
        that order — the order the host sees them in, and the order side effects
        happen in. A closure stored as viba data is that same chain in the source, so
        applying more arguments to one is taking it apart again and carrying on.

        """
        target, source = self._target_and_arguments(node, scope)
        if source is None:
            return target
        return self._give_all(target.ok_value, source, scope, finish=finish)

    def _give_the_rest(self, member, answered, further, scope, finish=True):
        """Give what a chain spells after a member to what that member answered.

        `member` is the member call that just ran, `answered` what it answered, and
        `further` the pieces the chain still spells. The member taken (`$get_attr`)
        is called as a method of the value it came from, so that value comes first
        among its arguments; an element taken (`$get_item`) is called with what
        follows and nothing else.

        The call runs in the environment this member call was given: a call runs in
        one, and this chain has only that one. It is given as one more argument, the
        way a call kept as data carries its own (`_Given`), so a chain that spells
        its environment last works all the same.
        """
        node = answered.node.data
        for later in further:
            node = viba_ast.Partial(node, later)
        source_module = _module_in_source(answered)
        elsewhere = (self._in_module(source_module, _bindings_in_source(answered))
                     if source_module is not None and source_module is not self.module
                     else None)
        holder = self if elsewhere is None else elsewhere
        target, arguments = holder._target_and_arguments(node, scope)
        if arguments is None:
            return target
        if _stopped(target):
            return target
        target = target.ok_value
        source = list(arguments)
        if member.member_tag == GET_ATTR_TAG:
            named = _member_tag_of(member._member_given("$name"))
            if _stopped(named):
                return named
            owner = member._member_given("$value")
            source = [_Given(None, owner)] + source
        environ = member.environ
        if isinstance(environ, Environment):
            environ = _Host(environ)        # what travels inside a run
        return self._give_all(target, source + [_Given(ENVIRON_TAG, environ)],
                              scope, finish=finish)

    def _give_all(self, current, source, scope, finish=True):
        """Give a list of arguments in the source to what the chain calls, in order.

        An entry is either a piece in the source — computed here, in the module that
        gave it — or an argument a call already kept (`_Given`), which is the
        value it was given, and the module it came from.

        `finish` says what to do with a call the chain leaves incomplete: the end
        of a chain in the source finishes it (it runs when the environment is in, and
        is stored as a closure when it is not), while a host that hands over an
        environment of its own calls this with `finish=False` and gives that
        environment itself.
        """
        for index, argument in enumerate(source):
            if (isinstance(current, _Pending) and current.member_tag is not None
                    and current.ready()):
                # One of the six the interpreter answers has its environment and
                # its own arguments: it answers, and what the chain spells after it
                # is given to what it answered — the member taken, called as a
                # method of the value it came from (`$get_attr`), or the element
                # (`$get_item`) — in the environment this member call was given.
                member = current
                run = member.fire()
                if _stopped(run):
                    return run
                current = run.ok_value
                further = list(source[index:])
                if further and _is_a_source_call(current):
                    return self._give_the_rest(member, current, further, scope,
                                               finish=finish)
                continue
            if _is_a_source_call(current):
                # A value that is a call serialized — a member taken out of the
                # design, a closure kept as a value — takes the rest of the chain
                # the way it would at the head: taken the chain it is and keep
                # giving. Nothing is computed twice: the arguments still to be
                # given have not been touched yet.
                target = self._stored_call(current, scope, finish=finish)
                if target is not None:
                    if _stopped(target):
                        return target
                    return self._give_all(target.ok_value, source[index:], scope,
                                          finish=finish)
                node = current.node.data
                for later in source[index:]:
                    node = viba_ast.Partial(node, later)
                source_module = _module_in_source(current)
                other = (self._in_module(source_module, _bindings_in_source(current))
                         if source_module is not None else None)
                if other is None or source_module is self.module:
                    return self._apply_chain(node, scope)
                # The stored piece appears in the module `module_in_source`: take **it** as a call;
                # the arguments after it are spelled here and still computed here.
                stored = self._stored_call(current, scope, whole=True, finish=finish)
                if stored is None:
                    return self._apply_chain(node, scope)
                if _stopped(stored):
                    return stored
                return stored
            if isinstance(argument, _Given):
                value = Ok(argument)
            else:
                value = (self._lazy_argument(argument, scope)
                         if self._argument_is_lazy(current, argument)
                         else self._argument(argument, scope))
            if _stopped(value):
                return value
            if value.ok_value is None:
                continue                        # documentation is no argument
            if isinstance(current, _Member):
                owner = value.ok_value.value
                as_member = (current.tag[1:], owner)
                taken = self._take_member(current, owner)
                if _stopped(taken):
                    return taken
                current = taken.ok_value
                if _is_a_source_call(current):
                    # The value the member came from is given to the member too,
                    # and the rest of the chain goes on from there.
                    node = current.node.data
                    for later in source[index:]:
                        node = viba_ast.Partial(node, later)
                    return self._apply_chain(node, scope, member=as_member)
                if isinstance(current, _HostFunction) and current.filled():
                    run = current.run()
                    if _stopped(run):
                        return run
                    current = run.ok_value
                continue
            if isinstance(current, _Pending):
                if current.kind == "module":
                    member, stop = self._members_as_values(value.ok_value.value)
                    if stop is not None:
                        return stop
                    value = Ok(_Given(value.ok_value.tag, member))
                current = current.give(value.ok_value.tag, value.ok_value.value)
            elif isinstance(current, _DynCall):
                # A name that travels as data: the environment, the name, then
                # the arguments, each in the position it appears in — that order
                # is the call.
                current = current.give(value.ok_value.tag, value.ok_value.value)
            elif isinstance(current, _Import):
                # `__import__`: the environment, then the module name, and the
                # module is taken there and then.
                current = current.give(value.ok_value.tag, value.ok_value.value)
            else:
                current = _host_give(current, value.ok_value)
            if _stopped(current):
                return current
            current = current.ok_value
        if isinstance(current, _Pending):
            return self._finish(current) if finish else Ok(current)
        if isinstance(current, _DynCall):
            return self._finish_dyn(current) if finish else Ok(current)
        if isinstance(current, _Import):
            return VibaProgramErr(current.missing())
        if isinstance(current, _HostFunction):
            if current.filled():
                return current.run()
            return VibaProgramErr(
                f"the environment's {current.name} was given {len(current.given)} "
                f"of its {current.slots} arguments")
        if isinstance(current, _GetArgs):
            return VibaProgramErr(
                f"{GET_ARGS_NAME} asks for the module's {DEF_NAME}, and none was given")
        if isinstance(current, _IsSubType):
            if current.filled():
                return current.run()
            return VibaProgramErr(
                f"{IS_SUB_TYPE_VALUE_NAME} takes two arguments, and "
                f"{len(current.given)} were given")
        return Ok(current)

    def _travelling_data(self, value):
        """One piece of viba data as it travels: a call in the form that runs again.

        A name that stands for a step the host is asked for by name (`inc`) is
        spelled as that call — `__dyn_call__ << "inc"` — because a name means what
        it meant in the module that gave it, and the side that takes this call
        need not have that module. A product spelled here is taken the same way, member by
        member, so `$f inc * $y 2` is serialized as `$f (__dyn_call__ << "inc") * $y 2`:
        taking the member `f` at run time reaches a call, which runs, and no name
        has to be resolved to get there.

        Everything else is spelled as it stands: a product another module gave is
        that module's to take, a name that is no call still means what it meant
        where it appears, and a member this run cannot take leaves the whole
        product as it stands. (`_members_as_values` is the same taking of a
        product for a module call; there its members are handed over as values.)
        """
        node = value.node.data
        if value.source_module is not None and value.source_module is not self.module:
            return node
        if viba_ast.source_path(node) is not None:
            return self._name_as_call(node)
        factors = _viba_data_factors(value.node)
        if not any(isinstance(factor, viba_ast.Tagged) for factor in factors):
            return node
        pieces = []
        for factor in factors:
            if not isinstance(factor, viba_ast.Tagged):
                pieces.append(factor)
                continue
            member = self.evaluate(factor.type)
            if _stopped(member):
                return node
            piece = _travelling_piece(member.ok_value, self)
            if piece is None:
                return node
            pieces.append(viba_ast.Tagged(factor.tag, piece))
        return pieces[0] if len(pieces) == 1 else viba_ast.ProductChain(pieces)

    def _name_as_call(self, node):
        """A name in the source as the call it stands for, when that is a call of a
        name.

        A name the host is asked for by name (`inc`, `a.b.c`) is that call
        spelled the way a call travels — `__dyn_call__ << "inc"` — so the side
        that takes it needs no module to resolve it. Any other name is taken as it stands.
        """
        name = viba_ast.source_path(node)
        if name is None or not self._asks_host_by_name(node):
            return node
        return viba_ast.Partial(viba_ast.TypeRef(DYN_CALL_NAME),
                                viba_ast.Constant(name))

    def _asks_host_by_name(self, node):
        """Whether this name in the source stands for a step the host is asked for by name.

        That is what `__dyn_call__ << "<name>"` says, so it is what decides whether
        a name is spelled that way. A name that is no call, one that is a module
        call, and one that cannot be taken here all answer no: taken as it stands,
        a name still means what it meant where it appears.
        """
        target = self._call_target(node, ())
        return (isinstance(target, Ok) and isinstance(target.ok_value, _Pending)
                and target.ok_value.kind == "func")

    def _members_as_values(self, value):
        """(the value, the stop) of a product handed to a module call.

        What a module receives are values, and not calls it works out later
        (viba/exec/viba-interpreter.md): a member spelled as a name (`$n below`) is that
        name's value, worked out here — in the call the product appears in,
        so the names in it mean what they meant there. The tag names the member
        and stays where it appears. Anything else is handed on as it
        came: a member that is already a value is one, and a product another
        module gave is that module's to take.
        """
        if not isinstance(value, _VibaData):
            return value, None
        if value.source_module is not None and value.source_module is not self.module:
            return value, None
        factors = _viba_data_factors(value.node)
        if not any(isinstance(factor, viba_ast.Tagged) for factor in factors):
            return value, None
        pieces = []
        members = []
        pairs = []
        for factor in factors:
            if not isinstance(factor, viba_ast.Tagged):
                pieces.append(factor)
                own = _VibaData(
                    VObject(reflect_access,
                            descriptor_of(AstNodeType(factor, self.module)), factor))
                members.append(own)
                pairs.append((None, own))
                continue
            member = self.evaluate(factor.type)
            if _stopped(member):
                return value, member
            answered = member.ok_value
            if not isinstance(answered, _VibaData):
                return value, VibaProgramErr(
                    f"the {factor.tag} member of an argument is not viba data, "
                    f"so it cannot be part of {DEF_NAME}")
            pieces.append(viba_ast.Tagged(factor.tag, answered.node.data))
            members.append(answered)
            pairs.append((factor.tag, answered))
        chain = (pieces[0] if len(pieces) == 1
                 else viba_ast.ProductChain(pieces))
        return (_VibaData(VObject(reflect_access,
                                  descriptor_of_values(chain, self.module, members),
                                  chain),
                          members=pairs),
                None)

    def _in_module(self, module, bindings=None):
        """An activation for another module — the one a piece's text appears
        in, with the names the decision bound for it (`_bindings_in_source`). None
        when this run never bound that module to a name."""
        for name, known in self.runner.by_name.items():
            if known is module:
                return _Activation(self.runner, module, self.environ, name,
                                   self.runner.path_of.get(name), bindings=bindings)
        return None

    def _stored_call(self, value, scope, whole=False, finish=True):
        """Take a call kept as a value: (what it calls, its kept arguments).

        The head resolves in the module the call appears in — that is what
        its name means — while its arguments are the values it was given, each
        carrying the module it came from. None when there is nothing stored to take
        (then the caller takes the chain the old way). `whole` additionally asks
        for the head itself to be resolved here, not only the arguments.
        """
        if value.given is None:
            return None
        head, passed = _stored_arguments(value)
        source_module = _module_in_source(value)
        if whole or (source_module is not None and source_module is not self.module):
            # A closure that says which function it is (`VibaFunction`) runs the
            # function its own module defines: the value carries the name and the
            # module, so nothing here has to read that name in the module the text
            # was spelled in. A call whose text is all there is keeps the text path.
            function = value.node.function
            if function is not None:
                defining = self._in_module(function.module,
                                           _bindings_in_source(value))
                if defining is not None:
                    target = defining._call_target(
                        viba_ast.TypeRef(function.name), scope)
                    if target is not None and not _stopped(target):
                        return self._give_all(target.ok_value, passed, scope,
                                              finish=finish)
            other = (self._in_module(source_module, _bindings_in_source(value))
                     if source_module is not None else None)
            if other is not None and isinstance(
                    head, (viba_ast.TypeRef, viba_ast.TypeApp)):
                target = other._call_target(head, scope)
                if target is None:
                    return None
                if _stopped(target):
                    return target
                return self._give_all(target.ok_value, passed, scope, finish=finish)
        return None

    def _apply_without_environ(self, node, scope, environ, arguments=()):
        """Run the call `node` spells with the environment the host handed over.

        A function-typed slot names the argument as the call it stands for
        (`tick`, or `poison << $x 1`). The environment is what runs a call and it
        is never an argument of the chain in the source, so the chain is given first
        and the host's environment lands in the `$env` slot it still owes: a
        chain that gave one of its own (`branch.echo_or_never << $env ...`) is
        left alone, and one that did not is run under the environment the host
        chose. `finish=False` is what keeps the call from being stored as a
        closure before that environment is in.

        `arguments` are the values the host gives the call it holds, if it gives
        any: a slot spelled as a function type hands the host a callable, and a
        host that wants to run it **with arguments of its own** — a wrapper
        around a function calls the function it was handed
        (`f << $env args.env << f << 1 << 2`) — passes them here. They land in
        the slots the chain still owes, so a chain that is already an answer
        takes none.
        """
        target, source = self._target_and_arguments(node, scope)
        if source is None:
            return target
        given = self._give_all(target.ok_value, source, scope, finish=False)
        if _stopped(given):
            return given
        current = given.ok_value
        if isinstance(current, _DynCall):
            return self._finish_dyn(current, environ, arguments)
        if not isinstance(current, _Pending):
            if arguments:
                return VibaProgramErr(
                    "the host gave this argument arguments, but it is already "
                    "the answer")
            return Ok(current)
        if current.environ is None:
            handed = environ if _is_environ_value(environ) else _Host(environ)
            current = current.give(ENVIRON_TAG, handed)
            if _stopped(current):
                return current
            current = current.ok_value
        for argument in arguments:
            value = _given_value(argument)
            current = current.give(None, value)
            if _stopped(current):
                return current
            current = current.ok_value
        return self._finish(current)

    def _finish_dyn(self, target, environ=None, arguments=()):
        """Give a `__dyn_call__` what it still owes, then run it.

        A call a host holds runs the way a call in the source does: the environment the
        host hands over goes where the chain still owes one, the host's own
        arguments land after the name, and what is left is the call the name
        spells.
        """
        if target.environ is None and environ is not None:
            handed = environ if _is_environ_value(environ) else _Host(environ)
            given = target.give(ENVIRON_TAG, handed)
            if _stopped(given):
                return given
            target = given.ok_value
        for argument in arguments:
            given = target.give(None, _given_value(argument))
            if _stopped(given):
                return given
            target = given.ok_value
        if target.environ is None:
            # No environment: a call without one is a value — a closure.
            return Ok(target.as_viba_data())
        missing = target.missing()
        if missing is not None:
            return VibaProgramErr(missing)
        return target.fire()

    def _is_the_environment(self, argument) -> bool:
        """Whether this argument in the source says the environment, by its tag.

        The environment is what `args.env` answers; an argument in the source is that
        environment when the call gives it the `$env` tag the runtime function
        declares. The value itself says it too — an environment handed to a call
        is what runs it (`_Pending.give`) — which is what the layers that hold an
        argument, rather than its text, take.
        """
        if isinstance(argument, viba_ast.Tagged):
            return argument.tag == ENVIRON_TAG
        return False

    def _argument_is_lazy(self, current, argument):
        """Whether this argument in the source lands on a function-typed slot — then it
        is not computed here at all: the host runs it with an environment of its
        own. The environment is never lazy: giving it is what runs the call.

        A module's arguments are values it receives as one product, so nothing is
        lazy there: what a module's slot asks for is computed here, and a
        function-typed one is the closure it gives.
        """
        if not isinstance(current, _Pending) or current.kind != "func":
            return False
        if self._is_the_environment(argument):
            return False
        index = current.index_for(argument)
        if index is None:
            return False
        return _function_slot(current, index) is not None

    def _finish(self, pending):
        """The chain ended: run it when the environment is in, store it when not.

        Giving the environment is what execution is, so a pending call that has
        one is a call being made — its arguments have to be complete. A pending
        call without one is a value: a closure, serialized and serializable.

        A call whose `__decl__` gives no `$env Env` parameter received the
        environment for its own run, and what it answers is a call that still
        wants one: `_run_module` gives that environment to the call the body
        answers, so `apply << f << args << env` becomes `f << 1 << 2 << env`.
        """
        if pending.environ is None:
            return pending.as_viba_data()
        missing = pending.missing()
        if missing is not None:
            return VibaProgramErr(missing)
        return pending.fire()

    def _target_and_arguments(self, node, scope):
        """(what the chain calls, its arguments in the source) — or (a Result, None).

        A name at the head is taken as the definition it names, not as the value
        it stands for: `add` at the head is that call, while `add` in an argument
        is the closure. A closure stored as viba data is the chain it was made
        from, so it is taken apart here, its arguments coming first.
        """
        head, arguments = _call_parts(node)
        while True:
            if isinstance(head, viba_ast.Member):
                if head.tag in INTERPRETER_MEMBER_TAGS:
                    return self._member_pending(head, node), arguments
                return Ok(_Member(head.tag)), arguments
            if isinstance(head, (viba_ast.TypeRef, viba_ast.TypeApp,
                                 viba_ast.MemberTaken)):
                # None means "not a call", not "it stopped": only a Result can express a stop.
                target = self._call_target(head, scope)
                if target is not None:
                    if _stopped(target):
                        return target, None
                    return target, arguments
            value = self.evaluate(head, scope)
            if _stopped(value):
                return value, None
            got = value.ok_value
            if isinstance(got, _VibaData) and got.module is not None:
                # The value is the module, and it keeps the name and the module it
                # was spelled in: the call is that module, described by its own
                # `__decl__`.
                module = got.module
                spelled_in = _module_in_source(got) or self.module
                name = getattr(module, "name", "") or got.node.data.name
                head = (got.node.data
                        if isinstance(got.node.data, (viba_ast.TypeRef, viba_ast.TypeApp,
                                                     viba_ast.MemberTaken))
                        else viba_ast.TypeRef(name))
                return Ok(_Pending.module(self.runner, module, name, head,
                                          source_module=spelled_in,
                                          source_bindings=self.bindings or None,
                                          design=got.design())), arguments
            if isinstance(got, _VibaData) and got.given is not None:
                source_module = _module_in_source(got)
                stored_head, passed = _stored_arguments(got)
                if source_module is not None and source_module is not self.module:
                    other = self._in_module(source_module, _bindings_in_source(got))
                    target = (other._call_target(stored_head, scope)
                              if other is not None
                              and isinstance(stored_head,
                                              (viba_ast.TypeRef, viba_ast.TypeApp,
                                               viba_ast.MemberTaken))
                              else None)
                    if target is not None:
                        if _stopped(target):
                            return target, None
                        return target, passed + arguments
                head = stored_head
                arguments = passed + arguments
                continue
            if isinstance(got, _VibaData) and isinstance(got.node.data, viba_ast.Partial):
                head, stored = _call_parts(got.node.data)
                arguments = stored + arguments
                continue
            if isinstance(got, _VibaData) and isinstance(got.node.data, viba_ast.Member):
                # `tagged[S] << X` with a symbol that is a value: the member
                # the symbol names, taken from the value the chain gives first.
                if got.node.data.tag in INTERPRETER_MEMBER_TAGS:
                    return self._member_pending(got.node.data, node), arguments
                return Ok(_Member(got.node.data.tag)), arguments
            if isinstance(got, _VibaData) and isinstance(
                    got.node.data, (viba_ast.TypeRef, viba_ast.TypeApp,
                                    viba_ast.MemberTaken)):
                source_module = _module_in_source(got)
                if source_module is not None and source_module is not self.module:
                    other = self._in_module(source_module, _bindings_in_source(got))
                    target = (other._call_target(got.node.data, scope)
                              if other is not None else None)
                    if target is not None:
                        if _stopped(target):
                            return target, None
                        return target, arguments
                head = got.node.data           # a name kept as a value
                continue
            if isinstance(got, _VibaData) and got.node.function is not None:
                # A function value says which function it is: the call is that
                # function, taken where it is defined (the builtin library for
                # the built-in vocabulary).
                function = got.node.function
                defining = self._in_module(function.module,
                                           _bindings_in_source(got))
                holder = defining if defining is not None else self
                target = holder._call_target(viba_ast.TypeRef(function.name), scope)
                if target is not None and not _stopped(target):
                    return target, arguments
            return Ok(got), arguments

    def _call_target(self, name_node, scope):
        """The call a name in the source stands for, or None when it is no call.

        A definition that is a function is the call; a bare import name is the
        module, whose environment runs it; a name a run-time `__import__`
        answered is that module too (`d << env`); a generic application whose
        decision answers a function chain is the call that file's `__decl__`
        gives (`_generic_target`). `__dyn_call__` is the one name the
        interpreter answers before any definition: a name a step is implemented
        under is data, and a module's own definition does not cover it. Everything
        else is not a call here and the caller takes the name as a value instead.
        """
        if isinstance(name_node, viba_ast.TypeApp):
            return self._generic_target(name_node, scope)
        if isinstance(name_node, viba_ast.MemberTaken):
            # A member taken at the chain head: as a name it is the dotted name it was
            # (`demo.print << …`); an application on the left gives the chosen file's definition
            # (`g[T].type << …`).
            path = viba_ast.source_path(name_node)
            if path is not None:
                return self._call_target(viba_ast.TypeRef(path), scope)
            return self._application_member_target(name_node, scope)
        name = name_node.name
        if name == DYN_CALL_NAME:
            return Ok(_DynCall(self, name))
        definition = _definition(self.module, name)
        if definition is not None:
            pending = self._pending_of(definition, name_node, name, self.module, name)
            if pending is not None:
                return pending
            value = self._resolve(name, scope)
            if _stopped(value):
                return value
            if isinstance(value.ok_value, _ImportedModule):
                # `d = __import__ << …` or an `import` name: the name stands for
                # the module, and a call on it runs that module (`d << env`). A
                # generic is no module: what runs is one file an application
                # picks (`d[T] << env`).
                module = value.ok_value
                if isinstance(module.module, GenericModuleType):
                    return VibaProgramErr(
                        f"{module.name!r} is a generic: it answers an application "
                        f"({module.name}[T, ...]), not a call")
                return Ok(_Pending.module(self.runner, module.module, module.name,
                                          name_node, source_module=self.module,
                                          source_bindings=self.bindings or None))
            return None
        member = self._member_function(name)
        if member is not None:
            chain, declared_in, own = member
            return self._func_pending(name_node, name, declared_in, chain, own,
                                      source_module=self.module)
        bound = self._imported_name(name)
        if bound is None:
            # A dotted name whose head a run-time import answered: `d.Target`.
            module_member = self._runtime_module_at(name, scope)
            if module_member is not None:
                if _stopped(module_member):
                    return module_member
                module, rest = module_member.ok_value
                if isinstance(module.module, GenericModuleType):
                    return VibaProgramErr(
                        f"{module.name!r} is a generic: a member is taken of an "
                        f"application ({module.name}[T].{rest})")
                return self._member_target(module.module, module.name, rest,
                                           name_node, name,
                                           source_module=self.module)
            # A bare name that is a member of the builtin concept is that
            # member's call (`add << …` is `builtin.add << …`), and a name that is
            # a module in the builtin directory is that module call
            # (`sub_env_run << …`): the library is visible from every module, and
            # taken last.
            member = self._builtin_bare_call(name_node, name)
            if member is not None:
                return member
            return self._builtin_module_call(name_node, name)
        module_name, rest = bound
        imported = self.runner.imported(module_name, self.file)
        if _stopped(imported):
            return imported
        if rest:
            return self._member_target(imported.ok_value, module_name, rest, name_node,
                                       name, source_module=self.module)
        if isinstance(imported.ok_value, GenericModuleType):
            # A generic is not a module: it has no __decl__ and no __impl__; what it has is an
            # application.
            return VibaProgramErr(
                f"{name!r} is a generic: it answers an application ({name}[T, ...]), "
                f"not a call")
        return Ok(_Pending.module(self.runner, imported.ok_value, module_name,
                                  name_node, source_module=self.module,
                                  source_bindings=self.bindings or None))

    def _generic_target(self, node, scope=()):
        """The call a generic application stands for, or None when it is none.

        The decision is made over the arguments in the source, in the module that
        gave them (viba/core/viba-pattern.md), and what it picks is a file: the call
        is that file's `__decl__` with this file's parameter names spelled out as
        the argument parts they stand for — which is what lets a function-typed
        parameter be recognized as one, so the host is handed the call it stands
        for instead of a value. The host finds the implementation under the
        generic's own name, the way it finds a definition under its name.

        None when the decision picks no function chain: the application is then
        a type, not a call.
        """
        source, modules, parts = self._application_piece(node, scope)
        decision, host_name = self._application_decision(source, modules, parts, scope)
        if _stopped(decision):
            return decision
        chosen = decision.ok_value
        if chosen is None or not isinstance(chosen.body,
                                            (viba_ast.Exponent, viba_ast.ExponentChain)):
            return None
        chain = _substituted(chosen.body, (self._generic_bindings(chosen),))
        # The symbol the decision bound is put into the chain, but
        # `tagged["n", T]` is still an application: the parameter table takes
        # tags, so that application is folded into the tag it spells.
        chain = _SourceTags(chosen.module).visit(chain)
        if _definition(chosen.module, RET_NAME) is not None:
            # The chosen pattern file is a module that can run (it gives `__impl__`):
            # this call is that module call — the environment and the arguments come
            # from its `__decl__`, and its own body does the work, so the host is not
            # asked. A file with no `__impl__` is still the host's implementation,
            # found under the generic's name.
            return Ok(_Pending.module(
                self.runner, chosen.module, chosen.entry.name, node,
                source_module=self.module,
                bindings=self._generic_bindings(chosen),
                pattern_env=str(chosen.entry.order),
                slots=parameters_of(chain),
                source_bindings=self.bindings or None))
        return self._func_pending(node, _one_line(node), chosen.module, chain,
                                  host_name, source_module=self.module)

    def _builtin_member(self, name):
        """`builtin.echo`: a member of that concept in the builtin library."""
        head, dot, tag = name.rpartition(".")
        if not dot:
            return None
        found = BUILTIN_MODULE.lookup(head)
        if not isinstance(found, Ok) or not isinstance(found.ok_value, AstNodeType):
            return None
        inner = _tagged_piece(found.ok_value.ast_node, tag)
        if inner is None:
            return VibaProgramErr(f"{head!r} has no member tagged {'$' + tag!r}")
        return _builtin_member_data(inner, tag)

    def _builtin_bare_member(self, name):
        """`add` spelled on its own: the `$add` member of the builtin concept.

        The builtin library is visible from every module at the lowest
        precedence, so this name and `builtin.add` are the same member, and the
        same call. None when the concept has no such member, so the caller
        reports the name the way it always did.
        """
        piece = BUILTIN_MODULE.operator(name)
        if piece is None:
            return None
        return _builtin_member_data(piece, name)

    def _builtin_bare_call(self, name_node, name):
        """The call a bare builtin member's name stands for, or None.

        The name the host is asked for is the member's own (`builtin.add`), so
        one implementation answers both spellings of the member.
        """
        member = self._builtin_bare_member(name)
        if not isinstance(member, Ok) or not isinstance(member.ok_value, _VibaData):
            return None
        chain = member.ok_value.node.data
        if not isinstance(chain, (viba_ast.Exponent, viba_ast.ExponentChain)):
            return None
        # A builtin member is declared in the built-in vocabulary, not in the
        # module that gave the name: that is the module it is asked from, and the
        # two spellings of the member are one call (`get_func("builtin", "add")`).
        return self._func_pending(name_node, name, BUILTIN_MODULE, chain, name,
                                  source_module=self.module)

    def _builtin_module_call(self, name_node, name):
        """The call a builtin directory module's name stands for, or None.

        `Y`, `apply` and `sub_env_run` are modules of the builtin directory, and
        their names are taken from every module — `sub_env_run << …` needs no
        import, and `builtin.sub_env_run << …` names the same module. Taken last,
        so a module's own definition of the name, and its imports, win.
        """
        module_name = builtin_directory_name(name)
        if module_name is None:
            return None
        module = self.runner.builtin_module(module_name)
        if module is None:
            return None
        if _stopped(module):
            return module
        return Ok(_Pending.module(self.runner, module.ok_value, module_name,
                                  name_node, source_module=self.module,
                                  source_bindings=self.bindings or None))

    def _member_function(self, name):
        """`a.b` at a chain head, with `b` a function member of `a`: (its body, its module).

        A dotted name defines a member of the parent concept (viba/core/viba-style.md), so
        `a.b << …` calls that step, and the name stays the whole string in the
        source — the whole name the host gets is that string. The module is the one the member is declared in: the
        built-in vocabulary for a builtin member, and the module the value came from
        for a member of one this module names. When it is not a function member, or the
        parent concept has no such member, it answers None and the other ways of
        taking the name take over.
        """
        if "." not in name:
            return None
        own = name.rpartition(".")[2]
        member = self._tagged_member(name)
        if (member is not None and isinstance(member, Ok)
                and isinstance(member.ok_value, _VibaData)
                and member.ok_value.node.function is not None):
            # A function value: the call is the function it says it is, not the
            # member `own` of the parent concept.
            return None
        if member is not None and isinstance(member, Ok):
            declared_in = (getattr(member.ok_value, "source_module", None)
                           or self.module)
        else:
            member = self._builtin_member(name)
            declared_in = BUILTIN_MODULE
        if not isinstance(member, Ok) or not isinstance(member.ok_value, _VibaData):
            return None
        piece = member.ok_value.node.data
        if isinstance(piece, (viba_ast.Exponent, viba_ast.ExponentChain)):
            return piece, declared_in, own
        return None

    def _pending_of(self, definition, name_node, name, owner_module, source,
                    local_name="", source_module=None):
        """A definition taken as the call it stands for, or None when it is no
        function (then the name is a plain value). `source` is how it was
        spelled, `local_name` how the host knows it."""
        body = definition.body
        if isinstance(body, (viba_ast.Exponent, viba_ast.ExponentChain)):
            return self._func_pending(name_node, source, owner_module, body,
                                      local_name or name, source_module=source_module)
        return None

    def _func_pending(self, name_node, source, owner_module, chain, name,
                      source_module=None):
        """The call a function stands for. Every executable function depends on
        the environment, so a chain without that slot can never run: saying so
        here is what keeps such a call from becoming a closure that never runs."""
        slots = _slots_of(chain)
        envs = [one for one in slots
                if isinstance(one, viba_ast.Tagged) and one.tag == ENVIRON_TAG]
        if not envs:
            return VibaProgramErr(
                f"{source} takes no {ENVIRON_TAG} {ENV_TYPE} parameter: "
                f"every function that runs depends on the environment")
        if not names_the_environment(envs[0].type):
            return VibaProgramErr(
                f"{source}: the {ENVIRON_TAG} parameter must be {ENV_TYPE}, "
                f"not {viba_ast.unparse_type(envs[0].type)}")
        return Ok(_Pending.func(self, name_node, source, owner_module, slots,
                                name=name, source_module=source_module,
                                source_bindings=self.bindings or None))

    def _member_pending(self, head, node):
        """The call a chain headed by one of the six members the interpreter
        answers itself stands for.

        The call is the member's own signature (`interpreter_member_chain`): the
        environment first, then what that member takes. The environment is required,
        the way it is of every call that runs: a chain that has not been given one is
        a closure, the way every call without one is — that is what lets such a chain
        be a step of `sequential`. Nothing the six answer is read off that
        environment, so the `nil` the interpreter's own chains spell there (`xs[1]`)
        runs one where it stands (viba/exec/viba-interpreter.md).
        """
        chain = interpreter_member_chain(head.tag)
        pending = _Pending.func(self, head, _one_line(node), BUILTIN_MODULE,
                                _slots_of(chain), name=head.tag,
                                source_module=self.module,
                                source_bindings=self.bindings or None)
        pending.member_tag = head.tag
        return Ok(pending)

    def _member_target(self, module, module_name, rest, name_node, source,
                       source_module=None):
        """`demo.print` taken as the call it stands for."""
        definition = _definition(module, rest)
        if definition is None:
            return VibaProgramErr(f"module {module_name!r} has no {rest!r}")
        other = _Activation(self.runner, module, self.environ, module_name,
                            self.runner.path_of.get(module_name))
        # The step is asked by its own name in the module that declares it:
        # `get_func("demo", "print")` for `demo.print` (viba/exec/viba-interpreter.md).
        return other._pending_of(definition, name_node, rest, module, source,
                                 source_module=source_module)

    def _argument(self, node, scope=()):
        """Result: the `_Given` this argument is, or Ok(None) for documentation."""
        if isinstance(node, viba_ast.HintBlock):
            return Ok(None)
        tag, inner = _addressed(node)
        if tag is None:
            tag = self._tag_from_get_attr(node, scope)
        value = self.evaluate(inner, scope)
        if _stopped(value):
            return value
        return Ok(_Given(tag, value.ok_value))

    def _tag_from_get_attr(self, node, scope):
        """`$get_attr << X << <name>`: the tag that name spells.

        The member such a chain takes is given on under its own tag (`$a 1`), not
        by position: `apply_impl` takes the product's members one by one, and each
        one lands in the parameter it was spelled for, wherever it stands in the
        product. None for anything else, and for a name that is not a name.
        """
        head, arguments = _call_parts(node)
        if not (isinstance(head, viba_ast.Member) and head.tag == GET_ATTR_TAG):
            return None
        if len(arguments) < 2 or not isinstance(arguments[-1], viba_ast.TypeRef):
            return None
        spelled = self.evaluate(arguments[-1], scope)
        if _stopped(spelled):
            return None
        named = _member_tag_of(spelled.ok_value)
        if _stopped(named):
            return None
        return named.ok_value

    def _lazy_argument(self, node, scope=()):
        """Result: the `_Given` this argument is, with its value not computed.

        What travels is a getter; the host calls it if and when it wants that
        argument, in the environment it hands over.
        """
        if isinstance(node, viba_ast.HintBlock):
            return Ok(None)
        tag, inner = _addressed(node)
        return Ok(_Given(tag, _Getter(self, inner, scope)))


def _slots_of(chain):
    """A function's argument slots in the source.

    The first element is the result type and the last one is the body: a chain in the
    source the call ends on, or documentation, or nothing at all when the chain is
    only a function type. Everything between them is an argument.
    """
    elements = _elements(chain)[1:]
    if elements and isinstance(elements[-1], (viba_ast.HintBlock, viba_ast.Partial)):
        elements = elements[:-1]
    return [element for element in elements
            if not isinstance(element, viba_ast.HintBlock)]


def _call_parts(node):
    """A call in the source as (head, arguments in source order).

    A closure kept as a value is that same call in the source, so applying more
    arguments to one is only taking it apart again.
    """
    source = []
    while isinstance(node, viba_ast.Partial):
        source.append(node.argument)
        node = node.function
    return node, list(reversed(source))


class _HostArgument:
    """An argument in the source of a function-typed slot, while the host holds it.

    A slot spelled as a function type — `$get_v (T <- $env Environment)` — asks
    for a function of the environment, so the argument spelled there is not
    computed here: this carries the expression in the source and the call it belongs
    to, and the host runs it with an environment of its choosing. A host that
    does not call it never computes it.

    **At most once**: what the expression answered for the first environment is
    handed back for every later one, so a value the host asks for twice is
    computed once — an argument is one argument.
    """

    def __init__(self, node, scope, pending, module, owner, file=None,
                 source_module=None, name="", origin=None):
        self.node = node
        self.scope = scope              # the block the argument appears in
        self.pending = pending
        self.module = module
        self.owner = owner
        self.file = file                # the module the argument appears in
        self.source_module = source_module                # where the names in the source resolve
        self.origin = origin            # the activation that gave it, if it is known
        self.name = name                # the module's name, for messages
        self.answer = None              # the Result, once it is worked out
        self.environ = None             # the environment it was called with
        self.closure = False            # the value a name stands for, once asked for

    def closure_of(self):
        """The value this argument stands for without an environment, or None.

        A name that stands for a closure (`add << $a 40`) is that closure already:
        evaluating it answers the call in the source, and no environment is needed. A
        call still owing an argument (`f << $x`) is not: it has to run, and
        evaluating it here would compute it. The answer is kept, and asking is
        only what the host does when it hands the argument straight back.
        """
        if self.closure is not False:
            return self.closure
        self.closure = None
        activation = self.pending.activation
        if activation is not None:
            answer = _taking_a_design(
                lambda: activation.evaluate(self.node, self.scope))
            if isinstance(answer, Ok) and _is_a_source_call(answer.ok_value):
                self.closure = answer.ok_value.node
        return self.closure

    def __call__(self, environ, *arguments):
        if self.answer is None:
            self.answer = _taking_a_design(lambda: self._compute(environ, arguments))
        if not isinstance(self.answer, Ok):
            raise _Raised(self.answer)  # a stop is reported as it is, not turned into a value
        value = self.answer.ok_value
        if (isinstance(self.node, viba_ast.TypeRef)
                and isinstance(value, _VibaData)
                and isinstance(value.node.data, viba_ast.Partial)):
            # The name given is itself a closure: what the host gets is that closure, not the name.
            return value.node
        return _argument_value(_as_given_value(value))

    def _compute(self, environ, arguments=()):
        pending = self.pending
        source = pending.activation
        source_module = pending.source_module or pending.module
        given = _as_environ_value(environ)
        if self.environ is None:
            self.environ = given
        # The host hands an environment over, so the argument runs in it — in a
        # child of the module it came from, that is where the names in the source
        # resolve. The declaration that named the slot is `self.module`.
        #
        # When that module is the one that gave the call, the activation carries
        # **its own arguments**: taking a definition of it may take `args`, and
        # the arguments a module was called with are not a property of its text.
        module_in_source = self.source_module or source_module
        origin = getattr(self, "origin", None)
        if origin is not None and origin.module is module_in_source:
            given_args, given_members = origin.args, origin.members
        elif module_in_source is source.module:
            given_args, given_members = source.args, source.members
        else:
            given_args, given_members = None, None
        caller = _Activation(source.runner, module_in_source,
                             given.obj if _is_environ_value(given) else None,
                             self.name, self.file, given_args,
                             members=given_members)
        if isinstance(self.node, viba_ast.Partial):
            head, _source = _call_parts(self.node)
            if isinstance(head, viba_ast.Partial):
                # The piece here is a closure (the stored call): the call it stands for has not
                # been given an environment yet, so it is what is handed back.
                answer = caller.evaluate(self.node, self.scope)
                if not isinstance(answer, Ok):
                    return answer
                return answer
        return caller._apply_without_environ(self.node, self.scope, given, arguments)


def _function_slot(pending, index):
    """The `(T <- $env Environment)` a slot asks for, or None.

    A function type is `T <- $env Environment`: the result is the left of the
    exponent and the environment is what it is called with. The result is what
    the host's answer has to fit, so that is what comes back. A chain is taken
    apart result-first whether it is spelled as one (`A <- B <- C`) or already
    canonicalized (`ExponentChain`), the way every layer takes it.
    """
    if index >= len(pending.elements):
        return None
    source = pending.elements[index]
    inner = source.type if isinstance(source, viba_ast.Tagged) else source
    if isinstance(inner, (viba_ast.Exponent, viba_ast.ExponentChain)):
        parts = _elements(inner)
        return parts[0] if parts else None
    return None


def _handed_to_host(pending, index, value):
    if isinstance(value, _HostArgument):
        return value
    if _function_slot(pending, index) is not None and _is_a_source_call(value):
        return _HostArgument(value.node.data, pending,
                             pending.module, pending.source,
                             source_module=pending.activation.module if pending.activation else None,
                             name=pending.activation.name if pending.activation else "",
                             origin=pending.activation)
    return _argument_value(value)


def _stored_arguments(value):
    """(head, arguments) for a call kept as a value, in source order.

    What the call stored is the **values** it was given, each with the module it was
    put in; a function-typed one is stored as the call it stands for and is taken
    from the chain instead. Both land in one list, in the order the source has them.
    """
    head, stored = _call_parts(value.node.data)
    stored_values = value.given or []
    arguments = []
    for index, piece in enumerate(stored):
        tag, remembered = (stored_values[index] if index < len(stored_values)
                           else (None, None))
        arguments.append(_Given(tag, remembered) if remembered is not None else piece)
    return head, arguments


def _module_in_source(value):
    """The module whose text this piece is — where its names resolve, or None.

    A piece that travelled — a closure stored as a value, an argument handed to
    another module — is taken again in the module it came from, so that `F` means
    there what it meant where it appears. A host value has none.
    """
    if not isinstance(value, _VibaData):
        return None
    return value.source_module


def _closure_module(value):
    """The module a stored closure came from, or None when it says."""
    return _module_in_source(value)


def _bindings_in_source(value):
    """The names a decision bound for the file this piece appears in, or None.

    A closure a chosen file built is taken again on its own — as an argument, or
    through `_in_module` — and the names that file only *names* still have to
    stand for the argument parts the decision bound them to. The activation that
    takes it carries them (`_VibaData.bindings`), the same way it carries the
    module the text came from.
    """
    if not isinstance(value, _VibaData):
        return None
    return value.bindings


def _is_a_source_call(value) -> bool:
    """Whether this value is a call serialized rather than an answer.

    A closure kept as a value is the chain it was made from (`f << $a 1`), a
    name kept as a value is the call it stands for, and a generic application
    whose decision answers a function chain is that call too
    (viba/core/viba-pattern.md), so all three take arguments by being applied to. Viba
    data that is an answer — a literal, a product — does not.
    """
    return (isinstance(value, _VibaData)
            and isinstance(value.node.data,
                           (viba_ast.Partial, viba_ast.TypeRef, viba_ast.TypeApp)))


def _host_give(function, item):
    """Give one argument to what the environment handed over, or say why not.

    A member of the environment counts its own slots and takes the values in
    source order. Anything else that was handed an argument is named by its
    kind, and the message stays the same between runs — an object's repr would
    differ from run to run.
    """
    if isinstance(function, _HostFunction):
        return function.give(item)
    if isinstance(function, _GetArgs):
        return function.give(item)
    if isinstance(function, _IsSubType):
        return function.give(item)
    if isinstance(function, _VibaData):
        return VibaProgramErr(f"{function.node!r} is not a function: it is a value")
    if isinstance(function, _Host):
        return VibaProgramErr(f"{type(function.obj).__name__} is not a function")
    return VibaProgramErr(f"{type(function).__name__} is not a function")


def _required_arguments(func) -> int:
    """How many arguments a host callable insists on.

    A member whose parameter is the empty product is called with no argument at
    all; a callable whose signature cannot be taken is held to insist on one, the way every
    environment member used to.
    """
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return 1
    return sum(1 for parameter in parameters
               if parameter.default is inspect.Parameter.empty
               and parameter.kind in (parameter.POSITIONAL_ONLY,
                                      parameter.POSITIONAL_OR_KEYWORD))


def _is_environ_value(value) -> bool:
    """Whether this value is an environment — giving one is what execution is."""
    return isinstance(value, _Host) and isinstance(value.obj, Environment)


def _as_environ_value(value):
    """An environment a host handed over, as a value this run can give on.

    The host side speaks plain objects and `VObject`s, while inside a run an
    environment is the `_Host` that carries it; a node that gives the
    environment is viba data and stays one. That is the same pair `_answer`
    answers with, so this only says which of the two it is.
    """
    if isinstance(value, _HostArgument):
        return value
    if _is_environ_value(value):
        return value
    if isinstance(value, Environment):
        return _Host(value)
    answer = _given_value(value)
    if _is_environ_value(answer) or isinstance(answer, _VibaData):
        return answer
    return None


class _Pending(Function):
    """A call not yet given an environment: a function or a module, and what it has been given.

    It lives inside one chain. When the chain ends it either runs (the
    environment is in, so the arguments must be complete) or becomes viba_data —
    the function's name and the arguments already computed, which is a closure.
    That is why a half-given call cannot be stored, and why the state of having
    no environment is itself a serializable value.
    """

    def __init__(self, kind, activation=None, head=None, source="", name="",
                 module=None, source_module=None, elements=(), runner=None,
                 module_name=None, bindings=(), pattern_env=None, slots=None,
                 source_bindings=None, design=None):
        self.kind = kind                     # "func" | "module"
        self.activation = activation         # func: the module its definition appears in
        self.head = head                     # the function- or module-name node it is spelled as
        self.source = source               # how the source has it: for people and the closure
        self.name = name or source          # the name the host finds the implementation by
        self.module = module                 # module the parameters are declared in: type checks
        self.source_module = source_module or module           # the module this call appears in
        self.elements = list(elements)       # the arguments, in source order
        self.runner = runner                 # the module: who runs it
        self.module_name = module_name
        self.environ = None                  # the environment; giving it means execute
        self.given = {}                      # argument index -> value
        self.given_tags = {}                 # argument index -> the tag it was spelled with
        self.bindings = bindings             # parameter names the decision bound: the file's own body takes them
        self.pattern_env = pattern_env       # the chosen pattern file: this call runs in its own sub-environment
        self.params_override = slots         # the parameter table with the bindings put in
        self.source_bindings = source_bindings   # the decision that owns the module this call appears in
        self.design = design                 # what this call stands for, when a value says it
        self.appends_environ = False         # the environment goes on the call the body answers
        self.member_tag = None               # the member the interpreter answers itself (`$len`)

    @classmethod
    def func(cls, activation, head, source, owner_module, elements, name="",
             source_module=None, source_bindings=None):
        return cls("func", activation=activation, head=head, source=source,
                   name=name, module=owner_module, source_module=source_module,
                   elements=elements, source_bindings=source_bindings)

    @classmethod
    def module(cls, runner, module, module_name, head, source_module=None,
               bindings=(), pattern_env=None, slots=None, source_bindings=None,
               design=None):
        return cls("module", runner=runner, head=head, source=module_name,
                   module=module, source_module=source_module, module_name=module_name,
                   bindings=bindings, pattern_env=pattern_env, slots=slots,
                   source_bindings=source_bindings, design=design)

    def params(self):
        """(params, problem): this call's parameters, environment among them.

        A call of a chosen pattern file takes them from that file's `__decl__`
        with the decision's bindings already put in (`params_override`), so a
        parameter the file only names (`Arg0`) carries the tag the argument was
        spelled with — both for matching an argument to its slot and for the product `args`
        the file takes it back from. A plain module call takes its own `__decl__`.
        """
        if self.params_override is not None:
            return self.params_override, None
        return _module_params(self.module)

    def arg_slots(self):
        """(slots, problem): the same, less the environment (the call's rule).

        A plain module call asks `_module_arg_slots`, which also says when a
        module that runs declares no `__decl__` at all.
        """
        if self.params_override is None:
            return _module_arg_slots(self.module)
        return ([(tag, source)
                 for tag, source, is_env, _slot in self.params_override
                 if not is_env], None)

    def takes_environ(self) -> bool:
        """Whether this call is still waiting for its environment.

        A module call is: the environment either fills its `$env Env` parameter or
        is the one its own answer still wants. A function call is when its chain
        gives that parameter and it has not been given yet.
        """
        if self.environ is not None:
            return False
        if self.kind == "module":
            return True
        slot = self.environ_slot()
        return slot is not None and slot not in self.given

    def declares_environ(self) -> bool:
        """Whether the declaration this call is taken against gives `$env Env`.

        With that parameter the environment is one of the call's members and the
        body takes it as `args.env`; without it the environment is no member, and
        it is appended to the call the body answers (`_finish`).
        """
        params, _problem = self.params()
        return any(is_env for _tag, _source, is_env, _slot in (params or []))

    def _the_env_name(self, parent) -> str:
        """The name of the sub-environment this call runs in.

        The module's name in the source, or — when a pattern file was chosen —
        that file's whole name (`sequential_step.300`), so that a data path can be
        read back against the code: every layer says which module (and which of its
        files) runs there.

        The layer above may already carry that name — a generic module call is
        named by the file it chose (`sequential_impl.200`) — and then the file's
        number alone says the rest of it: repeating a name the path already ends
        with would say nothing more.
        """
        if self.pattern_env and _ends_with_name(parent, self.source):
            return self.pattern_env
        return self.source

    # ---- what this call is ----

    @property
    def slots(self):
        """Each slot's tag, or None for a position."""
        return [element.tag if isinstance(element, viba_ast.Tagged) else None
                for element in self.elements]

    def slot_tags(self):
        """The tags of the slots this pending call fills, in order — a module's
        slots come from its `__decl__`, a function's from its chain."""
        if self.kind == "module":
            return [tag for tag, _source in (self.arg_slots()[0] or [])]
        return self.slots

    def environ_slot(self):
        """Where the environment goes among a function's slots; a module has
        none — there it is not an argument but the execution itself."""
        if self.kind != "func":
            return None
        for index, element in enumerate(self.elements):
            if isinstance(element, viba_ast.Tagged) and element.tag == ENVIRON_TAG:
                return index
        return None

    def index_for(self, node):
        """Which slot this argument in the source goes to, or None when there is none
        (then `give` reports it)."""
        tag, _ = _addressed(node)
        index, _problem = self.slot_for(tag)
        return index

    def slot_for(self, tag):
        """(index, problem) for an argument in the source: by its tag, or the next free
        slot when it carries none.

        A tag is a parameter's own name, so a tag that names a slot has exactly one
        slot to go to: given twice, the second is not another parameter but the same
        one again, and one of the two arguments would be lost (`viba/core/viba-style.md` §9).
        A tag that names no slot is the tag of the piece itself (`$x 1`), and those
        go to the next free slot that takes a product, one after another.
        """
        slots = self.slots
        if len(self.given) == len(slots):
            return None, f"{self.source} takes no more arguments"
        if tag is not None:
            if tag not in slots:
                # This tag is no slot's name: it is the tag of the *piece itself* —
                # a product of one member is spelled as that member (`$x 1`). It
                # goes to the next free slot when that slot takes a product
                # (`Any`, `Object`, or a product chain); anywhere else the tag is
                # still a mistake.
                free = [one for one in range(len(slots))
                        if one not in self.given and _takes_a_product(self.slot_in_source(one))]
                if free:
                    return free[0], None
                return None, f"{self.source} takes no {tag} argument"
            index = slots.index(tag)
            if index in self.given:
                return None, f"{self.source} was given {tag} twice"
            return index, None
        free = [one for one in range(len(slots)) if one not in self.given]
        if not free:
            return None, f"{self.source} takes no more arguments"
        return free[0], None

    def slot_in_source(self, index):
        """The type spelled on the slot at this index (the environment slot
        included for a function; a module's slots are its `__decl__` parameters)."""
        if self.kind == "module":
            slots, _problem = self.arg_slots()
            source = [one for one in (slots or [])]
            return source[index][1] if index < len(source) else None
        return self.elements[index] if index < len(self.elements) else None

    def ready(self) -> bool:
        """Whether the call can run: the environment is in and every argument."""
        if self.environ is None:
            return False
        if self.kind == "module":
            slots, _problem = self.arg_slots()
            return len(self.given) == len(slots or [])
        return len(self.given) == len(self.elements)

    def missing(self):
        """Why this call cannot run, or None when it can."""
        if self.kind == "module":
            return self._module_missing()
        if self.member_tag is not None:
            wanted = self._member_missing()
            if wanted is not None:
                return f"{self.source}: {wanted}"
        left = [_slot_name(index, self.slots[index])
                for index in range(len(self.elements)) if index not in self.given]
        if not left:
            return None
        return (f"{self.source}: was given {len(self.given)} of its "
                f"{len(self.elements)} arguments: {', '.join(left)} missing")

    def _member_missing(self):
        """What one of the six still wants, in the words that member itself uses.

        The environment is no part of this: it is the call's rule, not an input of
        the work, so a member chain that has it is complete as far as the member
        is concerned — what is left is the member's own arguments, and the one it
        takes first is what these say. Nothing given yet is no such message: that
        is a call short of its arguments like any other.
        """
        tag = self.member_tag
        if tag == GET_ATTR_TAG:
            if self._member_given("$value") is None:
                return None
            if self._member_given("$name") is None:
                return "a member is taken by a name, and none was given"
            return None
        if tag == FIRST_CASE_INDEX_TAG:
            if self._member_given("$args") is None:
                return "a case index asks for the arguments, and none were given"
            if self._member_given("$func_arg_types") is None:
                return "a case index asks for the list of argument types, and none was given"
            return None
        if tag in (GET_ITEM_TAG, IN_TAG, LEN_TAG):
            if self._member_given("$container") is None:
                return None
        elif self._member_given("$table") is None:
            return None
        if tag == GET_ITEM_TAG and self._member_given("$address") is None:
            return ("an element is taken by an address — an int or a str — "
                    "and none was given")
        if tag == IN_TAG and self._member_given("$piece") is None:
            return "a container is asked about a piece, and none was given"
        return None

    def _module_missing(self):
        slots, problem = self.arg_slots()
        if problem is not None:
            return f"module {self.module_name!r}: {problem}"
        if not slots:
            return None
        left = [_slot_name(index, tag)
                for index, (tag, _source) in enumerate(slots) if index not in self.given]
        if not left:
            return None
        return (f"module {self.module_name!r} was given {len(self.given)} of its "
                f"{len(slots)} parameters: {', '.join(left)} missing")

    # ---- taking arguments ----

    def give(self, tag, value):
        """Put one computed argument in the slot it goes to."""
        if self.kind == "module":
            return self._give_module(tag, value)
        return self._give_func(tag, value)

    def _the_parameter_taking_the_rest(self, slots):
        """The index of the `...` parameter this call has already given, or None.

        An argument whose tag names no parameter joins that parameter's product
        (`_one_more_member`); a call with no `...` parameter, or one whose `...`
        parameter is not given yet, has none — there the argument is a mistake.
        """
        for one in range(len(slots)):
            if _takes_the_rest(slots[one][1]) and one in self.given:
                return one
        return None

    def _give_to_the_rest(self, index, tag, value):
        """Give one argument to the `...` parameter, as one more member of its product."""
        product, problem = _one_more_member(self.given[index], tag, value, self.source_module)
        if problem is not None:
            return problem
        self.given[index] = product
        return Ok(self)

    def _member_slot_for(self, tag):
        """(index, problem) for an argument of a member the interpreter answers.

        The environment is the member's own first parameter and no argument lands
        on it: an argument the source tags with the name of one of the member's
        other parameters goes to that one, and any other — no tag at all
        (`$len << xs`), or the tag of the piece itself, which is how a step of
        `sequential` remembers where its answer goes (`$x 2`) — goes to the first
        of the member's own parameters that is free. The environment is given under
        `$env`, or as an environment (`_give_func` below).
        """
        slots = self.slots
        environ = self.environ_slot()
        own = [one for one in range(len(slots))
               if one != environ and one not in self.given]
        if not own:
            return None, f"{self.source} takes no more arguments"
        if tag is not None and tag in slots:
            index = slots.index(tag)
            if index == environ:
                return index, None
            if index in self.given:
                return None, f"{self.source} was given {tag} twice"
            return index, None
        return own[0], None

    def _give_func(self, tag, value):
        if self.environ is not None and (tag == ENVIRON_TAG
                                         or (tag is None and _is_environ_value(value))):
            # The environment is the call's rule, and a call runs in one: given twice
            # it is the same rule twice. A value that is an environment fills that
            # parameter when it carries no tag (an argument tagged `$a` is `$a`, even
            # when what it holds is an environment), so that is where this is said.
            return VibaProgramErr(f"{self.source} was given {ENVIRON_TAG} twice")
        if (self.member_tag is not None and not _is_environ_value(value)
                and tag != ENVIRON_TAG):
            index, problem = self._member_slot_for(tag)
        else:
            index, problem = self.slot_for(tag)
        if problem is not None:
            return VibaProgramErr(problem)
        if index == self.environ_slot():
            # The environment every call runs in: a value that is one, or — for the
            # members the interpreter answers itself, whose answers are computed from
            # their own arguments — the `nil` the interpreter's own chains spell there (`xs[1]`,
            # viba/exec/viba-interpreter.md). The parameter is required all the same: any other
            # value is no environment.
            if not _is_environ_value(value) and not (self.member_tag is not None
                                                    and _is_nil(value)):
                return VibaProgramErr(f"{self.source} was not given an {ENVIRON_TYPE}")
            self.given[index] = value
            self.given_tags[index] = tag
            # Either way this call has one, and that is what `takes_environ` and
            # `ready` ask about.
            self.environ = value.obj if _is_environ_value(value) else value
            return Ok(self)
        wanted = _function_slot(self, index)
        if wanted is not None and isinstance(value, _Getter):
            # A function-typed slot takes the call in the source: not computed here, but when the
            # host calls it, in the environment the host gave (`_HostArgument`).
            self.given[index] = _HostArgument(
                value.node, value.scope, self, self.module, self.source,
                value.file, source_module=value.source_module, name=value.name,
                origin=getattr(value, "origin", None))
            self.given_tags[index] = tag
            return Ok(self)
        self.given[index] = value
        self.given_tags[index] = tag
        return Ok(self)

    def _give_module(self, tag, value):
        slots, problem = self.arg_slots()
        if problem is not None:
            return VibaProgramErr(f"module {self.module_name!r}: {problem}")
        # The environment is not an argument: it is the executing step, recognized by value or
        # by the $env tag.
        if self.environ is None and (tag == ENVIRON_TAG or _is_environ_value(value)):
            if not _is_environ_value(value):
                return VibaProgramErr(
                    f"module {self.module_name!r} was not given an {ENVIRON_TYPE}: "
                    f"its {ENVIRON_TAG} parameter asks for {ENV_TYPE}")
            if self.declares_environ():
                # The module declares `$env Env`: that parameter is where the environment
                # goes. A chosen pattern file runs in its own sub-environment
                # (`_the_env_name`), so the path is still serialized and can be
                # replayed — the caller need not give a sub-environment of its own.
                self.environ = (sub_env(value.obj, self._the_env_name(value.obj))
                                if self.pattern_env else value.obj)
                return Ok(self)
            # No `$env Env` parameter: the environment is no member of this call — the body
            # cannot give `args.env` — and this call runs in a sub-environment of its own,
            # named by the module. What the body answers is a call that still wants the
            # environment, so the environment is appended to it (`_finish`): that is how
            # `apply << f << args << env` becomes `f << 1 << 2 << env`.
            self.environ = sub_env(value.obj, self._the_env_name(value.obj))
            self.appends_environ = True
            return Ok(self)
        if not slots:
            # This module takes only the environment: there is no argument besides it, so
            # anything given is wrong.
            return VibaProgramErr(
                f"module {self.module_name!r} needs an {ENVIRON_TYPE}: its "
                f"{DEF_NAME} takes no other parameters")
        tags = [one for one, _source in slots]
        own_tag = None
        if tag is not None:
            if tag not in tags:
                # This tag is no parameter's name: it is the tag of the *piece
                # itself* — a product of one member is spelled as that member
                # (`$x 1`). It goes to the next free parameter that holds a
                # product (`Any`, `Object`, or a product chain) and keeps its tag
                # there; anywhere else the tag is still a mistake.
                free = [one for one in range(len(slots))
                        if one not in self.given and _takes_a_product(slots[one][1])]
                if not free:
                    # A parameter spelled `...` takes the rest of the arguments: the
                    # product it already holds gets this one as another member.
                    rest = self._the_parameter_taking_the_rest(slots)
                    if rest is not None:
                        return self._give_to_the_rest(rest, tag, value)
                    return VibaProgramErr(
                        f"module {self.module_name!r} takes no {tag} argument: its "
                        f"{DEF_NAME} parameters are {_source_slots(slots)}")
                index = free[0]
                own_tag = tag
            else:
                index = tags.index(tag)
                if index in self.given:
                    return VibaProgramErr(
                        f"module {self.module_name!r} was given {tag} twice")
        else:
            free = [one for one in range(len(slots)) if one not in self.given]
            if not free:
                rest = self._the_parameter_taking_the_rest(slots)
                if rest is not None:
                    return self._give_to_the_rest(rest, None, value)
                return VibaProgramErr(
                    f"module {self.module_name!r} takes no more arguments: its "
                    f"{DEF_NAME} parameters are all given")
            index = free[0]
        self.given[index] = _kept_as_its_own_tag(own_tag, value)
        return Ok(self)

    # ---- finishing ----

    def fire(self):
        """Run it: the environment is in and every argument is given."""
        if self.member_tag is not None:
            return self._answer_member()
        if self.kind == "module":
            return self._run_module_call()
        return self._call_host()

    # ---- the members the interpreter answers itself ----

    def _member_given(self, tag: str):
        """The value given for that slot of a member's own signature."""
        index = self.slot_tags().index(tag)
        return self.given.get(index)

    def _answer_member(self):
        """The work of one of the six: the members the interpreter answers.

        What each takes is the signature's own slots (`interpreter_member_chain`),
        the environment among them — required, the way every call's is. Nothing here
        is computed from that environment: the answer comes from the member's own
        arguments alone, so a chain given `nil` answers what one given an environment
        answers. It is still the environment of the call, and `$get_attr` and
        `$get_item` give it to what they took, as the environment that call runs in
        (`_give_the_rest`).
        """
        activation = self.activation
        tag = self.member_tag
        if tag == LEN_TAG:
            return activation._container_len(self._member_given("$container"))
        if tag == KEYS_TAG:
            return activation._container_keys(self._member_given("$table"))
        if tag == IN_TAG:
            return activation._in_container(self._member_given("$container"),
                                            self._member_given("$piece"))
        if tag == GET_ITEM_TAG:
            return activation._take_item(self._member_given("$container"),
                                         self._member_given("$address"))
        if tag == FIRST_CASE_INDEX_TAG:
            return activation._first_case_index(self._member_given("$args"),
                                                self._member_given("$func_arg_types"))
        return self._take_the_named_member()

    def _take_the_named_member(self):
        """`$get_attr`: the member the name spells, taken from the value given first.

        With nothing spelled after the name, that member is the answer — a value,
        or the call it stands for, handed on as it is. With arguments after the
        name, the member is called as a method of the value it came from: the
        value is its first argument, and the rest follow (`apply_chain` gives
        them, in the environment this member call was given).
        """
        activation = self.activation
        owner = self._member_given("$value")
        named = _member_tag_of(self._member_given("$name"))
        if _stopped(named):
            return named
        taken = activation._take_member(_Member(named.ok_value), owner)
        if _stopped(taken):
            return taken
        return taken

    def _member_call_data(self):
        """This call as the source has it: the member at the head, and its own
        arguments — the environment left out, the way every closure leaves it out.
        """
        node = viba_ast.Member(self.member_tag)
        environ_slot = self.environ_slot()
        for index in sorted(self.given):
            if index == environ_slot:
                continue
            piece = _travelling_piece(self.given[index], self.activation)
            if piece is None:
                continue                # a host value: it does not travel
            tag = self.given_tags.get(index)
            node = viba_ast.Partial(node, viba_ast.Tagged(tag, piece) if tag else piece)
        return VObject(reflect_access, self.descriptor(node), node)

    def as_viba_data(self):
        """Without an environment this pending call is viba data — a closure.

        The function's name and the arguments already computed, serialized back as
        the chain they came from. Only viba_data goes in: that is what makes the
        closure serializable, and it is the same thing every function and module
        answers with.
        """
        if self.member_tag is not None:
            # A member the interpreter answers is spelled as its own chain: the
            # member at the head, and the arguments it was given after it.
            return Ok(_VibaData(self.call_viba_data()))
        node = self.head
        tags = self.slot_tags()
        kept = []
        for index in sorted(self.given):
            value = self.given[index]
            if isinstance(value, _Getter):
                return VibaProgramErr(
                    f"{self.source}: the {_slot_name(index, tags[index])} argument "
                    f"is computed only when it is wanted, so it cannot be stored: "
                    f"give it in the chain that runs")
            if isinstance(value, _HostArgument):
                # A function-typed slot was handed the call in the source itself, which
                # is viba_data: the closure is that call, waiting for an
                # environment.
                piece = value.node
            elif isinstance(value, _VibaData):
                piece = value.node.data
            else:
                return VibaProgramErr(
                    f"{self.source}: a closure holds viba_data only; the "
                    f"{_slot_name(index, tags[index])} argument is not")
            tag = tags[index]
            kept.append((tag, value if isinstance(value, _VibaData) else None))
            node = viba_ast.Partial(node, viba_ast.Tagged(tag, piece) if tag else piece)
        return Ok(_VibaData(VObject(reflect_access, self.descriptor(node), node,
                                    function=VibaFunction(self.name, self.module)),
                            source_module=self.source_module, given=kept,
                            bindings=self.source_bindings))

    def descriptor(self, node):
        """What the design calls this piece.

        For a closure that is the call in the source itself — the head name — and not
        the type it would have once executed: the node is the call as it stands,
        and the spelling of a value comes from its own piece.
        """
        if self.member_tag is not None:
            # A chain headed by one of the interpreter's own members is the call
            # that member's signature spells, so that is the type it is described
            # by — the way a closure named by a function is described by that
            # function's own type and not by what it would answer.
            return descriptor_of(AstNodeType(interpreter_member_chain(self.member_tag),
                                             BUILTIN_MODULE))
        if isinstance(node, viba_ast.Partial):
            if self.design is not None:
                return self.design
            design = self._head_design()
            if design is not None:
                # The head names a value this call was given: the call is described
                # by that value's own design, not by the slot the source gave it,
                # which may say nothing but `Any`.
                return design
            return descriptor_of(AstNodeType(self.head, self.source_module))
        return descriptor_of(AstNodeType(node, self.source_module))

    def _head_design(self):
        """What the head of this call stands for, when a value here says it."""
        value = self._head_value()
        if not isinstance(value, _VibaData):
            return None
        return value.design()

    def _head_value(self):
        """The value the head names, when it names a member of this call's arguments."""
        if self.activation is None:
            return None
        path = viba_ast.source_path(self.head)
        if path is None:
            return None
        head, dot, tag = path.rpartition(".")
        if not dot:
            return None
        definition = _definition(self.activation.module, head)
        if definition is None or not _is_get_args_call(definition.body):
            return None
        return self.activation._as_given("$" + tag)

    def declaring_module_name(self) -> str:
        """The module this step is declared in, as it was imported (`foo.bar`)."""
        return _module_name_of(self.module)

    def declaring_module_path(self) -> str:
        """The same module taken as a path: `/foo/bar`."""
        return _module_path_of(self.module)

    def full_name(self) -> str:
        """The whole name of this step: the module it is declared in, and its name there.

        A step is asked as `get_func(<module>, <name>)` — the module as it was
        imported, and the name the step has in that module — and serialized as data
        it is the one string `<module>.<name>`, which is what `__dyn_call__` carries
        and splits at the last dot (viba/exec/viba-interpreter.md).
        """
        module = self.declaring_module_name()
        return f"{module}.{self.name}" if module else self.name

    def call_viba_data(self):
        """The call itself in the form that can be run again: a name that travels.

        A step is implemented under a name, and that name is what the host was
        asked for; spelled as data it can be taken from any module, without the
        one this call appears in. So the call goes out as

            __dyn_call__ << "<name>" << <the arguments, in source order>

        with the tags the call gave (a parameter's own name is not put back:
        `builtin.add << 1 << 2` stays as the source has it).

        The environment is no argument of the call but the executing of it, so it
        is no part of the call's data: it is left out wherever it appears, and
        what is left is the closure. Everything else in the source travels, functions
        and closures included: the argument of a function-typed slot is the call
        in the source itself, which is viba data, so it can be serialized and
        taken back. The side that takes values can make the same call again from
        this result alone.
        """
        if self.member_tag is not None:
            # The five the interpreter answers have no name a host could be asked
            # for: the member itself is the head, and the arguments follow it.
            return self._member_call_data()
        dynamic = viba_ast.TypeRef(DYN_CALL_NAME)
        node = viba_ast.Partial(dynamic, viba_ast.Constant(self.full_name()))
        environ_slot = self.environ_slot()
        for index in sorted(self.given):
            if index == environ_slot:
                continue                    # the environment
            piece = _travelling_piece(self.given[index], self.activation)
            if piece is None:
                continue                    # a host value: it does not travel
            tag = self.given_tags.get(index)
            node = viba_ast.Partial(node, viba_ast.Tagged(tag, piece) if tag else piece)
        return VObject(reflect_access, self.descriptor(node), node)


    def _call_host(self):
        """Every slot is filled: the environment's compute side implements it."""
        environ = self.environ
        compute = getattr(environ, "compute", None)
        if compute is None:
            return VibaProgramErr(
                f"{self.source}: the environment carries no compute side")
        module_path = self.declaring_module_path()
        name = self.full_name()
        call = self.call_viba_data()
        try:
            host = compute.get_func(self.declaring_module_name(), self.name)
        except EnvironmentApiInvalidArgumentErr as answered:
            return answered            # an api of the host's said so itself
        except Exception as exc:            # the host is the host's business
            return UnderlyingOpErr(
                f"{REASON_GET_FUNC_RAISED}: get_func({self.declaring_module_name()!r}"
                f", {self.name!r}) raised {exc!r}",
                module_path, name, call)
        failure = _handed_back_failure(host)         # ... it answered the failure
        if failure is not None:
            return _completed(failure, module_path, name, call)
        if host is None:
            return _not_implemented(module_path, name, call)
        handed = [_handed_to_host(self, index, self.given[index])
                  for index in range(len(self.elements))]
        try:
            answer = host(*handed)
        except _Raised as raised:                # ... or stopped inside a getter
            return raised.result
        except Exception as exc:
            return UnderlyingOpErr(f"{REASON_RAISED}: {self.name} raised {exc!r}",
                                   module_path, name, call)
        failure = _handed_back_failure(answer)    # ... the implementation answered it
        if failure is not None:
            return _completed(failure, module_path, name, call)
        return _answer(self.name, answer, module_path, name, call)

    def _run_module_call(self):
        """Every parameter of `__decl__` is in: hand them to the module, as one product.

        A `$env Env` parameter is one of those members (`args.env`); a call that
        declares none was handed the environment as a piece of its own, and that
        environment goes on to the call this module answers (`passes_environ`)."""
        params, problem = self.params()
        if problem is not None:
            return VibaProgramErr(f"module {self.module_name!r}: {problem}")
        nodes = []
        pairs = []
        members = []
        for tag, _source, is_env, index in params or []:
            if is_env:
                members.append((tag, _Host(self.environ)))
                continue
            value = self.given.get(index)
            if value is None:
                return VibaProgramErr(
                    f"module {self.module_name!r} is not ready to run")
            if not isinstance(value, _VibaData):
                return VibaProgramErr(
                    f"module {self.module_name!r}: the {_slot_name(index, tag)} argument "
                    f"is not viba data, so it cannot be part of {DEF_NAME}")
            nodes.append(viba_ast.Tagged(tag, value.node.data) if tag else value.node.data)
            pairs.append((tag, value))
            members.append((tag, value))
        if not nodes:
            # Only the environment: that is what this call received, no other member (it is
            # what `args.env` goes through).
            args = _VibaData(viba_data(None))
        elif len(nodes) == 1:
            descriptor = pairs[0][1].node.descriptor
            if isinstance(nodes[0], viba_ast.Tagged):
                # A member is addressed by tag too: that slot holds the value's descriptor and the
                # tag is added outside.
                descriptor = descriptor_of_tagged(nodes[0].tag, descriptor,
                                                  nodes[0], self.source_module)
            # The members are the values the call was given, not the text it was
            # spelled with: `args.f` hands back the very value, its module among
            # them (`_the_members`).
            args = _VibaData(VObject(reflect_access, descriptor, nodes[0]),
                             members=pairs)
        else:
            chain = viba_ast.ProductChain(nodes)
            args = _VibaData(VObject(
                reflect_access,
                descriptor_of_values(chain, self.source_module, pairs and [p[1] for p in pairs]), chain),
                members=pairs)
        answer = _run_module(self.runner, self.module, self.environ, self.module_name,
                             None, args, members=members, bindings=self.bindings,
                             passes_environ=self.appends_environ,
                             at=getattr(self.head, "lineno", 0) or 0)
        if _stopped(answer):
            return answer
        # `interpret` hands the node out; inside a run a module's answer is a
        # value like any other, so it goes back into the value model.
        node = answer.ok_value
        return Ok(_VibaData(node) if isinstance(node, VObject) else _Host(node))


class _GetArgs(Step):
    """`__get_args__ << __decl__`: the arguments this call was handed.

    Taken as a type, the same call answers the product of `__decl__`'s parameters
    (viba.is_sub_type takes it that way); run, it answers the product the module
    received, the environment among its members — which is how a module takes the
    environment (`args = __get_args__ << __decl__`, then `args.env`). What it is
    given is the module's own `__decl__`: what a call received is not a property
    of the text it came with.
    """

    __slots__ = ("activation",)

    def __init__(self, activation):
        self.activation = activation

    def give(self, item):
        """One argument — the module's `__decl__` — and this call's arguments."""
        if self.activation.args is None:
            return VibaProgramErr(
                f"{GET_ARGS_NAME} is the arguments of a module call, and no module "
                f"call is running here")
        return Ok(self.activation.args)


class _IsSubType(Step):
    """`__is_sub_type_value__ << sub << sup`: the judgment, with no environment.

    The two arguments are types, or a value (the judgment takes its runtime
    type) and a type. It answers a bool; a value that is no type is a program
    error, the way the judgment itself says it.
    """

    __slots__ = ("given",)

    def __init__(self, given=None):
        self.given = list(given or [])

    def filled(self) -> bool:
        return len(self.given) >= 2

    def run(self):
        return self._answer(self.given)

    def give(self, item):
        values = self.given + [item.value]
        if len(values) < 2:
            return Ok(_IsSubType(values))
        return self._answer(values)

    def _answer(self, values):
        from viba.is_sub_type import is_sub_type

        def type_of(value):
            """The type a value stands for: what its descriptor resolves to.

            The judgment compares two source types structurally, so both sides are
            taken the same way: a leaf keeps the piece it is (`_walk` reads a
            constant as its literal type and `nil` as the unit), and a piece no
            descriptor covers is the type its module has it in.
            """
            node = getattr(value, "node", None)
            resolvable = getattr(getattr(node, "descriptor", None),
                                 "resolvable_type", None)
            if resolvable is not None:
                return resolvable
            data = getattr(node, "data", None)
            if data is None:
                return None
            return AstNodeType(data, getattr(value, "source_module", None)
                               or _NO_MODULE)

        sub_type = type_of(values[0])
        sup_type = type_of(values[1])
        if sub_type is None or sup_type is None:
            return VibaProgramErr(
                f"{IS_SUB_TYPE_VALUE_NAME} takes two types: this argument is not one")
        judged = is_sub_type(sub_type, sup_type, config=language_config)
        if isinstance(judged, Err):
            return judged
        return Ok(_VibaData(viba_data(judged.ok_value)))


class _HostFunction(Function):
    """A function the host hangs off the environment: `args.env.sub_env`.

    An environment member is no step of the program: `get_func` was never asked
    for it — the environment carries it. So it is no `$call` either, and one of
    them refusing what a program handed it is reported as an
    `EnvironmentApiInvalidArgumentErr`: which api, and what it was given. The
    environment itself is not among those arguments — it is the api's own value,
    and it does not travel (viba/exec/viba-interpreter.md, the section on `__dyn_call__`).
    """

    def __init__(self, name: str, func, slots: int = 1, given=None, pieces=None):
        self.name = name
        self.func = func
        self.slots = slots
        self.given = list(given or [])       # the values the api is called with
        self.pieces = list(pieces or [])     # the same, as the data that travels

    def filled(self) -> bool:
        """Whether every argument it asked for is in."""
        return len(self.given) >= self.slots

    def run(self):
        """Run it: a chain that ends with every argument in makes the call."""
        return self._call(self.given)

    def give(self, item):
        values = self.given + [_argument_value(item.value)]
        pieces = self.pieces + [(item.tag, _travelling_piece(item.value))]
        if len(values) < self.slots:
            return Ok(_HostFunction(self.name, self.func, self.slots, values, pieces))
        return self._call(values, pieces)

    def as_callable(self):
        """The host calls it like any other function: the arguments go in, the
        answer comes out. A wrong or missing argument raises, the way a host
        callable's own failures do."""
        def call(*arguments):
            values = list(self.given)
            for argument in arguments:
                values = values + [_argument_value(argument)]
            if len(values) < self.slots:
                raise VibaProgramErr(
                    f"{self.api_name} is still waiting for arguments")
            answer = self._call(values)
            if not isinstance(answer, Ok):
                raise answer
            return answer.ok_value
        return call

    @property
    def api_name(self) -> str:
        """Which api this is, as the design names a member: `Environment.sub_env`.

        `builtin.viba` declares the environment's own members under that type, and
        a member a host hung on an environment of its own is named the same way.
        """
        return f"{ENVIRON_TYPE}.{self.name}"

    def _call(self, values, pieces=None):
        """Run it: the environment's own api, and what that api says.

        What it answers goes through the same door every answer does. What it
        refuses — its own failure data handed back, or an exception out of the
        host's own member, which is how these apis say what they cannot take — is
        an `EnvironmentApiInvalidArgumentErr`: which api, and what it was given.
        """
        api = self.api_name
        arguments = _arguments_data(self.pieces if pieces is None else pieces)
        try:
            answer = self.func(*values)
        except _Raised as raised:            # a stop inside a getter crosses it
            return raised.result
        except Exception as exc:
            if isinstance(exc, InterpretError):
                return exc                   # it said so itself, in viba's own words
            return EnvironmentApiInvalidArgumentErr(
                f"{REASON_RAISED}: {api} raised {exc!r}", api, arguments)
        failure = _handed_back_failure(answer)
        if failure is not None:
            return failure                   # it answered the failure itself
        return _answer(api, answer)


class _ImportedModule(Module):
    """The module a run-time `__import__` answered: a name space, not a value.

    It carries the module as this run has it (loaded, parsed, remembered under
    its path) and the name it was asked for, so `d.X` is what that module
    defines under `X` and `d.X << …` is that call. A generic is taken this way
    too: `d[T]` is the application `_application_decision` decides, and a member
    is taken of the file that decision picks. It is no data: a run that answers
    one answers a name space, and that is not viba data
    (viba/exec/viba-interpreter.md, the section on `__import__`).
    """

    __slots__ = ("module", "name")

    def __init__(self, module, name):
        self.module = module
        self.name = name


def _the_paths_of(environ):
    """(paths, problem): where the environment of an `__import__` looks.

    The environment's `viba_path` is the list, the way a run's is
    (`_Runner.__init__`); no environment is this run's own path, which the
    runner already carries.
    """
    if environ is None:
        return None, None
    viba_path = getattr(environ, "viba_path", None)
    if viba_path is None:
        return [], None
    if not isinstance(viba_path, (str, os.PathLike)):
        return None, (f"{IMPORT_NAME}: viba_path is a string of directories "
                      f"(or one path), not {type(viba_path).__name__}")
    return ([Path(one) for one in os.fspath(viba_path).split(":") if one], None)


class _Import(Step):
    """`__import__ << env << "a.b.c"`: the module, taken while the run is going.

    The environment says where the name is looked up (`viba_path`, and the
    directory of the file that gave the call) and `nil` leaves that to this
    run's own path; the name is a `str`, literal or data. The interpreter
    answers the name itself (`_resolve`), so a module's own definition cannot
    shadow it, and what it answers is the module, not a piece of data
    (`_ImportedModule`).
    """

    __slots__ = ("activation", "source", "environ", "environ_given", "name")

    def __init__(self, activation, environ=None, environ_given=False, name=None):
        self.activation = activation
        self.source = IMPORT_NAME
        self.environ = environ         # the environment, when one was given
        self.environ_given = environ_given   # nil is the environment given, and none
        self.name = name               # the module name, as the value it was given

    def give(self, tag, value):
        """The environment first (or nil), then the module name; then it runs.

        What it was given is kept in the call it answers with, not in this one:
        the same `__import__` may be taken more than once (`f = __import__`).
        """
        if not self.environ_given:
            if _is_environ_value(value):
                return Ok(_Import(self.activation, value.obj, True))
            if _is_nil(value):
                return Ok(_Import(self.activation, None, True))
            return VibaProgramErr(
                f"{self.source} was given no {ENVIRON_TYPE}: the first "
                f"argument is the environment (or nil)")
        if self.name is not None:
            return VibaProgramErr(
                f"{self.source} takes the environment and the module name, "
                f"and nothing else")
        return _Import(self.activation, self.environ, True,
                       value).fire()

    def missing(self):
        """Why it cannot run: what it was not given."""
        if not self.environ_given:
            return (f"{self.source} was given no {ENVIRON_TYPE}: give it one, "
                    f"or nil")
        return f"{self.source}: was given no module name"

    def fire(self):
        """Take the module the name stands for, where the program asks."""
        name = _symbol_text(self.name)
        if name is None:
            return VibaProgramErr(
                f"{self.source}: the name is a str, and this is no string")
        paths, problem = _the_paths_of(self.environ)
        if problem is not None:
            return VibaProgramErr(problem)
        found = self.activation.runner.imported(name, self.activation.file, paths)
        if _stopped(found):
            return found
        return Ok(_ImportedModule(found.ok_value, name))


class _DynCall(Step):
    """A call whose name is data: `__dyn_call__`.

    The name a step is implemented under travels as a string, so a call spelled
    this way can be taken from any module: no module has to know the name, and
    nothing has to say which module the call appears in. The interpreter
    answers the name itself (`_call_target`), so it is never asked of
    `get_func`, and a module's own definition cannot shadow it.

    `__dyn_call__ << "<name>" << …` is the step `get_func(module_path, name)`
    implements — `(__dyn_call__ << env << "a.b.c" << args…)` is
    `(a.b.c << env << args…)`. It asks the host, not the file system: a module
    call is given by its name (`demo << env`), not this way.

    The environment comes in the way it always does — by value, or under `$env` —
    then the name, and the rest are the
    arguments in source order, tags kept: the tags are how the same call is
    serialized back out (`call_viba_data`).
    """

    __slots__ = ("activation", "source", "environ", "name",
                 "given", "given_tags")

    def __init__(self, activation, source):
        self.activation = activation
        self.source = source            # how the source has it: for people and for errors
        self.environ = None               # the environment: giving it is what runs it
        self.name = None                  # the name, as the value it was given
        self.given = []                   # the arguments, in source order
        self.given_tags = []              # the tag each of them was spelled with

    def give(self, tag, value):
        """Put one argument where it goes: the environment, the name, the rest."""
        if self.environ is None and (tag == ENVIRON_TAG or _is_environ_value(value)):
            if not _is_environ_value(value):
                return VibaProgramErr(f"{self.source} was not given an {ENVIRON_TYPE}")
            self.environ = value.obj
            return Ok(self)
        if self.name is None:
            self.name = value
            return Ok(self)
        self.given.append(value)
        self.given_tags.append(tag)
        return Ok(self)

    def missing(self):
        """Why it cannot run, or None when it can: the name it was given."""
        if self.name is None:
            return f"{self.source}: was given no name to call"
        return None

    def fire(self):
        """Run it: the name is data, so that is what says what is being called."""
        if self.environ is None:
            return VibaProgramErr(
                f"{self.source}: was given no {ENVIRON_TYPE} to run in")
        name = _symbol_text(self.name)
        if name is None:
            return VibaProgramErr(
                f"{self.source}: the name is a str, and this is no string")
        return self._call_the_name(name)

    def as_viba_data(self):
        """This call without an environment: a closure, the way every call is one.

        The name and the arguments are data already, so what the side that
        takes it gets is the same call, one environment short of running — give
        it one and it runs.
        """
        return _VibaData(self.call_viba_data())

    def _call_the_name(self, name: str):
        """`__dyn_call__`: the step that whole name spells, asked of the host.

        The name is `<module>.<name>` — the module as it was imported, then the name
        the step has in it — so the host is asked `get_func(<module>, <name>)`, the
        module being the part before the last dot. A name with no dot is a step of
        the module this call appears in.
        """
        environ = self.environ
        compute = getattr(environ, "compute", None)
        if compute is None:
            return VibaProgramErr(
                f"{self.source}: the environment carries no compute side")
        module, dot, own = name.rpartition(".")
        if not dot:
            module, own = _module_name_of(self.activation.module), name
        module_path = _module_path_of_name(module)
        call = self.call_viba_data()
        try:
            host = compute.get_func(module, own)
        except EnvironmentApiInvalidArgumentErr as answered:
            return answered                   # an api of the host's said so itself
        except Exception as exc:                  # the host is the host's business
            return UnderlyingOpErr(
                f"{REASON_GET_FUNC_RAISED}: get_func({module!r}, {own!r}) "
                f"raised {exc!r}", module_path, name, call)
        failure = _handed_back_failure(host)      # ... it answered the failure
        if failure is not None:
            return _completed(failure, module_path, name, call)
        if host is None:
            return _not_implemented(module_path, name, call)
        values = [environ] + [_argument_value(value) for value in self.given]
        try:
            answer = host(*values)
        except _Raised as raised:                 # ... or stopped inside a getter
            return raised.result
        except Exception as exc:
            return UnderlyingOpErr(f"{REASON_RAISED}: {name} raised {exc!r}",
                                   module_path, name, call)
        failure = _handed_back_failure(answer)    # ... the implementation answered it
        if failure is not None:
            return _completed(failure, module_path, name, call)
        return _answer(name, answer, module_path, name, call)

    def call_viba_data(self):
        """This call as the source has it: the name, the value, and the arguments.

        What `_Pending.call_viba_data` answers with, taken the same way, so a call
        that stops inside a `__dyn_call__` is reported as the call that was made.
        What the design calls this piece is the head it is spelled as and no more —
        the name being data, the type layer has nothing to reduce. A host value —
        the environment above all — does not travel: another run makes its own.
        """
        node = viba_ast.TypeRef(self.source)
        leading = [self.name]
        for value in leading:
            piece = _travelling_piece(value, self.activation)
            if piece is not None:
                node = viba_ast.Partial(node, piece)
        for tag, value in zip(self.given_tags, self.given):
            piece = _travelling_piece(value, self.activation)
            if piece is None:
                continue                    # a host value: it does not travel
            node = viba_ast.Partial(node, viba_ast.Tagged(tag, piece) if tag else piece)
        return VObject(reflect_access,
                        descriptor_of(AstNodeType(viba_ast.TypeRef(self.source),
                                                  _NO_MODULE)), node)


def _travelling_piece(value, activation=None):
    """What a computed value is spelled as in a call, or None for a host value.

    A call kept as a value travels as the call it is (`_Pending.call_viba_data`),
    and data is serialized with `activation` taking it, so a piece that is a call is
    serialized in the form that runs again (`_Activation._travelling_data`). Without
    an activation — the pieces a host function kept, with no run to take names in —
    a value is serialized as its own data.
    """
    if isinstance(value, _VibaData):
        return (activation._travelling_data(value) if activation is not None
                else value.node.data)
    if isinstance(value, _HostArgument):
        # An argument in the source of a function-typed slot: the call it gave, taken the
        # same way a value is — a name the host is asked for by name travels as the
        # call it stands for.
        return (activation._name_as_call(value.node) if activation is not None
                else value.node)
    if isinstance(value, _DynCall):
        return value.as_viba_data().node.data
    if isinstance(value, _Pending) and value.kind == "func":
        return value.call_viba_data().data
    return None


def _arguments_data(pieces):
    """The arguments an api was given, as one piece of viba data, or None.

    What travels is what can be serialized: the environment is not among them
    (it is the api's own value) and neither is any other host value. One argument
    is that piece, several are a product of them in source order, none is `nil`.
    """
    nodes = [viba_ast.Tagged(tag, piece) if tag else piece
             for tag, piece in pieces if piece is not None]
    if not nodes:
        return None
    if len(nodes) == 1:
        return nodes[0]
    return viba_ast.ProductChain(nodes)


def _slot_name(index: int, tag) -> str:
    return tag if tag else f"#{index + 1}"


def _source_slots(slots) -> str:
    return ", ".join(_slot_name(index, tag) for index, (tag, _source) in enumerate(slots))


def _answer(name, answer, module_path: str = None,
            full_qualified_func_name: str = None, call=None):
    if isinstance(answer, _HostArgument):
        # The host hands that call in the source straight back: the value it stands for is this call.
        # The closure the name stands for is worked out by `__call__`, so ask it once here.
        # The host hands that call in the source straight back: the value it stands for is this call.
        closure = answer.closure_of()
        if closure is not None:
            return Ok(_VibaData(closure))
        return Ok(_VibaData(VObject(
            reflect_access, descriptor_of(AstNodeType(answer.node, answer.module)),
            answer.node)))
    """Result: what a host function answered, as a value.

    A `VObject` is taken as it is, an `Environment` stays a host value, and
    `None` is `nil` the way it is in the builder. A plain Python value lands
    as a leaf — but only a scalar one: a list, a dict, a callable or any other
    object has no leaf to be, and guessing one would put a piece into the
    viba_data that no design asked for. Given a step (`module_path`), that refusal
    is a failure of it; without one — a value a host is handing back into a call,
    or what an environment api answered — it is a plain `VibaProgramErr`.
    """
    if isinstance(answer, VObject):
        return Ok(_VibaData(answer))
    if isinstance(answer, Environment):
        return Ok(_Host(answer))
    if answer is not None and not isinstance(answer, (bool, int, float, str)):
        msg = (f"{name} answered {type(answer).__name__}, "
               f"which is no leaf: answer a VObject, a scalar, or None")
        if module_path is not None:
            return UnderlyingOpErr(f"{REASON_NO_LEAF}: {msg}", module_path,
                                   full_qualified_func_name, call)
        return VibaProgramErr(msg)
    node = viba_ast.Nil() if answer is None else viba_ast.Constant(answer)
    return Ok(_VibaData(VObject(reflect_access,
                                 descriptor_of(AstNodeType(node, _NO_MODULE)), node)))


class _SourceTags(viba_ast.NodeTransformer):
    """`tagged[<symbol>, T]` put in by a decision → the tag it spells.

    A decision hands a symbol over as the string a `pattern` line extracted, so
    after the substitution a parameter the chosen file only *names* is that
    string; the parameter table takes tags, so the application is folded here
    (`viba/pattern.py` takes the same application wherever a design is taken).
    """

    def __init__(self, module):
        self.module = module

    def visit_TypeApp(self, node):
        node = self.generic_visit(node)
        got = tagged_type_of(node, self.module)
        if isinstance(got, Ok) and got.ok_value is not None:
            return got.ok_value
        return node


def _symbol_text(value):
    """The string a value spells when it is one, or None.

    A symbol travels as a string: a decision gave the string the `pattern` line
    extracted, and a host may hand one over. Anything else is no symbol.
    """
    if not isinstance(value, _VibaData):
        return None
    source = value.node.data
    if isinstance(source, viba_ast.Constant) and isinstance(source.value, str):
        return source.value
    return None


def _address_of(value):
    """(kind, address) for a value `$get_item` is given, or (None, None).

    The address travels as a value: an int is a position, a str is a key, and
    anything else addresses nothing (`viba/core/data/viba-reflect.md`, the two address steps).
    `True` is no int here — it is the bool literal it is spelled as.
    """
    if not isinstance(value, _VibaData):
        return None, None
    source = value.node.data
    if isinstance(source, viba_ast.Constant):
        if isinstance(source.value, str):
            return "key", source.value
        if isinstance(source.value, int) and not isinstance(source.value, bool):
            return "index", source.value
    return None, None


def _member_tag_of(value):
    """The tag a value names when it is a symbol string, or why it names none.

    `$get_attr` takes a member by this name, so the name has to be one:
    letters, digits and `_`, not starting with a digit.
    """
    text = _symbol_text(value)
    if text is None:
        return VibaProgramErr("a member is taken by the name a string spells, "
                              "and this is no string")
    symbol = symbol_of(text)
    if symbol is None:
        return VibaProgramErr(symbol_problem(text))
    return Ok(tag_of(symbol))


def _elements(node):
    if isinstance(node, viba_ast.ExponentChain):
        return list(node.elements)
    if isinstance(node, viba_ast.Exponent):
        return _elements(node.result) + [node.argument]
    return [node]


def _key_links(node) -> set:
    """The indexes in `_elements` whose link is `<=` (1 is the first argument)."""
    if isinstance(node, viba_ast.ExponentChain):
        return set(node.keys)
    links = []
    current = node
    while isinstance(current, viba_ast.Exponent):
        links.append(isinstance(current, viba_ast.PureExponent))
        current = current.result
    links.reverse()
    return {index for index, is_key in enumerate(links, start=1) if is_key}


def _binding_hints(pairs):
    """`{ x is binded to 1 }` for each argument a closure was already given.

    The declaration of a closure is what it still asks for; the arguments it was
    given are gone from the chain, so each is written down beside it in a hint
    block of its own — one argument per block, so the declaration is read one
    binding at a time.
    """
    hints = []
    for tag, kept in pairs:
        piece = "a host value"
        if isinstance(kept, _VibaData):
            piece = viba_ast.unparse_type(kept.node.data)
        name = f"{tag[1:]} " if tag else "an argument "
        hints.append(f" {name}is binded to {piece} ")
    return hints


def _remaining_chain(body, given_tags):
    """The chain a closure still asks for: the result, then the slots not given.

    An argument already given is gone from the declaration; the ones left keep
    the link they had (`<=` stays `<=`). A given argument with no tag fills the
    next untagged slot, the way the call filled it.
    """
    elements = _elements(body)
    result, arguments = elements[0], elements[1:]
    keys = _key_links(body)
    positional = sum(1 for tag in given_tags if tag is None)
    chain = result
    for index, element in enumerate(arguments, start=1):
        tag = element.tag if isinstance(element, viba_ast.Tagged) else None
        if tag is not None and tag in given_tags:
            continue
        if tag is None and positional > 0:
            positional -= 1
            continue
        link = (viba_ast.PureExponent if index in keys else viba_ast.Exponent)
        chain = link(chain, element)
    return chain


__all__ = ["interpret", "exec", "Environment", "EnvironmentStorage", "EnvironmentCompute",
           "viba_data", "snapshot_path", "get_snapshot", "put_snapshot",
           "replayed"]
