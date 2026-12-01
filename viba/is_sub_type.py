"""Subtype judgment over the Type model: is_sub_type(sub, sup) -> Result[bool].

Consumes Type values only (viba.type); nothing above the type level is
visible here.

Ok(True/False) is the judgment. Err reports malformed input, never a
judgment: a product that gives the same tag twice -> Err, and so are
the other malformations named below. `...` is judged like any type: on the sup
side it is the rest marker, whose residents are a tagged type and a product type
(and a sum whose branches all are); on the sub side an open type fits an open
type and `Any`, and nothing else.

Semantics (per design): there are no nominal types — a name is an
alias of its source form, and judgment is structural throughout.
- Every definition unfolds to its body and is compared structurally
  (B = A * $find bool <: A, and X[T] = list[T] gives X[int] the
  body of list[int]). A definition reference that cannot be unfolded
  — a bare generic name, whose parameters have no actuals — compares
  by name, which is all that is left of it.
- Cycles are taken coinductively (equi-recursive types), and the
  assumption is the greatest fixed point: a (sub, sup) pair already in
  flight is true. `Tree[T] = $leaf T * $kids list[Tree[T]]` is
  therefore its own unfolding, `MyList[T] = $head T * $tail MyList[T]
  | nil` and the same type under another name are each other's
  subtype, and a definition that reaches only itself (`Loop[T] =
  Loop[T]`) is the largest type: it is both a subtype and a supertype
  of anything it is compared with: whoever spells such a definition
  gives their design a type everything fits.
- Leaves compare by family: literal(v) <: base iff same family;
  literal <: literal iff equal values; never <: T; T <: never iff
  T is never (only never fits a never branch).
- AstNodeType wrapping inline structure (sums, products, tuples,
  exponents, type applications) is compared structurally, recursing
  at the Type level whenever a side lifts to a Type (TypeRef
  resolution, constants).
- Products compose by inlining: an untagged member that unfolds to a
  product contributes that product's own members, recursively, and an
  untagged member that unfolds to the product unit (nil, or a name
  bound to it) contributes nothing — `A * $z T` carries A's tags, and
  `Object * $a int` is `$a int` in both directions. Any other
  untagged member is one positional member, paired with the other
  side's positionals in order. Tags hold the members together, so the
  same tag twice in one product (inlined, or as the source has it) is
  malformed input: Err. So is a chain that never reaches a body
  because it comes back to a definition it is already expanding — `A = A *
  $x int` spells A as itself, and an alias or a generic can close the
  same loop.
- TypeRef resolves through module_get_type in its own container
  module (lexical scoping); when that fails, the env_get bindings of
  the side's AstNodeType stack are consulted, innermost first (this
  is how free names — e.g. generic parameters — get their meanings).
  A TypeRef the judgment actually reaches and cannot resolve by
  either channel is malformed: the check aborts with Err
  (UnresolvedTypeError caught at the boundary). Unfolding a definition
  body can reach such a name; that is then a Err, not a False.
- Functions (exponent chains) compare as functions: the result
  covariantly, the arguments contravariantly, position by position
  from $arg0. Only functions compare with functions (never, the
  bottom, fits anywhere and is handled before this). The sub is first
  brought to the sup's arity: shorter it is padded with never at its
  end, longer it is cut, the sup never moving. So
  (int <- $a int <- $b str) <: (int <- $a int) holds (the extra
  argument is one the sup never asks about) and (int <- $a int) <:
  (int <- $a int <- never) holds too (the never it is padded with is
  what the sup asks for), while (int <- $a int) <:
  (int <- $a int <- $b bool) does not: padding never does not answer a
  bool.
- A chain whose result is never (`never <- A`) is an exponent like any
  other: result covariant, argument contravariant, so never <- B <:
  never <- A iff A <: B. When the caller named terminators, two
  further takes apply to its branches: a branch is matched by a
  terminator, or by a field that counts as `never <- branch`, and a sub
  that only copies the application matches nothing. With no terminators
  named, the exponent rule is all there is and never <- B <: never <- B
  holds.
- Literal containers: ListLiteral[a, b, c] is a resident of
  list[a | b | c] (containment: every element fits the union);
  SetLiteral likewise; DictLiteral[(k, v), ...] of
  dict[k_union, v_union]. The reverse is False, and so is
  mixing container families.
- The memo table maps (sub_key, sup_key) to the result in flight; the
  walk's own (node pair, module pair, env pair) table is the
  coinductive assumption above it.
"""

from viba import viba_ast
from viba.partial import (environment_result_problem, get_args_product,
                          module_as_function, product_elements, reduce_partial)
from viba.pattern import reduce_application, tagged_type_of
from viba.type import (
    PartialError,
    AnyType,
    AstNodeType,
    BoolLiteralType,
    BoolType,
    BUILTIN_MODULE,
    BuiltinGenericType,
    DuplicateTagError,
    Err,
    FixedIntType,
    FloatLiteralType,
    FloatType,
    InlineCycleError,
    IntLiteralType,
    IntType,
    ModuleType,
    NeverType,
    Ok,
    Result,
    StrLiteralType,
    StrType,
    Type,
    NilType,
    UnresolvedTypeError,
    module_get_type,
)

_BASE_TYPES = (BoolType, IntType, FloatType, StrType)
_LITERAL_TYPES = (BoolLiteralType, IntLiteralType, FloatLiteralType, StrLiteralType)
_BASE_OF_LITERAL = {
    BoolLiteralType: BoolType,
    IntLiteralType: IntType,
    FloatLiteralType: FloatType,
    StrLiteralType: StrType,
}
_SUM_NODES = (viba_ast.Sum, viba_ast.SumChain)
_PROD_NODES = (viba_ast.Product, viba_ast.ProductChain)
_EXP_NODES = (viba_ast.Exponent, viba_ast.ExponentChain)
ENVIRON_TAG = "$env"
GET_ARGS_NAME = "__get_args__"


def is_sub_type(sub: Type, sup: Type, terminators=frozenset(), config=None) -> Result:
    """Ok(True/False) is the judgment; Err reports malformed input.

    `terminators` names the types in the source a never-headed chain accepts
    where `never` itself would do. The core is told, not told about: which
    word that is belongs to the layer that uses the chain.

    `config` is the same value the address layer takes its names by
    (`VibaReflectConfig`: `never_eqv` and `nil_eqv`, the source names that
    stand for the units). A name in either set is that unit here too, bare
    or applied — `U[{...}]` is the unit when `U` is one — so a layer that
    parks documentation in such a block gets it bypassed instead of
    resolved. Such an argument is also not a position: documentation drops
    out of a function's argument list, so `A <- B <- U[{...}]` and
    `A <- U[{...}] <- B` are both `A <- B`. A unit the source has as a plain
    name does keep its position (it is the nil of the product, and nil is a
    real slot in a tuple). Nothing named, nothing bypassed.
    """
    try:
        return Ok(_Checker(terminators, config).check(sub, sup))
    except UnresolvedTypeError as exc:
        return Err(str(exc))
    except PartialError as exc:
        return Err(str(exc))
    except DuplicateTagError as exc:
        return Err(str(exc))
    except InlineCycleError as exc:
        return Err(str(exc))


# The units in the source a config can name: shared, so a substituted unit keeps
# one node and the memo keys stay put.
_UNIT_NIL = viba_ast.Nil()
_UNIT_NEVER = viba_ast.Never()


def _has_code_block(node) -> bool:
    """A {...} somewhere under this piece, behind tags and applications too."""
    return any(isinstance(part, viba_ast.HintBlock) for part in viba_ast.walk(node))


class _Checker:
    def __init__(self, terminators=frozenset(), config=None):
        self.terminators = frozenset(terminators)
        self.nil_eqv = frozenset(getattr(config, "nil_eqv", ()) or ())
        self.never_eqv = frozenset(getattr(config, "never_eqv", ()) or ())
        self.memo: dict = {}
        self._walk_memo: dict = {}
        self._walking: set = set()
        self._env_stacks = {"sub": [], "sup": []}
        self._unfolding: set = set()
        self._unfolded: dict = {}
        self._decisions: dict = {}        # (id(node), id(module)) -> the decision
        self._partial_memo: dict = {}     # (node, module, side, env) -> what it reduced to

    # ------------------------------------------------------------------
    # Type-level dispatch
    # ------------------------------------------------------------------

    def check(self, sub: Type, sup: Type) -> bool:
        sub_key = _type_key(sub, self._env_ids("sub"))
        sup_key = _type_key(sup, self._env_ids("sup"))
        key = (sub_key, sup_key)
        if key in self.memo:
            return self.memo[key]
        pushed = self._push_envs(sub, sup)
        try:
            result = self._check_uncached(sub, sup)
        finally:
            self._pop_envs(pushed)
        self.memo[key] = result
        return result

    def _push_envs(self, sub: Type, sup: Type):
        """An AstNodeType carrying env_get scopes its own free names."""
        pushed = []
        for side, t in (("sub", sub), ("sup", sup)):
            self._push_one(side, t, pushed)
        return pushed

    def _push_one(self, side: str, t, pushed):
        env = getattr(t, "env_get", None)
        if env is None:
            return
        self._env_stacks[side].append(env)
        pushed.append(side)

    def _pop_envs(self, pushed):
        for side in pushed:
            self._env_stacks[side].pop()

    def _env_ids(self, side: str) -> tuple:
        return tuple(id(e) for e in self._env_stacks[side])

    def _resolve_name(self, name: str, module: ModuleType, side: str) -> Result:
        """Module definitions win; a product member comes next; the side's
        env_get supplements (innermost binding first) — the free-variable
        channel."""
        resolved = module_get_type(module, name)
        if isinstance(resolved, Ok):
            return resolved
        member = self._product_member_type(name, module, side)
        if member is not None:
            return member
        envs = reversed(self._env_stacks[side])
        hits = (e(name) for e in envs)
        return next((h for h in hits if isinstance(h, Ok)), resolved)

    def _product_member_type(self, name: str, module: ModuleType, side: str):
        """`args.a` taken as a type: the `$a` member's declared type.

        A member of a product is addressed by its tag, and that is what a dotted
        name does — `args.a` is `int` when the call was handed an `$a`, and
        `args.env` is `Env`. A definition whose body is a call is the value that
        call answers (`args = __get_args__ << __decl__`), so its product is taken
        from there. The value layer takes the same name as the argument the call
        was given (viba/exec/viba-interpreter.md): one name, two layers, what it denotes
        each time. None when the head is no product.
        """
        head, dot, tag = name.rpartition(".")
        if not dot or not head:
            return None
        body, container_module = self._head_body(head, module, side)
        if body is None:
            return None
        if isinstance(body, viba_ast.Partial):
            body, container_module = self._partial(body, container_module, side)
        for factor in product_elements(body):
            if isinstance(factor, viba_ast.Tagged) and factor.tag == "$" + tag:
                return Ok(AstNodeType(factor.type, container_module))
        return None

    def _head_body(self, name: str, module: ModuleType, side: str):
        """(body, container_module) for the name, following aliases to the end."""
        seen = set()
        while name not in seen:
            seen.add(name)
            resolved = self._resolve_name(name, module, side)
            if not isinstance(resolved, Ok) or not isinstance(resolved.ok_value, AstNodeType):
                return None, module
            entry = resolved.ok_value
            node = entry.ast_node
            if isinstance(node, viba_ast.TypeDefinition):
                node = node.body
            if not isinstance(node, viba_ast.TypeRef):
                return node, entry.container_module
            name, module = node.name, entry.container_module
        return None, module

    def _tagged_side(self, sn, s_mod, sp, p_mod):
        """Take `tagged[...]` as the tag it spells, on either side; else None.

        The symbol is a string in the source, or a name this comparison resolves
        — the `env_get` channel a chosen file carries is one of those names
        (`_resolve_name`), which is what lets a `__decl__` build a tag out of the
        symbol a `pattern` line extracted.
        """
        for node, module, side in ((sn, s_mod, "sub"), (sp, p_mod, "sup")):
            got = tagged_type_of(node, module, self._symbol_resolver(side))
            if isinstance(got, Err):
                raise UnresolvedTypeError(got.msg)
            if got.ok_value is None:
                continue
            if side == "sub":
                return self._walk(got.ok_value, module, sp, p_mod)
            return self._walk(sn, s_mod, got.ok_value, module)
        return None

    def _symbol_resolver(self, side: str):
        """`resolve(name, module)` -> the string that name stands for, or None.

        A name means a string here in three ways: it is one in the source (the
        definition holds the string), it is a plain definition holding one
        (definitions are transparent here, `_unwrap_definition`), or it is a
        generic parameter an application bound to a string argument — an
        unfolding keeps that argument as the literal the name means
        (`_meaning`), so the literal is read directly.
        """
        def resolve(name, module):
            resolved = self._resolve_name(name, module, side)
            if isinstance(resolved, Err):
                return None
            meaning = resolved.ok_value
            if isinstance(meaning, StrLiteralType):
                return meaning.value
            source_form = getattr(meaning, "ast_node", None)
            if isinstance(source_form, viba_ast.TypeDefinition):
                source_form = source_form.body
            if (isinstance(source_form, viba_ast.Constant)
                    and isinstance(source_form.value, str)):
                return source_form.value
            return None
        return resolve

    def _lift(self, node, module: ModuleType, side: str):
        """Lift a Constant, TypeRef, Nil or Never to a Type; else None.
        An unresolvable TypeRef is malformed."""
        if isinstance(node, viba_ast.Constant):
            return _literal_type(node.value)
        if isinstance(node, viba_ast.Nil):
            return NilType()
        if isinstance(node, viba_ast.Never):
            return NeverType()
        # Any is not lifted: what it is *below* depends on the type on the
        # other side (`Any * nil` is Any, `Any | int` is Any), so the walk
        # decides it. AnyType serves the Type-level API, and the top rule
        # (`sup is AnyType`: everything fits) is what the walk asks first.
        if isinstance(node, viba_ast.TypeRef):
            return self._lift_ref(node, module, side)
        return None

    def _lift_ref(self, node, module: ModuleType, side: str):
        resolved = self._resolve_name(node.name, module, side)
        if isinstance(resolved, Err):
            # Why it is unresolved is more useful than "unresolved": a generic name, a module
            # name — each is spelled out in its own message.
            raise UnresolvedTypeError(resolved.msg)
        return resolved.ok_value

    def _check_uncached(self, sub: Type, sup: Type) -> bool:
        if isinstance(sub, NeverType):
            return True
        if isinstance(sup, AnyType):
            return True                     # Any is the top: everything fits
        if isinstance(sub, AnyType):
            return isinstance(sup, AnyType)     # Any is only below Any
        if isinstance(sup, (NeverType, NilType)):
            return type(sub) is type(sup)
        result = self._probe_leaves(sub, sup)
        if result is not None:
            return result
        if isinstance(sup, AstNodeType) and isinstance(sub, AstNodeType):
            return self._check_ast_pair(sub, sup)
        if isinstance(sup, AstNodeType) and isinstance(sup.ast_node, viba_ast.HintBlock):
            return isinstance(sub, NilType)     # hint block: no members, the unit is its resident
        return False

    def _probe_leaves(self, sub: Type, sup: Type):
        probes = (self._check_base, self._check_literal, self._check_builtin_name)
        results = (probe(sub, sup) for probe in probes)
        return next((r for r in results if r is not None), None)

    def _check_base(self, sub: Type, sup: Type):
        if isinstance(sup, FixedIntType):
            # A width is the set of integers it holds: a literal fits when its
            # value does, and another width fits when its range does.
            if isinstance(sub, IntLiteralType):
                return sup.minimum <= sub.value <= sup.maximum
            if isinstance(sub, FixedIntType):
                return (sup.minimum <= sub.minimum
                        and sub.maximum <= sup.maximum)
            return False
        if isinstance(sub, FixedIntType):
            return isinstance(sup, IntType)
        if type(sup) not in _BASE_TYPES:
            return None
        return type(sub) is type(sup) or _BASE_OF_LITERAL.get(type(sub)) is type(sup)

    def _check_literal(self, sub: Type, sup: Type):
        if not isinstance(sup, _LITERAL_TYPES):
            return None
        return isinstance(sub, type(sup)) and sub.value == sup.value

    def _check_builtin_name(self, sub: Type, sup: Type):
        """A builtin container with no arguments is its name."""
        if isinstance(sup, BuiltinGenericType):
            return isinstance(sub, BuiltinGenericType) and sub.name == sup.name
        return None

    # ------------------------------------------------------------------
    # AstNodeType pairs
    # ------------------------------------------------------------------

    def _check_ast_pair(self, sub: AstNodeType, sup: AstNodeType) -> bool:
        sn, s_mod = _unwrap_definition(sub)
        sp, p_mod = _unwrap_definition(sup)
        both_generic = isinstance(sn, viba_ast.GenericDefinition)
        if both_generic and isinstance(sp, viba_ast.GenericDefinition):
            return self._same_generic(sn, s_mod, sp, p_mod)
        return self._walk(sn, s_mod, sp, p_mod)

    def _same_generic(self, sn, s_mod, sp, p_mod) -> bool:
        """Two bare generic names: the same name, and nothing else.

        A generic with no arguments has no parameters bound, so there is no
        body to unfold; the name is all that can be compared. The module the
        source has it in is how it was resolved, not part of the type.
        """
        return sn.name == sp.name

    # ------------------------------------------------------------------
    # Structural walk over viba.viba_ast nodes
    # ------------------------------------------------------------------

    def _walk(self, sn, s_mod: ModuleType, sp, p_mod: ModuleType) -> bool:
        # A unit a config names is bypassed, not resolved: the name alone is
        # what the layer said it is, so it answers before anything unfolds.
        sn = self._config_unit_node(sn)
        sp = self._config_unit_node(sp)
        # Names unfold, `<<` is given, and both can hand the other work (`A = B`
        # with `B = X << Y`): run them until neither has anything left.
        sn, s_mod = self._normalize(sn, s_mod, "sub")
        sp, p_mod = self._normalize(sp, p_mod, "sup")
        sn = self._config_unit_node(sn)
        sp = self._config_unit_node(sp)
        senv, penv = self._env_ids("sub"), self._env_ids("sup")
        key = (id(sn), id(sp), id(s_mod), id(p_mod), senv, penv)
        if key in self._walking:
            return True  # coinductive assumption (design: the assumption table)
        if key in self._walk_memo:
            return self._walk_memo[key]
        self._walking.add(key)
        result = self._walk_inner(sn, s_mod, sp, p_mod)
        self._walking.discard(key)
        self._walk_memo[key] = result
        return result

    def _unfold_ref(self, node, module: ModuleType, side: str):
        """A TypeRef is transparent unless it names a generic: it unfolds,
        name after name, to the bound body, whose own TypeRefs resolve in the
        module the source has it in. A generic parameter bound to inline
        structure (sum, product, exponent, tag, tuple) unfolds to that
        structure.

        A name whose body is another name is still an alias of that name's
        body (`A = B` with `B = int` makes A int), so the unfolding runs to
        the end of the chain. Names already visited pin the walk down, which
        leaves a cycle (`A = B` with `B = A`) standing as the name it is."""
        seen = set()
        while isinstance(node, viba_ast.TypeRef):
            if node.name in seen:
                return node, module
            seen.add(node.name)
            resolved = self._resolve_name(node.name, module, side)
            if isinstance(resolved, Err):
                return node, module
            target = resolved.ok_value
            if not isinstance(target, AstNodeType):
                return node, module
            body = target.ast_node
            if isinstance(body, viba_ast.GenericDefinition):
                return node, module
            if isinstance(body, viba_ast.TypeDefinition):
                body = body.body
            node, module = body, target.container_module
        return node, module

    def _walk_inner(self, sn, s_mod: ModuleType, sp, p_mod: ModuleType) -> bool:
        # A product nothing but one member is left of (its unit members are no
        # members) is that member; one with no member left is the unit itself.
        member = self._reduce_product(sn, s_mod, "sub")
        if member is not None:
            pushed = member[2] is not None
            if pushed:
                self._env_stacks["sub"].append(member[2])
            try:
                return self._walk(member[0], member[1], sp, p_mod)
            finally:
                if pushed:
                    self._env_stacks["sub"].pop()
        member = self._reduce_product(sp, p_mod, "sup")
        if member is not None:
            pushed = member[2] is not None
            if pushed:
                self._env_stacks["sup"].append(member[2])
            try:
                return self._walk(sn, s_mod, member[0], member[1])
            finally:
                if pushed:
                    self._env_stacks["sup"].pop()
        # A `tagged[...]` in the source is the tag it spells, taken before
        # anything else: the symbol may be a name a decision bound
        # (viba/core/viba-pattern.md).
        tagged = self._tagged_side(sn, s_mod, sp, p_mod)
        if tagged is not None:
            return tagged
        # `g[T].value` / `g[T].type`: this takes a member of the file the decision chose (module
        # semantics); what it stands for is that definition itself. A member taken on a name chain is
        # a name already when the AstNodeType is built, so it never reaches here (viba/core/viba-style.md).
        sub_member = self._member_meaning(sn, s_mod, "sub")
        if sub_member is not None:
            return self._unfold_member(sub_member, "sub", sp, p_mod)
        sup_member = self._member_meaning(sp, p_mod, "sup")
        if sup_member is not None:
            return self._unfold_member(sup_member, "sup", sn, s_mod)
        # A generic application is decided before anything else takes it: what
        # the decision picked takes its place, with the parameter names bound
        # through env_get (viba/core/viba-pattern.md). A decision that fails is
        # malformed input, not a judgment.
        if isinstance(sn, viba_ast.TypeApp) and self._decided(sn, s_mod):
            return self._unfold_typeapp(sn, s_mod, "sub", sp, p_mod)
        if isinstance(sp, viba_ast.TypeApp) and self._decided(sp, p_mod):
            return self._unfold_typeapp(sp, p_mod, "sup", sn, s_mod)
        if isinstance(sn, viba_ast.Never):
            return True  # bottom fits anywhere
        if isinstance(sp, viba_ast.Any):
            # Any is the top: everything is its subtype. The other direction is
            # no special case: Any fits a sum that has an Any branch, or a
            # product whose other members are units, and nothing else - the
            # ordinary walk already says so.
            return True
        # `...` is an open type. On the sup side it is the rest marker — what a
        # call has left to give — and a tagged type and a product type are its
        # residents. An open type on the sub side is a resident of an open type
        # (and of `Any`, just above): a sum or a tagged slot is left to the
        # ordinary walk, which reaches the open type under it.
        if isinstance(sn, viba_ast.Ellipsis) and not isinstance(
                sp, (*_SUM_NODES, viba_ast.Tagged)):
            return isinstance(sp, viba_ast.Ellipsis)
        if isinstance(sp, viba_ast.Ellipsis):
            return self._walk_rest(sn, s_mod)
        if isinstance(sp, (viba_ast.Nil, viba_ast.Never)):
            # Leaf on leaf: a name in the source (a generic parameter too) must be recognized;
            # names are transparent.
            sub_leaf = self._lift(sn, s_mod, "sub")
            sup_leaf = self._lift(sp, p_mod, "sup")
            if sub_leaf is not None and sup_leaf is not None:
                return type(sub_leaf) is type(sup_leaf)
            if isinstance(sn, viba_ast.TypeApp):
                # An application on the sub side unfolds too: the resident of X[T] = nil is nil.
                return self._unfold_typeapp(sn, s_mod, "sub", sp, p_mod)
            if isinstance(sn, viba_ast.HintBlock) and isinstance(sp, viba_ast.Nil):
                return True                     # a hint block is a unit, and nil takes it
            return type(sn) is type(sp)
        if self.terminators:
            operand = self._never_head_operand(sp, p_mod)
            if operand is not None:
                return self._walk_never_head(sn, s_mod, sp, p_mod, operand)
        mixed = self._walk_mixed_typeapp(sn, s_mod, sp, p_mod)
        if mixed is not None:
            return mixed
        lifted = self._walk_lifted(sn, s_mod, sp, p_mod)
        if lifted is not None:
            return lifted
        return self._walk_structural(sn, s_mod, sp, p_mod)

    # ------------------------------------------------------------------
    # never-headed chains: an exponent chain whose result is never, either
    # given in the source (never <- $x T) or reached through a definition's
    # body. What the source has is what counts, not the name.
    #
    # A chain counts as a function type, so its argument is contravariant.
    # Two further takes apply to branches, and both end in a terminator
    # the caller named (self.terminators):
    #   - settled: both sides are never-headed, the branch tags match, and
    #     every sub branch is a terminator;
    #   - per branch: through never <- (A | B) = (never <- A) * (never <- B),
    #     the field at every branch tag must be a terminator or count as
    #     never <- branch, whose argument is then compared contravariantly.
    # A sub that is only a copy of the never-headed application settles
    # nothing: the chain head is not a terminator. Everything else falls to the
    # ordinary exponent rule.
    # ------------------------------------------------------------------

    def _walk_never_head(self, sn, s_mod, sp, p_mod, operand) -> bool:
        sub_operand = self._never_head_operand(sn, s_mod)
        if sub_operand is not None and self._same_branches_settled(sub_operand, operand):
            return True
        if self._branches_settled(sn, s_mod, operand):
            return True
        node, _ = self._unfold_ref(sn, s_mod, "sub")
        if isinstance(sp, viba_ast.TypeApp):
            if isinstance(node, viba_ast.TypeApp):
                # Both sides are applications in the source: a copy settles
                # nothing, and it does not count as an exponent here.
                return False
            # Application form: unfold to the body and use the exponent rule.
            return self._unfold_typeapp(sp, p_mod, "sup", sn, s_mod)
        mixed = self._walk_mixed_typeapp(sn, s_mod, sp, p_mod)
        if mixed is not None:
            return mixed
        return self._walk_exponent(sn, s_mod, sp, p_mod)

    def _never_head_operand(self, node, module):
        """(operand node, module) when this piece is a never-headed chain."""
        operand = self._never_head_application(node, module)
        if operand is not None:
            return operand
        return self._never_head_exponent(node, module)

    def _never_head_application(self, node, module):
        if not isinstance(node, viba_ast.TypeApp):
            return None
        resolved = self._resolve_name(node.constructor, module, "sup")
        if isinstance(resolved, Err):
            return None
        target = resolved.ok_value
        if not (isinstance(target, AstNodeType)
                and isinstance(target.ast_node, viba_ast.GenericDefinition)):
            return None
        definition = target.ast_node
        params = list(definition.generic_params or [])
        if len(params) != len(node.args):
            return None
        body = viba_ast.convert_to_chain_style(definition.body)
        if not isinstance(body, _EXP_NODES):
            return None
        elements = _exponent_elements(body)
        if len(elements) != 2 or not isinstance(elements[0], viba_ast.Never):
            return None
        index = _param_index(elements[1], params)
        if index is None:
            return None
        return node.args[index], module

    def _never_head_exponent(self, node, module):
        if not isinstance(node, _EXP_NODES):
            return None
        elements = _exponent_elements(node)
        if len(elements) != 2 or not isinstance(elements[0], viba_ast.Never):
            return None
        operand = elements[1]
        return (operand.type if isinstance(operand, viba_ast.Tagged) else operand), module

    def _same_branches_settled(self, sub_operand, sup_operand) -> bool:
        """Both sides never-headed: same tags, every sub branch settled."""
        sub_branches = self._sum_branches(sub_operand[0], sub_operand[1])
        sup_branches = self._sum_branches(sup_operand[0], sup_operand[1])
        if sup_branches is None or sub_branches is None:
            return False
        if sorted(tag for tag, _, _ in sup_branches) != sorted(tag for tag, _, _ in sub_branches):
            return False
        return all(self._is_terminator(branch, mod) for _, branch, mod in sub_branches)

    def _is_terminator(self, node, module) -> bool:
        node, module = self._unfold_ref(node, module, "sub")
        if isinstance(node, viba_ast.Never):
            return True
        return (isinstance(node, viba_ast.TypeApp)
                and node.constructor in self.terminators)

    def _branches_settled(self, sn, s_mod, sup_operand) -> bool:
        branches = self._sum_branches(sup_operand[0], sup_operand[1])
        if branches is None:
            return False
        fields = self._tagged_fields(sn, s_mod)
        return all(self._branch_settled(fields.get(tag), b_type, b_mod)
                   for tag, b_type, b_mod in branches)

    def _branch_settled(self, field, branch_type, branch_mod) -> bool:
        """One branch is settled by a terminator at that tag, or by a field
        that counts as never <- branch, whose argument is a supertype of it."""
        if field is None:
            return False
        node, module = self._unfold_ref(field[0], field[1], "sub")
        if self._is_terminator(node, module):
            return True
        meaning = self._never_head_operand(node, module)
        if meaning is None:
            return False
        sub_arg, sub_mod = meaning
        self._swap_envs()
        try:
            return self._walk(branch_type, branch_mod, sub_arg, sub_mod)
        finally:
            self._swap_envs()

    def _sum_branches(self, node, module):
        """[(tag, body, module)] for the operand of a never-headed chain;
        None when a branch is untagged, since only a tag can hold one.

        A sum the source has as a cycle (`S = S | $a int`) has no finite
        branch list to take: the walk stops where it would meet a definition
        twice and answers None, which leaves the branches unsettled rather than
        spinning.
        """
        out = []
        seen = set()
        stack = [(node, module)]
        while stack:
            current, current_mod = stack.pop()
            target = self._inlining_key(current, current_mod, "sup")
            if target is not None:
                key = target[0]
                if key in seen:
                    return None
                seen = seen | {key}
            current, current_mod = self._unfold_ref(current, current_mod, "sup")
            if isinstance(current, viba_ast.Sum):
                stack.append((current.right, current_mod))
                stack.append((current.left, current_mod))
            elif isinstance(current, viba_ast.SumChain):
                stack.extend((e, current_mod) for e in reversed(current.elements))
            elif isinstance(current, viba_ast.Tagged):
                out.append((current.tag, current.type, current_mod))
            else:
                return None
        return out

    def _tagged_fields(self, node, module, seen=frozenset()):
        """{tag: (body, module)} over a product of tags, unfolding named
        definitions and named products along the way.

        The same tag twice is malformed input, here as everywhere, and so is an
        inline chain that comes back to a definition it is already walking: an
        untagged member is an inline slot, so `A = A * $x int` has no expansion
        to take (and asking for its fields must not spin).
        """
        target = self._inlining_key(node, module, "sub")
        if target is not None:
            key, name = target
            if key in seen:
                raise InlineCycleError(f"the inline chain comes back to {name!r}")
            seen = seen | {key}
        node, module = self._unfold_ref(node, module, "sub")
        if isinstance(node, viba_ast.Tagged):
            return {node.tag: (node.type, module)}
        if isinstance(node, _PROD_NODES):
            elements = product_elements(node)
            direct = {element.tag for element in elements
                      if isinstance(element, viba_ast.Tagged)}
            fields = {}
            for element in elements:
                for tag, field in self._tagged_fields(element, module, seen).items():
                    if tag in direct and not isinstance(element, viba_ast.Tagged):
                        continue        # the member spelled here overrides this one
                    if tag in fields:
                        raise DuplicateTagError(
                            f"the tag {tag} appears twice in one product")
                    fields[tag] = field
            return fields
        return {}

    # ------------------------------------------------------------------
    # Applied generics: unfold one side, params bound via env_get
    # ------------------------------------------------------------------

    def _walk_mixed_typeapp(self, sn, s_mod, sp, p_mod):
        """Exactly one side is a TypeApp. Generic definitions unfold
        structurally; everything else (builtin generics, literal
        containers) falls through to lifting. Both sides applied
        unfolds too (see _walk_typeapps)."""
        sn_app = isinstance(sn, viba_ast.TypeApp)
        if sn_app == isinstance(sp, viba_ast.TypeApp):
            return None
        node, module, side, other, other_mod = (
            (sn, s_mod, "sub", sp, p_mod) if sn_app
            else (sp, p_mod, "sup", sn, s_mod))
        if not self._is_generic_application(node, module, side):
            return None
        return self._unfold_typeapp(node, module, side, other, other_mod)

    def _is_generic_application(self, node, module, side) -> bool:
        """True only when the constructor is a GenericDefinition:
        builtin generics and literal containers have no body to lift."""
        resolved = self._resolve_name(node.constructor, module, side)
        if isinstance(resolved, Err):
            raise UnresolvedTypeError(f"unresolvable constructor {node.constructor!r}")
        target = resolved.ok_value
        return isinstance(target, AstNodeType) and isinstance(
            target.ast_node, viba_ast.GenericDefinition)

    def _member_meaning(self, node, module, side):
        """`g[T].name` -> the chosen file's definition `name`, or None.

        None when the node takes no member: a name chain counts as the name it
        spells before it gets here, and an owner that is no decided application
        is taken the way it always was.

        An argument that is a name this walk bound (`env_get`) stands for the part
        that stood at the call site, so the decision is made over that part, in the
        module the source has it in. Without that, a member taken on an application
        spelled inside a chosen file (`g[f, f]`, `f` a `pattern` parameter) would
        decide over the parameter name, which is no type of its own.
        """
        if not isinstance(node, viba_ast.MemberTaken):
            return None
        owner = node.owner
        if not isinstance(owner, viba_ast.TypeApp):
            return None
        owner, modules = self._bound_arguments(owner, module, side)
        decision = self._decision(owner, module, modules)
        if isinstance(decision, Err):
            raise UnresolvedTypeError(decision.msg)
        if not (isinstance(decision, Ok) and decision.ok_value is not None):
            return None
        chosen = decision.ok_value
        definition = _definition_named(chosen.entry.module, node.name)
        if definition is None:
            raise UnresolvedTypeError(
                f"{chosen.entry.path}: no definition named {node.name!r}")
        return AstNodeType(definition.body, chosen.module, chosen.env_get)

    def _unfold_member(self, entry, side, other, other_mod) -> bool:
        """The member's body takes, in the walk, the side the member take had."""
        self._env_stacks[side].append(entry.env_get)
        try:
            return self._walk_unfolded(entry, side, other, other_mod)
        finally:
            self._env_stacks[side].pop()

    def _decided(self, node, module) -> bool:
        """Whether this application is a generic's, decided: True when the
        decision picked a file. A decision that failed is malformed input —
        there is no type to compare with, and the message names the arguments
        the decision was made over."""
        decision = self._decision(node, module)
        if isinstance(decision, Err):
            raise UnresolvedTypeError(decision.msg)
        return isinstance(decision, Ok) and decision.ok_value is not None

    def _decision(self, node, module, modules=None):
        """The decision this application makes, worked out once per node.

        `modules` names the module each argument was spelled in, where the walk
        put a bound part in its place; without it every argument is taken in
        `module`.
        """
        key = (id(node), id(module),
               tuple(id(one) for one in modules) if modules else None)
        if key not in self._decisions:
            self._decisions[key] = reduce_application(node, module, modules)
        return self._decisions[key]

    def _bound_arguments(self, owner, module, side):
        """(the application with the names this walk bound put in, the modules).

        Only names a decision bound are put in: a bound part is a type the call
        site spelled, so the decision over the application that uses it is made
        over that type, in the module the source has it in.
        """
        arguments, modules = [], []
        for argument in owner.args:
            bound = (self._walk_binding(argument.name, side)
                     if isinstance(argument, viba_ast.TypeRef) else None)
            if isinstance(bound, AstNodeType):
                arguments.append(bound.ast_node)
                modules.append(bound.container_module)
                continue
            arguments.append(argument)
            modules.append(module)
        return viba_ast.TypeApp(owner.constructor, arguments), modules

    def _walk_binding(self, name, side):
        """The part this walk bound that name to, or None."""
        for env in reversed(self._env_stacks[side]):
            got = env(name)
            if isinstance(got, Ok):
                return got.ok_value
        return None

    def _unfold_typeapp(self, node, module, side, other, other_mod) -> bool:
        app_key = self._app_key(node, module, side)
        if app_key in self._unfolding:
            return True  # coinductive assumption (fallback when unfolding)
        entry = self._applied_meaning(app_key, node, module, side)
        if entry is None:
            return False
        self._unfolding.add(app_key)
        self._env_stacks[side].append(entry.env_get)
        try:
            return self._walk_unfolded(entry, side, other, other_mod)
        finally:
            self._env_stacks[side].pop()
            self._unfolding.discard(app_key)

    def _walk_unfolded(self, entry, side, other, other_mod) -> bool:
        """The generic's body takes the TypeApp's side in the walk."""
        body, container_module = entry.ast_node, entry.container_module
        if side == "sub":
            return self._walk(body, container_module, other, other_mod)
        return self._walk(other, other_mod, body, container_module)

    def _applied_meaning(self, app_key, node, module, side):
        """TypeApp -> the generic's body as an AstNodeType whose
        env_get binds formal parameters to the actual arguments.

        A generic application is its own case: which file answers is a
        decision over the arguments in the source, and what answers is the
        chosen file's `__decl__` taken in that file, its parameter names bound
        to the argument parts the patterns extracted (viba/core/viba-pattern.md)."""
        if app_key in self._unfolded:
            return self._unfolded[app_key]
        decision = self._decision(node, module)
        if isinstance(decision, Err):
            raise UnresolvedTypeError(decision.msg)
        if isinstance(decision, Ok) and decision.ok_value is not None:
            chosen = decision.ok_value
            if chosen.body is None:
                # This file gives no `__decl__`: it answers its own module, so a member has to be
                # taken before there is anything to take.
                return None
            entry = AstNodeType(chosen.body, chosen.module, chosen.env_get)
            self._unfolded[app_key] = entry
            return entry
        target = self._constructor_target(node, module, side)
        if not isinstance(target, AstNodeType):
            return None
        defn = target.ast_node
        params = getattr(defn, "generic_params", None)
        if not params or len(params) != len(node.args):
            return None
        env_get = self._binder(params, node.args, module, side)
        entry = AstNodeType(defn.body, target.container_module, env_get)
        self._unfolded[app_key] = entry
        return entry

    def _constructor_target(self, node, module, side):
        resolved = self._resolve_name(node.constructor, module, side)
        if isinstance(resolved, Err):
            raise UnresolvedTypeError(f"unresolvable constructor {node.constructor!r}")
        return resolved.ok_value

    def _binder(self, params, args, module, side):
        meanings = {}
        for name, arg in zip(params, args):
            meanings[name] = self._meaning(arg, module, side)
        def env_get(name):
            return meanings.get(name, Err(f"unbound parameter {name!r}"))
        return env_get

    def _meaning(self, arg, module, side) -> Result:
        """Eager meaning of an actual argument. A TypeRef actual is
        resolved now (lexical scope); a leaf (constant/nil/never)
        becomes its literal Type; anything else stays structural."""
        if isinstance(arg, viba_ast.TypeRef):
            return self._resolve_name(arg.name, module, side)
        return Ok(_as_leaf(AstNodeType(arg, module)))

    def _app_key(self, node, module, side):
        """Stable identity for an unfolding: same node, same resolved
        actuals -> same entry, so recursion hits the assumption table."""
        parts = []
        for arg in node.args:
            meaning = self._meaning(arg, module, side)
            part = _type_key(meaning.ok_value) if isinstance(meaning, Ok) else ("err",)
            parts.append(part)
        return (id(node), side, id(module), tuple(parts))

    def _walk_lifted(self, sn, s_mod, sp, p_mod):
        """Handle sides that lift to the Type level (Constants, TypeRefs)."""
        sub_t = self._lift(sn, s_mod, "sub")
        sup_t = self._lift(sp, p_mod, "sup")
        if sub_t is not None and sup_t is not None:
            return self.check(sub_t, sup_t)
        if sub_t is not None:
            return self._leaf_vs_struct(sn, s_mod, sp, p_mod, sub_t)
        if sup_t is not None:
            return self._struct_vs_leaf(sn, s_mod, sp, p_mod, sup_t)
        return None

    def _leaf_vs_struct(self, sn, s_mod, sp, p_mod, sub_t) -> bool:
        if isinstance(sp, _SUM_NODES):
            return self._any_branch(sn, s_mod, sp, p_mod)
        if isinstance(sp, viba_ast.Tagged):
            # A tagged member holds only a value that carries that tag: `$x int`
            # is a product, not a rename of `int`, so a bare leaf is no resident.
            # The tag is also what guards a recursive payload — erasing it lets
            # the comparison meet the definition again with nothing consumed.
            return False
        return self.check(sub_t, AstNodeType(sp, p_mod))

    def _struct_vs_leaf(self, sn, s_mod, sp, p_mod, sup_t) -> bool:
        if isinstance(sn, _SUM_NODES):
            return self._all_branches(sn, s_mod, sp, p_mod)
        if isinstance(sn, viba_ast.Tagged):
            return self._walk(sn.type, s_mod, sp, p_mod)
        return self.check(AstNodeType(sn, s_mod), sup_t)

    def _any_branch(self, sn, s_mod, sp, p_mod) -> bool:
        return any(self._walk(sn, s_mod, b, p_mod) for b in _flatten_sum(sp))

    def _all_branches(self, sn, s_mod, sp, p_mod) -> bool:
        return all(self._walk(b, s_mod, sp, p_mod) for b in _flatten_sum(sn))

    # ------------------------------------------------------------------
    # Structural cases (neither side lifts)
    # ------------------------------------------------------------------

    def _walk_structural(self, sn, s_mod, sp, p_mod) -> bool:
        if isinstance(sp, _SUM_NODES):
            return self._walk_sum(sn, s_mod, sp, p_mod)
        if isinstance(sn, _SUM_NODES):
            return self._all_branches(sn, s_mod, sp, p_mod)
        if isinstance(sp, viba_ast.Tagged):
            return self._walk_tagged(sn, s_mod, sp, p_mod)
        if isinstance(sp, _PROD_NODES):
            # The source may have the sub as one tagged field, or as something
            # that is no product at all: splitting it takes it as a product of
            # one.
            return self._walk_products(sn, s_mod, sp, p_mod)
        if isinstance(sp, viba_ast.Tuple):
            return self._walk_tuple(sn, s_mod, sp, p_mod)
        if isinstance(sp, _EXP_NODES):
            return self._walk_exponent(sn, s_mod, sp, p_mod)
        if isinstance(sp, viba_ast.TypeApp) and isinstance(sn, viba_ast.TypeApp):
            return self._walk_typeapps(sn, s_mod, sp, p_mod)
        if isinstance(sp, viba_ast.HintBlock):
            # A hint block has no members: the unit is its only resident, and a
            # hint block counts as one. Its text is not compared — the protocol
            # gives the viba data's code to no side that takes values, so there
            # is nothing to compare against.
            if isinstance(sn, viba_ast.HintBlock):
                return True
            return isinstance(self._lift(sn, s_mod, "sub"), NilType)
        return False

    def _walk_sum(self, sn, s_mod, sp, p_mod) -> bool:
        if isinstance(sn, _SUM_NODES):
            return self._all_branches(sn, s_mod, sp, p_mod)
        return self._any_branch(sn, s_mod, sp, p_mod)

    def _walk_rest(self, sn, s_mod) -> bool:
        """`...`, the rest of the arguments, taken as a supertype.

        What a call has left to give is a tagged member, or a product of them, so
        both are residents of the marker — and the marker itself, and a sum whose
        branches all are. Anything else is no resident: `...` is not the top, and
        a plain `int` is not something a call hands over as "the rest".
        """
        if isinstance(sn, (viba_ast.Ellipsis, viba_ast.Tagged,
                           viba_ast.Product, viba_ast.ProductChain)):
            return True
        if isinstance(sn, _SUM_NODES):
            return all(self._walk_rest(branch, s_mod) for branch in _flatten_sum(sn))
        return False

    def _walk_tagged(self, sn, s_mod, sp, p_mod) -> bool:
        if isinstance(sn, _PROD_NODES):
            tagged, _ = self._split_product(sn, s_mod, "sub")
            if sp.tag not in tagged:
                return False
            return self._walk_bound(tagged[sp.tag], (sp.type, p_mod, None))
        if not isinstance(sn, viba_ast.Tagged):
            return False
        return sn.tag == sp.tag and self._walk(sn.type, s_mod, sp.type, p_mod)

    def _walk_products(self, sn, s_mod, sp, p_mod) -> bool:
        """Tagged products match by tag (commutative); sup's tags must
        all be present in sub (width). An untagged member that unfolds
        to a product is inlined, one that unfolds to the product unit
        disappears, and the rest pair in order. Bare TypeRefs to plain
        TypeDefinitions unfold so their tags participate (B = A * $find
        bool carries A's tags)."""
        sub_tagged, sub_bare = self._split_product(sn, s_mod, "sub")
        sup_tagged, sup_bare = self._split_product(sp, p_mod, "sup")
        if not self._tags_covered(sub_tagged, sup_tagged):
            return False
        if len(sub_bare) != len(sup_bare):
            return False
        return all(self._walk_bound(a, b) for a, b in zip(sub_bare, sup_bare))

    def _walk_bound(self, sub, sup) -> bool:
        """Compare two member bodies, each under its own bindings in the source.

        A member is ``(node, module, env)`` — see _split_element. The bindings
        are pushed only for the comparison, so a parameter of an inlined
        generic still resolves where the member body is walked.
        """
        pushed = []
        for side, member in (("sub", sub), ("sup", sup)):
            if member[2] is not None:
                self._env_stacks[side].append(member[2])
                pushed.append(side)
        try:
            return self._walk(sub[0], sub[1], sup[0], sup[1])
        finally:
            for side in pushed:
                self._env_stacks[side].pop()

    def _split_product(self, node, module, side: str, seen=frozenset(), env=None):
        """Flatten a Product/ProductChain into ({tag: member}, [member]),
        unfolding transparent TypeDefinitions along the way.

        An untagged member is an inline slot: one whose definition is a
        product contributes its own members here, recursively, and one
        that is the product unit (nil, or a name bound to it) is no
        member at all. Every other untagged member is one positional
        (bare) member. A tag written in this product overrides the same tag
        an inlined member contributes (`Base * $name "nice"`); two inlined
        members with one tag are malformed input, and so is an inline chain
        that comes back to a definition it is already expanding (see
        _split_element)."""
        elements = product_elements(node)
        direct = {elem.tag for elem in elements if isinstance(elem, viba_ast.Tagged)}
        tagged, bare = {}, []
        for elem in elements:
            t, b = self._split_element(elem, module, side, seen, env)
            for tag, member in t.items():
                if tag in direct and not isinstance(elem, viba_ast.Tagged):
                    continue            # the member spelled here overrides this one
                if tag in tagged:
                    raise DuplicateTagError(
                        f"the tag {tag} appears twice in one product")
                tagged[tag] = member
            bare.extend(b)
        return tagged, bare

    def _reduce_product(self, node, module, side: str):
        """A product with one member left, as that member: (node, module, env).

        A product's unit members are no members (a hint block among them), so
        `int * {说明}` and `((int * {说明}) * {说明})` are `int`, and a product
        of nothing but units is the unit. None when two or more members are
        left: that is what a product is for, and the product walk takes it.
        """
        if not isinstance(node, _PROD_NODES):
            return None
        tagged, bare = self._split_product(node, module, side)
        if not tagged and not bare:
            return (viba_ast.Nil(), module, None)
        if not tagged and len(bare) == 1:
            return bare[0]
        if not bare and len(tagged) == 1:
            (tag, member), = tagged.items()
            return (viba_ast.Tagged(tag, member[0]), member[1], member[2])
        return None

    def _split_element(self, elem, module, side: str, seen=frozenset(), env=None):
        """One untagged member: what it contributes to ({tag: member}, [member]).

        A member is ``(node, module, env)``: its source form, the module its
        other names resolve in, and the bindings the source has it under. The
        bindings travel with the member because an inlined generic hands its
        own body over — with `Box[T] = $x T`, what B = Box[int] carries as
        `$x`'s body is the `T` in the source, which only means `int` under Box's
        binder. A binder resolves its actuals where it is built, so the
        innermost one is all a member needs.

        Names and applications unfold one after another, with a generic's
        actuals bound, until the member is unfolded to what it stands for: a
        product inlines its own members here, a single tagged thing is one
        member, the product unit is no member. Anything else is one positional
        (bare) member, kept as the source has it.

        An inline chain has to bottom out: a definition the chain meets twice
        never bottoms out, so the design is malformed input — `A = A * $x
        int` spells A as itself. Refusing it is what keeps the walk finite as
        well.
        """
        pushed = []
        ambient = env
        try:
            node, node_mod = elem, module
            while True:
                node, node_mod = self._partial(node, node_mod, side)
                if isinstance(self._config_unit(node), NilType):
                    # A unit a config names is no member: a name is bypassed,
                    # not resolved, so it stays the unit it was declared to be.
                    return {}, []
                target = self._inlining_key(node, node_mod, side)
                if target is not None:
                    key, name = target
                    if key in seen:
                        raise InlineCycleError(
                            f"the inline chain comes back to {name!r}")
                    seen = seen | {key}
                node, node_mod = self._unfold_ref(node, node_mod, side)
                parts = (self._application_parts(node, node_mod, side)
                         if isinstance(node, viba_ast.TypeApp) else None)
                if parts is None:
                    break
                body, container_module, app_key, binder = parts
                if app_key in seen:
                    raise InlineCycleError(
                        f"the inline chain comes back to {node.constructor!r}")
                seen = seen | {app_key}
                self._env_stacks[side].append(binder)
                pushed.append(side)
                ambient = binder
                node, node_mod = body, container_module
            if isinstance(node, _PROD_NODES):
                return self._split_product(node, node_mod, side, seen, ambient)
            if isinstance(node, viba_ast.Tagged):
                return {node.tag: (node.type, node_mod, ambient)}, []
            if self._is_product_unit(node, node_mod, side):
                return {}, []
            return {}, [(elem, module, env)]
        finally:
            for _ in pushed:
                self._env_stacks[side].pop()

    def _application_parts(self, node, module, side: str):
        """(body, module, key, binder) for a generic application with a body to
        land on: the body as the source has it, the module the source has it in,
        the definition's identity (the cycle key), and the env that binds the
        actuals to the parameters. None when there is no such body."""
        resolved = self._resolve_name(node.constructor, module, side)
        if isinstance(resolved, Err) or not isinstance(resolved.ok_value, AstNodeType):
            return None
        definition = resolved.ok_value.ast_node
        if not isinstance(definition, viba_ast.GenericDefinition):
            return None
        params = list(definition.generic_params or [])
        if len(params) != len(node.args):
            return None
        return (definition.body, resolved.ok_value.container_module,
                ("app", id(definition)), self._binder(params, node.args, module, side))

    def _inlining_key(self, node, module, side: str):
        """(key, the name in the source) of the definition an untagged member
        names, or None when it names no definition of its own. The key is the
        definition's identity, so a chain that meets it twice is caught — the
        alias case included: with `B = A` and `A = B * $x int`, walking into B
        is walking into A."""
        if not isinstance(node, viba_ast.TypeRef):
            return None
        resolved = self._resolve_name(node.name, module, side)
        if isinstance(resolved, Err) or not isinstance(resolved.ok_value, AstNodeType):
            return None
        if not isinstance(resolved.ok_value.ast_node, viba_ast.TypeDefinition):
            return None
        return ("inline", id(resolved.ok_value.ast_node)), node.name

    def _normalize(self, node, module, side: str):
        """Unfold names and give `<<`: until neither has anything left."""
        while True:
            before = (id(node), id(module))
            node, module = self._unfold_ref(node, module, side)
            node, module = self._partial(node, module, side)
            if (id(node), id(module)) == before:
                return node, module

    def _partial(self, node, module, side: str):
        """A design's `<<` reduced: the function with that argument given.

        `__get_args__ << __decl__` is taken before any of that: it is the
        arguments a call was handed, taken as one product (get_args_product).

        The answer is remembered under the piece and the module it was reduced
        in, with that side's env bindings (a name may resolve through the env
        `get`, so a reduction under other bindings is another reduction). One
        judgment asks the same piece again and again — every link it gives, and
        every argument it judges, comes back through here — and a piece that is
        a deeply nested call would otherwise be reduced once per link, over and
        over. The memos `_walk` keeps are the same idea one layer down.
        """
        if not isinstance(node, viba_ast.Partial):
            return node, module
        key = (node, module, side, self._env_ids(side))
        found = self._partial_memo.get(key)
        if found is not None:
            return found
        product = self._get_args_call(node, module, side)
        if product is not None:
            self._partial_memo[key] = product
            return product
        out = reduce_partial(
            node, module,
            lambda name, container_module: self._partial_target(
                name, container_module, side),
            lambda given, given_module, other, other_module: self._walk(
                given, given_module, other, other_module))
        self._partial_memo[key] = out
        return out

    def _get_args_call(self, node, module, side: str):
        """(product, module) for `__get_args__ << <chain>`, or None.

        What a call was handed, taken as a type: every parameter the chain
        declares, in the order the source has them, the environment among them —
        which is how a module names the environment (`args.env`) and its
        arguments (`args.a`). The chain is usually the module's own `__decl__`,
        a name like any other.
        """
        head, arguments = _partial_parts(node)
        if not (isinstance(head, viba_ast.TypeRef) and head.name == GET_ARGS_NAME):
            return None
        if len(arguments) != 1:
            raise PartialError(
                f"{GET_ARGS_NAME} takes one argument: the function type")
        chain, container_module = self._normalize(arguments[0], module, side)
        if not isinstance(chain, _EXP_NODES):
            raise PartialError(
                f"{GET_ARGS_NAME} asks for a function type, not "
                f"{_one_line(chain)}")
        return get_args_product(chain), container_module

    def _partial_target(self, name, module, side: str):
        """(body, module) for the name a `<<` gives to, or None.

        A definition is itself; a bare import name is the module taken as a
        function (`module_as_function`), while `module.Name` stays what it
        always was — that module's own definition. A function the source has in
        a module never answers the environment itself: only a builtin function
        does, and the builtin library is the one module the check steps aside
        for.
        """
        resolved = self._resolve_name(name, module, side)
        if isinstance(resolved, Err) or not isinstance(resolved.ok_value, AstNodeType):
            return module_as_function(module, name)
        node = resolved.ok_value.ast_node
        if isinstance(node, viba_ast.GenericDefinition):
            return None                     # a bare generic name has no body
        if isinstance(node, viba_ast.TypeDefinition):
            node = node.body
        if (resolved.ok_value.container_module is not BUILTIN_MODULE
                and isinstance(node, (viba_ast.Exponent, viba_ast.ExponentChain))):
            problem = environment_result_problem(node, name)
            if problem is not None:
                raise PartialError(problem)
        return node, resolved.ok_value.container_module

    def _config_unit(self, node):
        """The unit the config calls this piece, or None.

        A name and an application of it count the same: `U[{...}]` is the
        unit when `U` is one, and is then not resolved at all. A name reached
        through an import counts too: `m.U` names the unit, so what the config
        lists is the last segment.
        """
        if isinstance(node, viba_ast.TypeRef):
            name = node.name
        elif isinstance(node, viba_ast.TypeApp):
            name = node.constructor
        else:
            return None
        name = name.split(".")[-1]
        if name in self.nil_eqv:
            return NilType()
        if name in self.never_eqv:
            return NeverType()
        return None

    def _config_unit_node(self, node):
        """The unit in the source that a config names, so the rest of the walk
        takes it like any other nil or never; the node itself when it names
        none."""
        unit = self._config_unit(node)
        if isinstance(unit, NilType):
            return _UNIT_NIL
        if isinstance(unit, NeverType):
            return _UNIT_NEVER
        return node

    def _drop_unit_args(self, args):
        """The arguments that carry documentation drop out of the chain, and
        only those: (A <- B <- U[{...}]) is (A <- B), and so is
        (A <- U[{...}] <- B) — what is dropped is the block, not the position
        the source has it in.

        A unit the source has as a name is an argument like any other: the
        argument list is a tuple, and nil is a real slot in it (`Object` is that
        nil).
        Only documentation drops, so `never` is untouched too.
        """
        return [arg for arg in args if not self._carries_documentation(arg)]

    def _drop_env_argument(self, args):
        """The environment is no argument of the design.

        `$env Environment` is the interpreter's rule — a call gives it, and a
        function that cannot be given it cannot run — not a parameter somebody
        gave a value for. So it is not part of a function's type: two functions
        that take the same design arguments are the same function, one given as
        a definition and one as a module.
        """
        return [arg for arg in args
                if not (isinstance(arg, viba_ast.Tagged) and arg.tag == ENVIRON_TAG)]

    def _carries_documentation(self, node) -> bool:
        """A hint block, or a unit a config names applied to one: where the
        layers that give source park documentation. Documentation is not an
        argument. The block may sit behind a tag, as `U[$t {...}]` spells
        it."""
        if isinstance(node, viba_ast.HintBlock):
            return True
        if not isinstance(node, viba_ast.TypeApp):
            return False
        if not isinstance(self._config_unit(node), NilType):
            return False
        return any(_has_code_block(arg) for arg in node.args)

    def _is_product_unit(self, node, module, side: str) -> bool:
        """The product's unit: nil by form, a hint block (the block a design
        parks documentation in — it has no members, so it is no member), a name
        the config calls nil, or a name (a generic parameter among them) bound
        to nil. never is the sum's unit and counts as a member of a product."""
        if isinstance(node, (viba_ast.Nil, viba_ast.HintBlock)):
            return True
        unit = self._config_unit(node)
        if unit is not None:
            return isinstance(unit, NilType)
        if not isinstance(node, viba_ast.TypeRef):
            return False
        resolved = self._resolve_name(node.name, module, side)
        return isinstance(resolved, Ok) and isinstance(resolved.ok_value, NilType)

    def _tags_covered(self, sub_tagged, sup_tagged) -> bool:
        checks = (self._match_tag(sub_tagged, tag, member)
                  for tag, member in sup_tagged.items())
        return all(checks)

    def _match_tag(self, sub_tagged, tag, sup_member) -> bool:
        if tag not in sub_tagged:
            return False
        return self._walk_bound(sub_tagged[tag], sup_member)

    def _walk_tuple(self, sn, s_mod, sp, p_mod) -> bool:
        if not isinstance(sn, viba_ast.Tuple) or len(sn.elements) != len(sp.elements):
            return False
        pairs = zip(sn.elements, sp.elements)
        return all(self._walk(a, s_mod, b, p_mod) for a, b in pairs)

    def _walk_exponent(self, sn, s_mod, sp, p_mod) -> bool:
        """Two functions: the result covariantly, the arguments
        contravariantly, in the order the source has them.

        Only functions compare with functions — never, the bottom, fits
        anywhere and is answered before this. Arguments that carry documentation (a
        hint block, or a unit applied to one) drop out first, whatever
        position the source has them in (_drop_unit_args), so the chain the sup
        asks about is the chain of its real arguments. The sub is brought to
        the sup's arity then, the sup never moving:

        * shorter, it is padded at its end with never — the argument
          nobody can supply — so (int <- $a int) <: (int <- $a int <-
          never) holds, the padded never being what the sup asks for,
          while a sup that asks for a bool is not answered by it;
        * longer, it is cut to the sup's length, so (int <- $a int <-
          $b str) <: (int <- $a int): the extra argument is one the sup
          never asks about, and is not looked at.

        Then every position compares from $arg0, and the shared prefix has
        to hold.

        Argument walks swap modules, so the env stacks swap with them: a
        free name resolves through the env of the syntax it came from."""
        if not (isinstance(sn, _EXP_NODES) and isinstance(sp, _EXP_NODES)):
            return False
        sub_res, sub_args = _exponent_parts(sn)
        sup_res, sup_args = _exponent_parts(sp)
        sub_args = self._drop_env_argument(self._drop_unit_args(sub_args))
        sup_args = self._drop_env_argument(self._drop_unit_args(sup_args))
        if len(sub_args) < len(sup_args):
            sub_args += [viba_ast.Never()] * (len(sup_args) - len(sub_args))
        if not self._walk(sub_res, s_mod, sup_res, p_mod):
            return False
        self._swap_envs()
        try:
            pairs = zip(sup_args, sub_args)  # the sub is cut to the sup's length
            walks = (self._walk(sa, p_mod, sb, s_mod) for sa, sb in pairs)
            return all(walks)
        finally:
            self._swap_envs()

    def _swap_envs(self):
        stacks = self._env_stacks
        stacks["sub"], stacks["sup"] = stacks["sup"], stacks["sub"]

    # Literal containers: ListLiteral[a, b, c] is a resident of
    # list[a | b | c]; SetLiteral likewise; DictLiteral[(k, v), ...]
    # of dict[k_union, v_union]. Containment, not name equality.
    _LITERAL_OF = {"list": "ListLiteral", "set": "SetLiteral", "dict": "DictLiteral"}

    # The stability markers: `stable[A]` is a value that is stable, `unstable[A]`
    # one that is not. A stable value fits an unstable position — the stronger
    # guarantee answers the weaker one — and an unstable value does not fit a
    # stable position, which is the escape the type spells out.
    _MARKERS = ("stable", "unstable")

    def _walk_typeapps(self, sn, s_mod, sp, p_mod) -> bool:
        sub_marker = self._stability_marker(sn, s_mod, "sub")
        sup_marker = self._stability_marker(sp, p_mod, "sup")
        if sub_marker is not None and sup_marker is not None:
            if sub_marker == "unstable" and sup_marker == "stable":
                return False
            if len(sn.args) != 1 or len(sp.args) != 1:
                return False
            return self._walk(sn.args[0], s_mod, sp.args[0], p_mod)
        sub_c = self._resolve_constructor(sn.constructor, s_mod, "sub")
        sup_c = self._resolve_constructor(sp.constructor, p_mod, "sup")
        if self._literal_resident(sn, s_mod, sub_c, sp, p_mod, sup_c):
            return True
        if isinstance(sub_c, BuiltinGenericType) and isinstance(sup_c, BuiltinGenericType):
            return self._builtin_against_builtin(sn, s_mod, sub_c, sp, p_mod, sup_c)
        # Every other constructor names a definition, and a definition is an
        # alias of its body: unfold (one side or both) and compare structurally.
        if self._unfold_typeapp(sn, s_mod, "sub", sp, p_mod):
            return True
        if self._unfold_typeapp(sp, p_mod, "sup", sn, s_mod):
            return True
        # Both sides unfolded and the answer was False; that is the judgment.
        if self._unfolds(sn, s_mod, "sub") or self._unfolds(sp, p_mod, "sup"):
            return False
        # Neither side has a body to unfold: the actuals do not fit the
        # definition's parameters (Pair[int] for Pair[K, V]). The constructor's
        # name with its arguments is then all that is left — exactly what a
        # builtin container gives.
        if self._constructor_name(sub_c) != self._constructor_name(sup_c):
            return False
        if len(sn.args) != len(sp.args):
            return False
        return all(self._walk(a, s_mod, b, p_mod) for a, b in zip(sn.args, sp.args))

    def _builtin_against_builtin(self, sn, s_mod, sub_c, sp, p_mod, sup_c) -> bool:
        """A builtin container is its name and its arguments — there is no
        body to unfold (list / set / dict and the *Literal containers)."""
        if sub_c.name != sup_c.name:
            return False
        if len(sn.args) != len(sp.args):
            return False
        return all(self._walk(a, s_mod, b, p_mod) for a, b in zip(sn.args, sp.args))

    def _literal_resident(self, sn, s_mod, sub_c, sp, p_mod, sup_c) -> bool:
        """A *Literal constructor against its container: every literal
        element must fit the container's element union."""
        if not isinstance(sub_c, BuiltinGenericType):
            return False
        if not isinstance(sup_c, BuiltinGenericType):
            return False
        if self._LITERAL_OF.get(sup_c.name) != sub_c.name:
            return False
        if sup_c.name == "dict":
            return self._dict_literal_resident(sn, s_mod, sp, p_mod)
        if len(sp.args) != 1:
            return False
        elem = sp.args[0]
        return all(self._walk(a, s_mod, elem, p_mod) for a in sn.args)

    def _dict_literal_resident(self, sn, s_mod, sp, p_mod) -> bool:
        if len(sp.args) != 2:
            return False
        key_t, val_t = sp.args
        good = (self._dict_pair(a, s_mod, key_t, val_t, p_mod) for a in sn.args)
        return all(good)

    def _dict_pair(self, pair, s_mod, key_t, val_t, p_mod) -> bool:
        if not isinstance(pair, viba_ast.Tuple) or len(pair.elements) != 2:
            return False
        k, v = pair.elements
        keys_ok = self._walk(k, s_mod, key_t, p_mod)
        vals_ok = self._walk(v, s_mod, val_t, p_mod)
        return keys_ok and vals_ok

    def _stability_marker(self, node, module: ModuleType, side: str):
        """`stable` / `unstable` when this application is the built-in marker's,
        None for every other constructor."""
        name = node.constructor
        if name not in self._MARKERS:
            return None
        resolved = self._resolve_name(name, module, side)
        if not isinstance(resolved, Ok):
            return None
        container = getattr(resolved.ok_value, "container_module", None)
        return name if container is BUILTIN_MODULE else None

    def _resolve_constructor(self, name: str, module: ModuleType, side: str):
        resolved = self._resolve_name(name, module, side)
        if isinstance(resolved, Err):
            raise UnresolvedTypeError(f"unresolvable constructor {name!r}")
        return resolved.ok_value

    def _unfolds(self, node, module, side) -> bool:
        """Whether this application has a body to unfold: its constructor is a
        generic definition and the actuals fit its parameters."""
        resolved = self._resolve_name(node.constructor, module, side)
        if not isinstance(resolved, Ok) or not isinstance(resolved.ok_value, AstNodeType):
            return False
        definition = resolved.ok_value.ast_node
        if not isinstance(definition, viba_ast.GenericDefinition):
            return False
        params = definition.generic_params or []
        return len(params) == len(node.args)

    def _constructor_name(self, constructor) -> str:
        """The name a constructor has in the source, builtin or definition."""
        if isinstance(constructor, BuiltinGenericType):
            return constructor.name
        definition = _as_definition(getattr(constructor, "ast_node", None))
        return definition.name if definition is not None else ""


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _definition_named(module, name: str):
    """A module's own top-level definition under this name, or None."""
    body = getattr(getattr(module, "module", None), "body", None)
    for stmt in body or ():
        if (isinstance(stmt, (viba_ast.TypeDefinition, viba_ast.GenericDefinition))
                and stmt.name == name):
            return stmt
    return None


def _as_definition(node):
    kinds = (viba_ast.TypeDefinition, viba_ast.GenericDefinition)
    return node if isinstance(node, kinds) else None


def _as_leaf(t: Type) -> Type:
    """An AstNodeType wrapping a leaf node IS that leaf: constants,
    nil and never carry no references, so the wrapper adds nothing."""
    if not isinstance(t, AstNodeType):
        return t
    node = t.ast_node
    if isinstance(node, viba_ast.Nil):
        return NilType()
    if isinstance(node, viba_ast.Never):
        return NeverType()
    if isinstance(node, viba_ast.Constant):
        return _literal_type(node.value)
    return t


def _unwrap_definition(entry: AstNodeType):
    """Plain TypeDefinitions are transparent: compare their bodies.
    A generic definition with no arguments stays wrapped: there are no
    actuals to bind its parameters, so it has no body to compare."""
    node = entry.ast_node
    if isinstance(node, viba_ast.TypeDefinition):
        return node.body, entry.container_module
    return node, entry.container_module


def _literal_type(value) -> Type:
    # bool must be checked before int (bool is a subclass of int).
    if isinstance(value, bool):
        return BoolLiteralType(value)
    if isinstance(value, int):
        return IntLiteralType(value)
    if isinstance(value, float):
        return FloatLiteralType(value)
    if isinstance(value, str):
        return StrLiteralType(value)
    raise TypeError(f"unsupported literal: {value!r}")


def _flatten_sum(node):
    """Flatten a Sum or SumChain into a branch list."""
    if isinstance(node, viba_ast.Sum):
        return [node.left, node.right]
    if isinstance(node, viba_ast.SumChain):
        return list(node.elements)
    return [node]


def _param_index(node, params) -> "Optional[int]":
    """The parameter the operand spells (through one tag at most); None when
    it spells none of them."""
    if isinstance(node, viba_ast.Tagged):
        node = node.type
    if isinstance(node, viba_ast.TypeRef) and node.name in params:
        return list(params).index(node.name)
    return None


def _exponent_elements(node):
    """An exponent's elements in the order the source has them: the first is
    the result, the rest are arguments.

    A chain is the same as the binary spelling: ``A <- B <- C`` and ``(A <- B) <- C`` are
    both [A, B, C]; ``A <- (B <- C)`` is [A, [B, C]], a branch chain counting as one element.
    """
    if isinstance(node, viba_ast.ExponentChain):
        return list(node.elements)
    if isinstance(node, viba_ast.Exponent):
        return _exponent_elements(node.result) + [node.argument]
    return [node]


def _exponent_parts(node):
    """An exponent taken as (result, arguments): result first, arguments in the
    order the source has them.

    ``A <- B <- C`` counts as (A, [B, C]): the first is the ``$arg0`` slot, and when the
    chains differ in length the cut is made at this end. A branch chain (``A <- (B <- C)``)
    counts as one argument.
    """
    elements = _exponent_elements(node)
    if not isinstance(node, _EXP_NODES):
        raise TypeError(f"not an exponent: {node!r}")
    return elements[0], list(elements[1:])


def _partial_parts(node):
    """(chain head, argument list) for a `<<` chain in the source, arguments in
    the order the source has them."""
    arguments = []
    while isinstance(node, viba_ast.Partial):
        arguments.append(node.argument)
        node = node.function
    return node, list(reversed(arguments))


def _one_line(node) -> str:
    """One piece on one line, as the source has it: an error message is
    clearer without layout."""
    return " ".join(viba_ast.unparse_type(node).split())


def _type_key(t: Type, env: tuple = ()):
    """Canonical comparison key for the memo table. `env` is the id
    tuple of the env_get stack the type is judged under: the same
    node resolves differently under different free-name bindings."""
    if isinstance(t, AstNodeType):
        defn = _as_definition(t.ast_node)
        node_key = ("defn", defn.name) if defn is not None else ("inline", id(t.ast_node))
        return ("ast", id(t.container_module), node_key, env)
    if isinstance(t, BuiltinGenericType):
        return ("generic", t.name)
    if isinstance(t, _LITERAL_TYPES):
        return (type(t).__name__, t.value)
    return (type(t).__name__,)
