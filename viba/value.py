"""viba.value — the value system: every value the interpreter handles.

A run hands values around: data, the environment, functions, modules, and the
steps the interpreter answers itself. What a value is lives in what it answers
when it is asked three things — the member a name takes, the call it stands for,
and the viba data it is — so those three questions are the value system, and
`kind` says which of them a value answers how.

The design layer and the snapshot layer ask the same three questions, so they
take a `Value` too, rather than the runtime object behind it. What each kind
answers is written down in `viba/exec/viba-value.md`.
"""

__all__ = ["Value", "Data", "HostValue", "Function", "Module", "Step"]


class Value:
    """One value the interpreter handles: its kind is what it answers.

    Nothing here is data by default: a value that stands for no viba data
    (an environment, a host function, a module) answers `None` to `viba_data`,
    and the layers that write data say so instead of writing a name.
    """

    __slots__ = ()

    kind = "value"

    def data(self):
        """The viba data this value stands for, or None when it stands for none.

        Only data values answer a piece: an environment, a host function, a
        module and the interpreter's own steps have no data, and a layer that
        writes data says so instead of writing a name.
        """
        return None


class Data(Value):
    """A piece of viba data: a literal, a product, a sum, a container, a closure."""

    __slots__ = ()

    kind = "data"

    def data(self):
        """The piece itself: the `VObject` this data value carries."""
        return self.node


class HostValue(Value):
    """What the host handed over: an environment, a host object."""

    __slots__ = ()

    kind = "host"


class Function(Value):
    """A function: a host step, or a call still owing its environment."""

    __slots__ = ()

    kind = "function"


class Module(Value):
    """A module taken as a value: a name space, callable, keeping its members."""

    __slots__ = ()

    kind = "module"


class Step(Value):
    """A step the interpreter answers itself: `__get_args__`, `__import__`, …"""

    __slots__ = ()

    kind = "step"
