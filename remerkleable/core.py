from functools import lru_cache
from typing import Any, BinaryIO, Callable, Dict, Iterable, List as PyList, Optional, Protocol, Tuple, Type, TypeVar, \
    Union, cast, runtime_checkable

# noinspection PyUnresolvedReferences
from typing import _ProtocolMeta

from remerkleable.tree import Node, Root, RootNode, zero_node, concat_gindices, Gindex, Hasher
from remerkleable.settings import ENDIANNESS
from itertools import zip_longest

OFFSET_BYTE_LENGTH = 4


V = TypeVar('V', bound="View")

ChildTypes = Iterable[tuple[str, type['View'] | None]]


class ViewMeta(_ProtocolMeta):
    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if (hasher := getattr(self, '_hasher', None)) is not None:  # basic types have none
            assert_single_hash_func(self, hasher)

    def __truediv__(self, other) -> "Path":
        return Path.from_raw_path(anchor=cast(Type[View], self), path=[other])


ObjType = Union[Dict[Any, Any], PyList[Any], Tuple[Any, ...], str, int, bool, None]


class ObjParseException(Exception):
    pass


class Path:
    anchor: Type["View"]
    path: PyList[Tuple[Any, Type["View"]]]  # (key, type) tuples.
    __slots__ = 'anchor', 'path'

    def __init__(self, anchor: Type["View"], path: Optional[PyList[Tuple[Any, Type["View"]]]] = None):
        self.anchor = anchor
        if path is None:
            self.path = []
        else:
            self.path = path

    @staticmethod
    def from_raw_path(anchor: Type["View"], path: PyList[Any]) -> "Path":
        parsed_path = []
        t = anchor
        for step in path:
            t = t.navigate_type(step)
            parsed_path.append((step, t))
        return Path(anchor=anchor, path=parsed_path)

    def __truediv__(self, other) -> "Path":
        if isinstance(other, Path):
            return Path(anchor=self.anchor, path=self.path + other.path)
        else:
            last = self.anchor if len(self.path) == 0 else self.path[-1][1]
            return Path(anchor=self.anchor, path=self.path + [(other, last.navigate_type(other))])

    def gindex(self, view: Optional["View"] = None) -> Gindex:
        step_gindices = []
        if view is None:
            type_end: Type[View] = self.anchor
            for step, typ in self.path:
                gindex = type_end.key_to_static_gindex(step)
                step_gindices.append(gindex)
                type_end = typ
        else:
            view_end: View = view
            for step, _ in self.path:
                gindex = view_end.key_to_dynamic_gindex(step)
                step_gindices.append(gindex)
                view_end = view_end.navigate_view(step)
        return concat_gindices(step_gindices)

    def hashers(self) -> PyList[Hasher]:
        # types do not mix hash functions
        return [self.anchor._hasher] * (self.gindex().bit_length() - 1)  # type: ignore

    def navigate_type(self) -> Type["View"]:
        return self.anchor if len(self.path) == 0 else self.path[-1][1]

    def navigate_view(self, v: "View") -> "View":
        for step, _ in self.path:
            v = v.navigate_view(step)
        return v


HV = TypeVar('HV', bound="View")
ViewHook = Callable[[HV], None]


def hash_composite(composite: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any], *named: Any) -> Any:
    hasher = kwargs.pop('hash')
    if len(args) != 0 or len(kwargs) != 0 or any(arg is not None for arg in named):
        raise TypeError(f"{composite.__name__}(hash=...) takes no other arguments")
    return composite if hasher is composite._hasher else bound_composite(composite, hasher)


@lru_cache(maxsize=None)
def bound_composite(composite: Any, hasher: Hasher) -> Any:
    return type(composite)(composite.__name__ + hash_keyword(hasher), (composite,),
                           {'__module__': composite.__module__, '_hasher': hasher})


def hash_keyword(hasher: Hasher) -> str:
    return '' if hasher is Hasher.default else f"(hash={hasher!r})"


def cached_in_class(method: Any) -> Any:
    name = f"_{method.__name__}"

    def cached(cls: Any) -> Any:
        # getattr would find a base class's value, and an lru_cache would keep the class alive
        try:
            return cls.__dict__[name]
        except KeyError:
            pass
        value = method(cls)
        setattr(cls, name, value)
        return value
    return cached


def hash_shape(hasher: Hasher, shape: Any) -> Any:
    # types are compatible only if they share the hash function
    return shape if hasher.merkle_hash is Hasher.default.merkle_hash else (id(hasher.merkle_hash), shape)


def same_tree_layout(view_type: Any, typ: Any) -> bool:
    if View not in view_type.__mro__:  # performance trick, issubclass is slow with many view classes
        return False
    return view_type.type_tree_layout() == typ.type_tree_layout()


def assert_single_hash_func(typ: Any, hasher: Hasher) -> None:
    for name, t in (('', typ), *typ.type_children()):  # deeper ones were checked when declared
        type_hasher = getattr(t, '_hasher', hasher)  # basic types have none
        if type_hasher.merkle_hash is not hasher.merkle_hash:
            where = f'{name}: ' if name else ''
            raise TypeError(f'{where}{t.__name__} is Merkleized with {type_hasher!r}, not {hasher!r}')


@runtime_checkable
class View(Protocol, metaclass=ViewMeta):
    # __slots__ = ()  # disabled, mypy bug

    @classmethod
    def coerce_view(cls: Type[V], v: Any) -> V:
        ...

    @classmethod
    def default_node(cls) -> Node:
        ...

    @classmethod
    def view_from_backing(cls: Type[V], node: Node, hook: Optional["ViewHook[V]"] = None) -> V:
        ...

    @classmethod
    def is_fixed_byte_length(cls) -> bool:
        ...

    @classmethod
    def min_byte_length(cls) -> int:
        ...

    @classmethod
    def max_byte_length(cls) -> int:
        ...

    @classmethod
    def decode_bytes(cls: Type[V], bytez: bytes) -> V:
        ...

    @classmethod
    def deserialize(cls: Type[V], stream: BinaryIO, scope: int) -> V:
        ...

    @classmethod
    def from_obj(cls: Type[V], obj: ObjType) -> V:
        ...

    @classmethod
    def type_repr(cls) -> str:
        ...

    @classmethod
    def type_children(cls) -> ChildTypes:
        return ()  # basic types, and classes such as List before their brackets

    @classmethod
    def type_tree_shape(cls) -> Any:
        raise NotImplementedError

    @classmethod
    def type_tree_layout(cls) -> Any:
        # type_tree_shape without field names, and with the options of a union by selector
        try:
            return cls.type_tree_shape()
        except NotImplementedError:
            return id(cls)  # equal to no other type

    @classmethod
    def navigate_type(cls, key: Any) -> Type["View"]:
        raise Exception(f"cannot type-navigate into a {cls.type_repr()}, key: '{key}'")

    @classmethod
    def key_to_static_gindex(cls, key: Any) -> Gindex:
        raise Exception(f"cannot get static gindex into type {cls.type_repr()}, key: '{key}'")

    @classmethod
    def default(cls: Type[V], hook: Optional[ViewHook[V]]) -> V:
        return cls.view_from_backing(cls.default_node(), hook)

    def get_backing(self) -> Node:
        raise NotImplementedError

    def set_backing(self, value):
        raise NotImplementedError

    def copy(self: V) -> V:
        return self.__class__.view_from_backing(self.get_backing())

    @classmethod
    def type_byte_length(cls) -> int:
        raise Exception("type is dynamic length, or misses overrides. Cannot get type byte length.")

    def value_byte_length(self) -> int:
        raise NotImplementedError

    def __bytes__(self):
        return self.encode_bytes()

    def encode_bytes(self) -> bytes:
        raise NotImplementedError

    def serialize(self, stream: BinaryIO) -> int:
        out = self.encode_bytes()
        stream.write(out)
        return len(out)

    def to_obj(self) -> ObjType:
        raise NotImplementedError

    def navigate_view(self, key: Any) -> "View":
        raise Exception(f"cannot view-navigate into {self}, key: '{key}'")

    def key_to_dynamic_gindex(self, key: Any) -> Gindex:
        return self.__class__.key_to_static_gindex(key)

    def hash_tree_root(self) -> Root:
        return self.get_backing().merkle_root()

    def __eq__(self, other):
        # TODO: should we check types here?
        if not isinstance(other, View):
            try:
                other = self.__class__.coerce_view(other)
            except Exception:
                return False
        return self.hash_tree_root() == other.hash_tree_root()

    def __hash__(self):
        return hash(self.hash_tree_root())


class FixedByteLengthViewHelper(View, Protocol):
    # __slots__ = ()  # disabled, mypy bug

    @classmethod
    def is_fixed_byte_length(cls) -> bool:
        return True

    @classmethod
    def min_byte_length(cls) -> int:
        return cls.type_byte_length()

    @classmethod
    def max_byte_length(cls) -> int:
        return cls.type_byte_length()

    @classmethod
    def deserialize(cls: Type[V], stream: BinaryIO, scope: int) -> V:
        n = cls.type_byte_length()
        if n != scope:
            raise Exception(f"scope {scope} is not valid for expected byte length {n}")
        return cls.decode_bytes(stream.read(n))

    def value_byte_length(self) -> int:
        return self.type_byte_length()


BackedV = TypeVar('BackedV', bound="BackedView")


class BackedView(View):
    _hook: Optional[ViewHook]
    _backing: Node

    __slots__ = '_hook', '_backing'

    _hasher = Hasher.default

    @classmethod
    def view_from_backing(cls: Type[BackedV], node: Node, hook: Optional[ViewHook] = None) -> BackedV:
        return cls(backing=node, hook=hook)

    def __new__(cls, backing: Optional[Node] = None, hook: Optional[ViewHook] = None, **kwargs):
        if backing is None:
            backing = cls.default_node()
        out = super().__new__(cls, **kwargs)
        out._backing = backing
        out._hook = hook
        return out

    def get_backing(self) -> Node:
        return self._backing

    def set_backing(self, value: Node):
        self._backing = value
        # Propagate up the change if the view is hooked to a super view
        if self._hook is not None:
            self._hook(self)


BV = TypeVar('BV', bound="BasicView")


@runtime_checkable
class BasicView(FixedByteLengthViewHelper, Protocol):
    # __slots__ = ()  # mypy bug, warns about non-method member that is not really an attribute itself:
    # "Only protocols that don't have non-method members can be used with issubclass()"

    @classmethod
    def default_node(cls) -> Node:
        return zero_node(0)

    @classmethod
    def view_from_backing(cls: Type[BV], node: Node, hook: Optional[ViewHook[BV]] = None) -> BV:
        size = cls.type_byte_length()
        return cls.decode_bytes(node.root[0:size])

    @classmethod
    def basic_view_from_backing(cls: Type[BV], node: Node, i: int) -> BV:
        size = cls.type_byte_length()
        return cls.decode_bytes(node.root[i*size:(i+1)*size])

    @classmethod
    def pack_views(cls: Type[BV], views: PyList[BV], hasher: Hasher) -> PyList[Node]:
        return list(pack_ints_to_chunks((cast(int, v) for v in views), cls.type_byte_length(), hasher))

    def copy(self: V) -> V:
        return self  # basic views do not have to be copied, they are immutable

    def backing_from_base(self, base: Node, i: int) -> Node:
        section_bytez = self.encode_bytes()
        chunk_bytez = base.root[:len(section_bytez)*i] + section_bytez + base.root[len(section_bytez)*(i+1):]
        return RootNode(Root(chunk_bytez))

    def get_backing(self) -> Node:
        bytez = self.encode_bytes()
        return RootNode(Root(bytez.ljust(Hasher.default.bytes_per_chunk, b"\x00")))

    def set_backing(self, value):
        raise Exception("cannot change the backing of a basic view")


# recipe from more-itertools, should have been in itertools really.
def grouper(items: Iterable, n: int, fillvalue=None) -> Iterable[Tuple]:
    """Collect data into fixed-length chunks or blocks
       grouper('ABCDEFG', 3, 'x') --> ABC DEF Gxx"""
    args = [iter(items)] * n
    # The *same* iterator is referenced n times, thus zip produces tuples of n elements from the same iterator
    return zip_longest(*args, fillvalue=fillvalue)


def pack_ints_to_chunks(items: Iterable[int], item_byte_len: int, hasher: Hasher) -> PyList[Node]:
    items_per_chunk = hasher.bytes_per_chunk // item_byte_len
    return hasher.pad_leaves([
        RootNode(Root(b"".join(v.to_bytes(length=item_byte_len, byteorder=ENDIANNESS) for v in chunk_elems)))
        for chunk_elems in grouper(items, items_per_chunk, fillvalue=0)])


def chunk_to_int(chunk: Node) -> int:
    return int.from_bytes(chunk.root, byteorder=ENDIANNESS)


def bits_to_byte_int(byte: Tuple[bool, bool, bool, bool, bool, bool, bool, bool]) -> int:
    return sum([byte[i] << i for i in range(0, 8)])


def byte_int_to_byte(b: int) -> bytes:
    return b.to_bytes(length=1, byteorder='little')


def pack_bits_to_chunks(items: Iterable[bool], hasher: Hasher) -> PyList[Node]:
    # grouper returns tuples of N=8, bits_to_byte_int takes tuples of 8, but mypy does not follow.
    return pack_byte_ints_to_chunks(map(bits_to_byte_int, grouper(items, 8, fillvalue=0)), hasher)  # type: ignore


def pack_byte_ints_to_chunks(items: Iterable[int], hasher: Hasher) -> PyList[Node]:
    return [RootNode(Root(b"".join(map(byte_int_to_byte, chunk_bytes))))
            for chunk_bytes in grouper(items, hasher.bytes_per_chunk, fillvalue=0)]


def pack_bytes_to_chunks(bytez: bytes, hasher: Hasher) -> PyList[Node]:
    bytes_per_chunk = hasher.bytes_per_chunk
    full_chunks_byte_len = len(bytez) // bytes_per_chunk * bytes_per_chunk
    out: PyList[Node] = [RootNode(Root(bytez[i:i+bytes_per_chunk])) for i in range(0, full_chunks_byte_len, bytes_per_chunk)]
    if len(bytez) != full_chunks_byte_len:
        out.append(hasher.pad_leaf(RootNode(Root(bytez[full_chunks_byte_len:]))))
    return out
