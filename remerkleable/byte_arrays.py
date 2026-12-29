from functools import lru_cache
from typing import Optional, Any, TypeVar, Type, BinaryIO
from types import GeneratorType
from remerkleable.tree import Gindex, Hasher, Node, Root, RootNode, RIGHT_GINDEX, \
    get_depth, subtree_fill_to_contents, subtree_fill_to_length, to_gindex
from remerkleable.core import FixedByteLengthViewHelper, ObjParseException, ObjType, View, ViewHook, \
    assert_single_hash_func, cached_in_class, chunk_to_int, hash_composite, hash_keyword, hash_shape, \
    pack_bytes_to_chunks
from remerkleable.basic import byte, uint256


RV = TypeVar('RV', bound="RawBytesView")


class RawBytesView(bytes, View):
    _hasher = Hasher.default

    def __new__(cls, *args, **kwargs):
        if len(args) == 0:
            return super().__new__(cls, cls.default_bytes(), **kwargs)
        elif len(args) == 1:
            args = args[0]
            if isinstance(args, (GeneratorType, list, tuple)):
                data = bytes(args)
            elif isinstance(args, bytes):
                data = args
            elif isinstance(args, str):
                if args[:2] == '0x':
                    args = args[2:]
                data = list(bytes.fromhex(args))
            else:
                data = bytes(args)
            return super().__new__(cls, data, **kwargs)
        else:
            return super().__new__(cls, bytes(args), **kwargs)

    @classmethod
    def default_bytes(cls) -> bytes:
        raise NotImplementedError

    @classmethod
    def coerce_view(cls: Type[RV], v: Any) -> RV:
        return cls(v)

    @classmethod
    def tree_depth(cls) -> int:
        raise NotImplementedError

    def set_backing(self, value):
        raise Exception("cannot change the backing of a raw-bytes-like view, init a new view instead")

    def __repr__(self):
        return "0x" + self.hex()

    def __str__(self):
        return "0x" + self.hex()

    @classmethod
    def decode_bytes(cls: Type[RV], bytez: bytes) -> RV:
        return cls(bytez)

    def encode_bytes(self) -> bytes:
        return self

    @classmethod
    def from_obj(cls: Type[RV], obj: ObjType) -> RV:
        if not isinstance(obj, (list, tuple, str, bytes)):
            raise ObjParseException(f"obj '{obj}' is not a list, tuple, str or bytes")
        return cls(obj)

    def to_obj(self) -> ObjType:
        return '0x' + self.encode_bytes().hex()

    def navigate_view(self, key: Any) -> View:
        return byte(self.__getitem__(key))


BV = TypeVar('BV', bound="ByteVector")


class ByteVector(RawBytesView, FixedByteLengthViewHelper, View):
    def __new__(cls, *args, **kwargs):
        if kwargs and 'hash' in kwargs:
            if cls is ByteVector:
                return hash_composite(cls, args, kwargs)
            if cls in _aliases:  # BytesN(hash=...) is ByteVector(hash=...)[N]
                composite = hash_composite(ByteVector, args, kwargs)
                return cls if composite is ByteVector else composite[cls.vector_length()]
        byte_len = cls.vector_length()
        out = super().__new__(cls, *args, **kwargs)
        if len(out) != byte_len:
            raise Exception(f"incorrect byte length: {len(out)}, expected {byte_len}")
        return out

    def __class_getitem__(cls, length) -> Type["ByteVector"]:
        hasher = cls._hasher
        bytes_per_chunk = hasher.bytes_per_chunk
        chunk_count = (length + bytes_per_chunk - 1) // bytes_per_chunk
        tree_depth = get_depth(chunk_count)

        class SpecialByteVectorView(ByteVector):
            _hasher = hasher

            @classmethod
            def default_node(cls) -> Node:
                return subtree_fill_to_length(RootNode(cls._hasher.zero_hashes[0]), tree_depth, chunk_count, cls._hasher)

            @classmethod
            def tree_depth(cls) -> int:
                return tree_depth

            @classmethod
            def type_byte_length(cls) -> int:
                return length

        SpecialByteVectorView.__name__ = SpecialByteVectorView.type_repr()
        return SpecialByteVectorView

    @classmethod
    def vector_length(cls):
        return cls.type_byte_length()

    @classmethod
    def default_bytes(cls) -> bytes:
        return b"\x00" * cls.vector_length()

    @classmethod
    def type_repr(cls) -> str:
        return f"ByteVector{hash_keyword(cls._hasher)}[{cls.vector_length()}]"

    @classmethod
    @cached_in_class
    def type_tree_shape(cls) -> Any:
        return hash_shape(cls._hasher, (f"v{cls.vector_length()}", byte.type_tree_shape()))

    @classmethod
    def view_from_backing(cls: Type[BV], node: Node, hook: Optional[ViewHook] = None) -> BV:
        depth = cls.tree_depth()
        byte_len = cls.vector_length()
        if depth == 0:
            return cls.decode_bytes(node.merkle_root()[:byte_len])
        else:
            bytes_per_chunk = cls._hasher.bytes_per_chunk
            chunk_count = (byte_len + bytes_per_chunk - 1) // bytes_per_chunk
            chunks = [node.getter(to_gindex(i, depth)) for i in range(chunk_count)]
            bytez = b"".join(ch.merkle_root() for ch in chunks)[:byte_len]
            return cls.decode_bytes(bytez)

    def get_backing(self) -> Node:
        hasher = self.__class__._hasher
        if len(self) == hasher.bytes_per_chunk:  # super common case, optimize for it
            return RootNode(Root(self))
        elif len(self) < hasher.bytes_per_chunk:
            return hasher.pad_leaf(RootNode(Root(self)))
        else:
            return subtree_fill_to_contents(pack_bytes_to_chunks(self, hasher), self.__class__.tree_depth(), hasher)

    @classmethod
    def navigate_type(cls, key: Any) -> Type[View]:
        if key < 0 or key >= cls.vector_length():
            raise KeyError
        return byte

    @classmethod
    def key_to_static_gindex(cls, key: Any) -> Gindex:
        depth = cls.tree_depth()
        byte_len = cls.vector_length()
        if key < 0 or key >= byte_len:
            raise KeyError
        chunk_i = key // cls._hasher.bytes_per_chunk
        return to_gindex(chunk_i, depth)


# Define common special Byte vector view types, these are bytes-like:
# raw representation instead of backed by a binary tree. Inheriting Python "bytes"
Bytes1 = ByteVector[1]  # type: ignore
Bytes4 = ByteVector[4]  # type: ignore
Bytes8 = ByteVector[8]  # type: ignore
Bytes32 = ByteVector[32]  # type: ignore
Bytes40 = ByteVector[40]  # type: ignore
Bytes48 = ByteVector[48]  # type: ignore
Bytes96 = ByteVector[96]  # type: ignore
_aliases = (Bytes1, Bytes4, Bytes8, Bytes32, Bytes40, Bytes48, Bytes96)


BL = TypeVar('BL', bound="ByteList")


class ByteList(RawBytesView, FixedByteLengthViewHelper, View):
    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        if cls is ByteList and 'hash' in kwargs:
            return hash_composite(cls, args, kwargs)
        byte_limit = cls.limit()
        out = super().__new__(cls, *args, **kwargs)
        if len(out) > byte_limit:
            raise Exception(f"incorrect byte length: {len(out)}, cannot be more than limit {byte_limit}")
        return out

    def __class_getitem__(cls, limit) -> Type["ByteList"]:
        hasher = cls._hasher
        bytes_per_chunk = hasher.bytes_per_chunk
        chunk_count = (limit + bytes_per_chunk - 1) // bytes_per_chunk
        contents_depth = get_depth(chunk_count)

        class SpecialByteListView(ByteList):
            _hasher = hasher

            @classmethod
            def contents_depth(cls) -> int:
                return contents_depth

            @classmethod
            def limit(cls) -> int:
                return limit

        SpecialByteListView.__name__ = SpecialByteListView.type_repr()
        return SpecialByteListView

    @classmethod
    def limit(cls) -> int:
        raise NotImplementedError

    @classmethod
    def default_bytes(cls) -> bytes:
        return b""

    @classmethod
    def type_repr(cls) -> str:
        return f"ByteList{hash_keyword(cls._hasher)}[{cls.limit()}]"

    @classmethod
    @cached_in_class
    def type_tree_shape(cls) -> Any:
        return hash_shape(cls._hasher, (f"l{cls.limit()}", byte.type_tree_shape()))

    @classmethod
    def view_from_backing(cls: Type[BL], node: Node, hook: Optional[ViewHook] = None) -> BL:
        contents_depth = cls.contents_depth()
        contents_node = node.get_left()
        length = chunk_to_int(node.get_right())
        if length > cls.limit():
            raise Exception("ByteList backing declared length exceeds limit")
        if contents_depth == 0:
            return cls.decode_bytes(contents_node.root[:length])
        else:
            bytes_per_chunk = cls._hasher.bytes_per_chunk
            chunk_count = (length + bytes_per_chunk - 1) // bytes_per_chunk
            chunks = [contents_node.getter(to_gindex(i, contents_depth)) for i in range(chunk_count)]
            bytez = b"".join(ch.root for ch in chunks)[:length]
            return cls.decode_bytes(bytez)

    def get_backing(self) -> Node:
        hasher = self.__class__._hasher
        return hasher.pair_node(
            subtree_fill_to_contents(pack_bytes_to_chunks(self, hasher), self.__class__.contents_depth(), hasher),
            hasher.pad_leaf(uint256(len(self)).get_backing())
        )

    @classmethod
    def contents_depth(cls) -> int:
        raise NotImplementedError

    @classmethod
    def tree_depth(cls) -> int:
        return cls.contents_depth() + 1  # 1 extra for length mix-in

    @classmethod
    def default_node(cls) -> Node:
        return cls._hasher.pair_node(
            cls._hasher.zero_node(cls.contents_depth()), RootNode(cls._hasher.zero_hashes[0]))  # mix-in 0 as list length

    @classmethod
    def navigate_type(cls, key: Any) -> Type[View]:
        if key == '__len__':
            return uint256
        if key < 0 or key >= cls.limit():
            raise KeyError
        return byte

    @classmethod
    def key_to_static_gindex(cls, key: Any) -> Gindex:
        if key == '__len__':
            return RIGHT_GINDEX
        depth = cls.tree_depth()
        byte_limit = cls.limit()
        if key < 0 or key >= byte_limit:
            raise KeyError
        chunk_i = key // cls._hasher.bytes_per_chunk
        return to_gindex(chunk_i, depth)

    @classmethod
    def is_fixed_byte_length(cls) -> bool:
        return False

    @classmethod
    def min_byte_length(cls) -> int:
        return 0

    @classmethod
    def max_byte_length(cls) -> int:
        return cls.limit()

    @classmethod
    def deserialize(cls: Type[BL], stream: BinaryIO, scope: int) -> BL:
        if scope < 0:
            raise ValueError(f"invalid {cls.type_repr()} size: {scope}")
        bytez = stream.read(scope)
        if len(bytez) != scope:
            raise ValueError(f"incorrect byte length: {len(bytez)}, expected {scope}")
        return cls.decode_bytes(bytez)

    def value_byte_length(self) -> int:
        return len(self)


@lru_cache(maxsize=None)
def root_type(hasher: Hasher) -> type[ByteVector]:
    return ByteVector(hash=hasher)[hasher.bytes_per_chunk]  # type: ignore


def hash_tree_root(value: View, hash: Hasher | None = None) -> ByteVector:
    if hash is not None:
        assert_single_hash_func(type(value), hash)
    hasher = getattr(value, '_hasher', hash or Hasher.default)  # basic types have none
    return root_type(hasher).decode_bytes(hasher.pad_leaf(value.get_backing()).merkle_root())
