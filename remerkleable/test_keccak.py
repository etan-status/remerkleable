from hashlib import sha3_256, sha512
from io import BytesIO
from itertools import permutations
from random import Random
from typing import Any, Callable, List as PyList, Sequence, Type

import pytest

from remerkleable import test_impl
from remerkleable.basic import uint8, uint16, uint64
from remerkleable.bitfields import Bitlist, Bitvector
from remerkleable.byte_arrays import ByteList, ByteVector, Bytes1, Bytes4, Bytes8, Bytes32, Bytes48, Bytes96
from remerkleable.complex import Container, List, MonoSubtreeView, Vector
from remerkleable.core import ObjType, View, assert_single_hash_func, same_hash_funcs
from remerkleable.progressive import CompatibleUnion, ProgressiveBitlist, ProgressiveByteList, ProgressiveContainer, \
    ProgressiveList
from remerkleable.settings import Root, ZERO_ROOT, hash_function, keccak256_hash, keccak256_merkle_hash, \
    keccak256_zero_hashes, merkle_hash, sha256_hash, zero_hashes
from remerkleable.tree import Gindex, Hasher, Keccak256PairNode, Keccak256RootNode, Node, PairNode, RootNode, \
    Sha256PairNode, Sha256RootNode, subtree_fill_to_contents, subtree_fill_to_depth, zero_node
from remerkleable.union import Union


def wide_hash(data: bytes) -> bytes:
    return sha512(data).digest()[:40]


def wide_merkle_hash(left: Root, right: Root) -> Root:
    assert len(left) == len(right) == 40
    return Root(wide_hash(left + right))


wide_zero_hashes: PyList[Root] = [Root(b'\x00' * 40)]
for _ in range(64):
    wide_zero_hashes.append(wide_merkle_hash(wide_zero_hashes[-1], wide_zero_hashes[-1]))


class WidePairNode(PairNode):
    __slots__ = ()


class WideRootNode(RootNode):
    __slots__ = ()


WIDE = Hasher('wide', wide_hash, wide_merkle_hash, wide_zero_hashes, WidePairNode, WideRootNode)


def test_hashers():
    assert [repr(h) for h in (Hasher.default, Hasher.sha256, Hasher.keccak256)] == \
        ['Hasher.default', 'Hasher.sha256', 'Hasher.keccak256']
    assert (Hasher.default.pair_node, Hasher.default.root_node) == (PairNode, RootNode)
    assert (Hasher.sha256.pair_node, Hasher.sha256.root_node) == (Sha256PairNode, Sha256RootNode)
    assert (Hasher.keccak256.pair_node, Hasher.keccak256.root_node) == (Keccak256PairNode, Keccak256RootNode)
    assert (Hasher.default.hash, Hasher.sha256.hash, Hasher.keccak256.hash) == (hash_function, sha256_hash, keccak256_hash)
    assert Hasher.default.zero_hashes == Hasher.sha256.zero_hashes
    assert [h.bytes_per_chunk for h in (Hasher.default, Hasher.sha256, Hasher.keccak256, WIDE)] == [32, 32, 32, 40]
    h = Hasher.keccak256
    # SHA-256 and Keccak-256 of 64 zero bytes, the latter EIP-8526's test case
    assert Hasher.sha256.zero_hashes[1].hex() == 'f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b'
    assert h.zero_hashes[1].hex() == 'ad3228b676f7d3cd4284a5443f17f1962b36e491b30a40b2405849e597ba5fb5'
    assert h.zero_hashes[2].hex() == 'b4c11951957c6f8f642c4af61cd6b24640fec6dc7fc607ee8206a99e92410d30'
    assert h.zero_hashes[255].hex() == '998eb736da0f9741c6cfc2dad952491708b7b4ddabb15d37699af13fed29c35d'
    a, b = Keccak256RootNode(Root(b'\x01' * 32)), Keccak256RootNode(Root(b'\x02' * 32))
    assert Keccak256PairNode(a, b).merkle_root().hex() == \
        '346d8c96a2454213fcc0daff3c96ad0398148181b9fa6488f7ae2c0af5b20aa0'
    assert type(h.zero_node(3)) is Keccak256RootNode and h.zero_node(3).merkle_root() == h.zero_hashes[3]
    # called on 64 bytes, the same as `merkle_hash` of their two halves
    for hasher in (Hasher.default, Hasher.sha256, h):
        assert hasher(a.root + b.root) == hasher.merkle_hash(a.root, b.root)
    # EIP-6493's test cases, of 64 and 65 bytes
    root, domain = b'\x11' * 32, bytes.fromhex('22334455' + '66' * 28)
    assert Hasher.sha256(root + domain).hex() == '0a625b7d56df9fa3a06ed2588119f685dbedb9668b824f474913731107022ee0'
    assert h(b'\x81' + root + domain).hex() == '2ab8c4474285a439223e291b3a078e6b72bff18c0e25907f43579f5eb402617e'
    # and of other lengths, also past a Keccak-256 block of 136 bytes
    assert Hasher.sha256(b'\x81' + root + domain).hex() == 'fe977e7a7a8e72fb16d9ea8eb6061b922fbcd75fc43c7cb4da73d96c274bb3cd'
    assert h(root * 5).hex() == '6304d8fb65347b0d22a0e3830903ca6b9969a6f1914c27eccb5e303026bed1eb'
    # the default's call raises on other lengths
    for data in (root, b'\x81' + root + domain):
        with pytest.raises(ValueError, match=f'hashes 64 bytes only, as a pair, not {len(data)};'):
            _ = Hasher.default(data)


def test_hashers_expand():
    chunk = RootNode(Root(b'\x03' * 32))
    for inner, outer in permutations((Hasher.default, Hasher.sha256, Hasher.keccak256), 2):
        for depth in range(1, 4):
            target = Gindex((1 << depth) + 1)
            filled = subtree_fill_to_contents([zero_node(0), chunk], depth, inner)
            expected = filled.merkle_root()
            full = subtree_fill_to_depth(inner.zero_node(0), depth, inner)
            for zeros in (full, full.summary(), inner.zero_node(depth)):
                written = zeros.setter(target, expand=True)(chunk)
                assert written.merkle_root() == expected and type(written) is type(filled) is inner.pair_node
                assert type(written.getter(Gindex(target - 1))) is inner.root_node
            # below a pair of another hasher, a zero subtree expands with its own
            tree = outer.pair_node(full.summary(), outer.zero_node(depth))
            written = tree.setter(Gindex(target + (1 << depth)), expand=True)(chunk)
            assert written.merkle_root() == outer.merkle_hash(expected, outer.zero_hashes[depth])
            assert type(written.get_left()) is inner.pair_node


def test_hashers_wide():
    a, b = RootNode(Root(b'\x01' * 40)), RootNode(Root(b'\x02' * 40))
    assert WIDE.pair_node(a, b).merkle_root() == WIDE.hash(b'\x01' * 40 + b'\x02' * 40)
    assert WIDE.zero_node(1).merkle_root() == WIDE.hash(bytes(80))
    # below a zero subtree, which expands with nodes of its size
    written = WIDE.zero_node(2).setter(Gindex(5), expand=True)(b)
    assert written.merkle_root() == WIDE.hash(WIDE.hash(bytes(40) + b'\x02' * 40) + WIDE.hash(bytes(80)))
    assert written.getter(Gindex(4)).root == bytes(40)


def test_hasher_binding():
    class Pair(PairNode):
        __slots__ = ()

    class Leaf(RootNode):
        __slots__ = ()

    with pytest.raises(TypeError, match='Keccak256RootNode already has a hasher'):
        _ = Hasher('test', keccak256_hash, keccak256_merkle_hash, keccak256_zero_hashes, Pair, Keccak256RootNode)
    with pytest.raises(TypeError, match='Keccak256PairNode already has a hasher'):
        _ = Hasher('test', keccak256_hash, keccak256_merkle_hash, keccak256_zero_hashes, Keccak256PairNode, Leaf)
    assert 'hasher' not in Pair.__dict__ and 'hasher' not in Leaf.__dict__

    h = Hasher.keccak256
    for root_node in (Keccak256RootNode, RootNode):
        with pytest.raises(TypeError, match=f'^{root_node.__name__} already has a hasher'):
            h.__init__('test', hash_function, merkle_hash, zero_hashes, Pair, root_node)
        assert (h.name, h.hash, h.merkle_hash, h.zero_hashes, h.pair_node, h.root_node) == \
            ('keccak256', keccak256_hash, keccak256_merkle_hash, keccak256_zero_hashes, Keccak256PairNode, Keccak256RootNode)
    assert 'hasher' not in Pair.__dict__

    def sha3_hash(data: bytes) -> bytes:
        return sha3_256(data).digest()

    def sha3_merkle_hash(left: Root, right: Root) -> Root:
        return Root(sha3_256(left + right).digest())

    test = Hasher('test', sha3_hash, sha3_merkle_hash, [ZERO_ROOT, sha3_merkle_hash(ZERO_ROOT, ZERO_ROOT)], Pair, Leaf)
    assert Pair.hasher is test and Leaf.hasher is test
    a, b = Leaf(Root(b'\x01' * 32)), Leaf(Root(b'\x02' * 32))
    assert Pair(a, b).merkle_root() == sha3_merkle_hash(a.root, b.root) == test(a.root + b.root)


COMPOSITES = (List, Vector, Bitlist, Bitvector, ByteList, ByteVector, ProgressiveList, ProgressiveBitlist,
              ProgressiveByteList, Container, Union)


def test_hash_keyword():
    for composite in COMPOSITES:
        assert composite(hash=Hasher.default) is composite
        for hasher in (Hasher.sha256, Hasher.keccak256):
            bound = composite(hash=hasher)
            assert bound is composite(hash=hasher) and bound.__bases__ == (composite,) and bound._hasher is hasher
            assert repr(bound) == f"<class '{composite.__module__}.{composite.__name__}(hash={hasher!r})'>"

    k = Hasher.keccak256
    for typ, hasher, name in (
            (List(hash=k)[uint64, 4], k, 'List(hash=Hasher.keccak256)[uint64, 4]'),
            (List(hash=Hasher.sha256)[uint64, 4], Hasher.sha256, 'List(hash=Hasher.sha256)[uint64, 4]'),
            (List[uint64, 4], Hasher.default, 'List[uint64, 4]'),
            (Vector(hash=k)[uint64, 4], k, 'Vector(hash=Hasher.keccak256)[uint64, 4]'),
            (Bitlist(hash=k)[8], k, 'Bitlist(hash=Hasher.keccak256)[8]'),
            (Bitvector(hash=k)[8], k, 'Bitvector(hash=Hasher.keccak256)[8]'),
            (ByteList(hash=k)[8], k, 'ByteList(hash=Hasher.keccak256)[8]'),
            (ByteVector(hash=k)[8], k, 'ByteVector(hash=Hasher.keccak256)[8]'),
            (ProgressiveList(hash=k)[uint64], k, 'ProgressiveList(hash=Hasher.keccak256)[uint64]'),
            (ProgressiveByteList(hash=k), k, 'ProgressiveByteList(hash=Hasher.keccak256)'),
            (ProgressiveBitlist(hash=k), k, 'ProgressiveBitlist(hash=Hasher.keccak256)'),
            (Union(hash=k)[None, uint8], k, 'Union(hash=Hasher.keccak256)[None, uint8]'),
            (CompatibleUnion({1: uint8}, hash=k), k, 'CompatibleUnion({\n    1: uint8}, hash=Hasher.keccak256)'),
            (CompatibleUnion({1: uint8}, hash=Hasher.sha256), Hasher.sha256,
             'CompatibleUnion({\n    1: uint8}, hash=Hasher.sha256)'),
    ):
        assert typ._hasher is hasher and typ.type_repr() == name
    for alias in (Bytes1, Bytes4, Bytes8, Bytes32, Bytes48, Bytes96):
        n = alias.vector_length()
        for hasher in (Hasher.sha256, k):
            typ = alias(hash=hasher)
            assert typ._hasher is hasher and not issubclass(typ, alias)
            assert typ.type_repr() == f'ByteVector(hash={hasher!r})[{n}]'
        assert alias(hash=Hasher.default) is alias and alias(b'\x01' * n) == b'\x01' * n

    # a field named hash
    for hasher in (Hasher.sha256, k):
        class Block(Container(hash=hasher)):
            hash: Bytes32
            number: uint64

        class Frame(ProgressiveContainer(active_fields=[1, 0, 1], hash=hasher)):
            hash: Bytes32
            number: uint64

        for typ, keyword in ((Block, f'Container(hash={hasher!r})'),
                             (Frame, f'ProgressiveContainer(active_fields=[1, 0, 1], hash={hasher!r})')):
            assert typ._hasher is hasher and typ.type_repr().startswith(f'{typ.__name__}({keyword}):\n')
            assert typ(hash=b'\x02' * 32, number=5).hash == b'\x02' * 32

    # the keyword goes before brackets, on composite types, and gives a type
    for typ in (List[uint64, 4], Vector[uint64, 4], Bitlist[8], Bitvector[8], ByteList[8], ByteVector[48],
                ProgressiveList[uint64], ProgressiveBitlist(hash=k), ProgressiveByteList(hash=k), Union[None, uint8], uint64):
        with pytest.raises(TypeError):
            typ(hash=k)
    for call in (lambda: ProgressiveByteList(b'abc', hash=k), lambda: List(hash=Hasher.default, limit=4),
                 lambda: Bytes32(bytes(32), hash=Hasher.default)):
        with pytest.raises(TypeError, match='takes no other arguments'):
            call()
    for composite in COMPOSITES:
        for name in ('backing', 'hook', 'append_nodes', 'selector', 'value'):
            for hasher in (Hasher.default, k):
                with pytest.raises(TypeError, match='takes no other arguments'):
                    composite(hash=hasher, **{name: 0})


def with_hash(typ: Type[View], hasher: Hasher) -> Type[View]:
    # `typ` with every type of its tree written with `hash=hasher`
    if issubclass(typ, Container):
        if issubclass(typ, ProgressiveContainer):
            base = ProgressiveContainer(active_fields=typ._active_fields, hash=hasher)
        else:
            base = Container(hash=hasher)
        fields = {fkey: with_hash(ftype, hasher) for fkey, ftype in typ.fields().items()}
        return type(base)(typ.__name__, (base,), {'__annotations__': fields})
    if issubclass(typ, CompatibleUnion):
        return CompatibleUnion({selector: with_hash(t, hasher) for selector, t in typ.options().items()}, hash=hasher)
    if issubclass(typ, Union):
        return Union(hash=hasher)[tuple(None if t is None else with_hash(t, hasher) for t in typ.options())]
    if issubclass(typ, ProgressiveByteList):
        return ProgressiveByteList(hash=hasher)
    if issubclass(typ, ProgressiveList):
        return ProgressiveList(hash=hasher)[with_hash(typ.element_cls(), hasher)]
    if issubclass(typ, List):
        return List(hash=hasher)[with_hash(typ.element_cls(), hasher), typ.limit()]
    if issubclass(typ, Vector):
        return Vector(hash=hasher)[with_hash(typ.element_cls(), hasher), typ.vector_length()]
    if issubclass(typ, ProgressiveBitlist):
        return ProgressiveBitlist(hash=hasher)
    for composite, param in ((Bitlist, 'limit'), (Bitvector, 'vector_length'), (ByteList, 'limit'),
                             (ByteVector, 'vector_length')):
        if issubclass(typ, composite):
            return composite(hash=hasher)[getattr(typ, param)()]
    return typ  # basic types take no keyword


ZEROS = {h: {root: depth for depth, root in enumerate(h.zero_hashes) if depth > 0}
         for h in (Hasher.default, Hasher.sha256, Hasher.keccak256)}


def rehash(node: Node, hasher: Hasher) -> Root:
    # the root of a tree of the default hasher, every node computed with `hasher`: an independent expectation
    if node.is_leaf():
        depth = ZEROS[Hasher.default].get(node.root)
        return node.root if depth is None else hasher.zero_hashes[depth]
    return hasher.merkle_hash(rehash(node.get_left(), hasher), rehash(node.get_right(), hasher))


def built_by(node: Node, hasher: Hasher) -> bool:
    # every pair node and zero subtree of the hasher's classes
    if node.is_leaf():
        return node.root not in ZEROS[hasher] or type(node) is hasher.root_node
    return type(node) is hasher.pair_node and built_by(node.get_left(), hasher) and built_by(node.get_right(), hasher)


def same_nodes(a: Node, b: Node) -> bool:
    # the same node classes and roots at every position
    if type(a) is not type(b) or a.merkle_root() != b.merkle_root():
        return False
    return a.is_leaf() or (same_nodes(a.get_left(), b.get_left()) and same_nodes(a.get_right(), b.get_right()))


def merkleize(roots: Sequence[Root], hasher: Hasher) -> Root:
    # with zero chunks up to a power of two
    nodes = list(roots) + [ZERO_ROOT] * ((1 << (len(roots) - 1).bit_length()) - len(roots))
    while len(nodes) > 1:
        nodes = [hasher.merkle_hash(left, right) for left, right in zip(nodes[::2], nodes[1::2])]
    return nodes[0]


class Pair(Container):
    a: uint64
    b: List[uint16, 5]


class Single(Container):
    a: uint64


def pair(typ: Type[MonoSubtreeView], x: int) -> View:
    return typ.element_cls()(a=x, b=[x & 0xffff] * (x % 4))


def test_hash_shapes():
    k = Hasher.keccak256

    def new_hasher(name: str, hash: Callable[[bytes], bytes], function: Callable[[Root, Root], Root],
                   zeros: PyList[Root]) -> Hasher:
        class NewPairNode(PairNode):
            __slots__ = ()

        class NewRootNode(RootNode):
            __slots__ = ()

        return Hasher(name, hash, function, zeros, NewPairNode, NewRootNode)

    class Sha3:  # equal to every other Sha3, so unhashable: the rule is identity
        def __eq__(self, other: object) -> bool:
            return isinstance(other, Sha3)

        def __call__(self, a: Root, b: Root) -> Root:
            return Root(sha3_256(a + b).digest())

    def sha3_hash(data: bytes) -> bytes:
        return sha3_256(data).digest()

    sha3, sha3b = (new_hasher(name, sha3_hash, Sha3(), [ZERO_ROOT]) for name in ('sha3', 'sha3b'))
    k2 = new_hasher('k2', keccak256_hash, keccak256_merkle_hash, keccak256_zero_hashes)
    default2 = new_hasher('default2', hash_function, merkle_hash, zero_hashes)
    # a hasher's call takes its hash function on bytes, also where its hash function on pairs is another
    mixed = new_hasher('mixed', sha3_hash, keccak256_merkle_hash, keccak256_zero_hashes)
    for data in (bytes(64), bytes(65)):
        assert mixed(data) == sha3_hash(data) != keccak256_hash(data)
    # types are compatible only if they share the hash function, also where they never invoke it
    for typ in (List[uint64, 4], Vector[uint64, 5], Bitlist[8], Bitvector[257], ByteList[8], ByteVector[33],
                ProgressiveList[uint64], ProgressiveBitlist, ProgressiveByteList, Union[None, uint8],
                CompatibleUnion({1: uint8}), test_impl.SmallTestStruct, test_impl.ProgressiveSingleFieldContainerTestStruct,
                List[List[uint8, 4], 2], Union[None, Pair], Vector[uint64, 4], Bitvector[256], ByteVector[32], Single):
        _ = CompatibleUnion({1: with_hash(typ, k), 2: with_hash(typ, k2)})
        assert_single_hash_func(with_hash(typ, k2), k)
        assert same_hash_funcs(with_hash(typ, k2), with_hash(typ, k))
        for one, other in permutations((typ, with_hash(typ, sha3), with_hash(typ, sha3b), with_hash(typ, k)), 2):
            with pytest.raises(TypeError, match='compatible Merkleization'):
                _ = CompatibleUnion({1: one, 2: other})
            with pytest.raises(TypeError, match='is not Merkleized with'):
                assert_single_hash_func(one, other._hasher)
            assert not same_hash_funcs(one, other)
    assert same_hash_funcs(ProgressiveByteList, ProgressiveList[uint8])
    assert not same_hash_funcs(ProgressiveByteList, ByteList[8])

    # also where only the outer type is written with the keyword
    class Plain(Container):
        a: Pair

    class Hashed(Container(hash=k)):
        a: Pair

    for typ, hashed in ((Vector[Pair, 1], Vector(hash=k)[Pair, 1]), (Plain, Hashed)):
        with pytest.raises(TypeError, match='compatible Merkleization'):
            _ = CompatibleUnion({1: typ, 2: hashed})
    wide, eight = (type(Container)(name, (Container,), {'__annotations__': {f'f{i}': Bytes32 for i in range(n)}})
                   for name, n in (('Wide', 11), ('Eight', 7)))
    for typ, listed in (
            (Hashed, 'a (Hasher.default), a.b (Hasher.default)'),
            (List(hash=k)[Pair, 4], '[] (Hasher.default), [].b (Hasher.default)'),
            (List(hash=k)[List[Pair, 4], 2], '[] (Hasher.default), [][] (Hasher.default), [][].b (Hasher.default)'),
            (Union(hash=k)[None, Pair], 'option[1] (Hasher.default), option[1].b (Hasher.default)'),
            (CompatibleUnion({1: Pair}, hash=k), 'option[1] (Hasher.default), option[1].b (Hasher.default)'),
            (wide, 'the type itself (Hasher.default), ' + ', '.join(f'f{i} (Hasher.default)' for i in range(7)) +
             ', and 4 more'),
            (eight, 'the type itself (Hasher.default), ' + ', '.join(f'f{i} (Hasher.default)' for i in range(7))),
    ):
        with pytest.raises(TypeError) as e:
            assert_single_hash_func(typ, k)
        assert str(e.value) == f'{typ.__name__} is not Merkleized with Hasher.keccak256 throughout: {listed}'

    # with the default's function, whatever they are written with
    for typ in (List[uint64, 4], Vector[uint64, 4], Bitvector[256], ByteVector[32], Single):
        _ = CompatibleUnion({1: typ, 2: with_hash(typ, Hasher.sha256), 3: with_hash(typ, default2)})
        assert_single_hash_func(with_hash(typ, default2), Hasher.sha256)
        assert same_hash_funcs(with_hash(typ, default2), typ)

    # coerced to and from a function other than Keccak-256's
    pair = Pair(a=7, b=[1, 2, 3])
    for v in (Vector[uint64, 5](*range(5)), Vector[Pair, 2](pair, pair), List[Pair, 2](pair, pair)):
        data = v.encode_bytes()
        for one, other in permutations((type(v), with_hash(type(v), sha3))):
            assert same_nodes(other.coerce_view(one.decode_bytes(data)).get_backing(),
                              other.decode_bytes(data).get_backing())


@pytest.mark.parametrize("name, typ, value, serialized, root, obj", test_impl.test_data)
def test_impl_rows_hashed(name: str, typ: Type[View], value: View, serialized: str, root: str, obj: ObjType):
    for hasher in (Hasher.sha256, Hasher.keccak256):
        hashed = with_hash(typ, hasher)
        expected = rehash(value.get_backing(), hasher)
        values = [hashed.decode_bytes(bytes.fromhex(serialized)), hashed.from_obj(obj),
                  hashed.deserialize(BytesIO(bytes.fromhex(serialized)), len(serialized) // 2)]
        values.append(hashed.view_from_backing(values[0].get_backing()))
        if issubclass(typ, (Bitlist, Bitvector, ProgressiveBitlist)):
            values.append(hashed(list(values[0])))
        for v in values:
            assert v.hash_tree_root() == expected and built_by(v.get_backing(), hasher)
            assert v.encode_bytes().hex() == serialized and v.to_obj() == obj
        if not issubclass(typ, CompatibleUnion):  # no default
            default = hashed.default_node()
            assert default.merkle_root() == rehash(typ.default_node(), hasher) and built_by(default, hasher)
    # coerced to and from Keccak-256
    data = bytes.fromhex(serialized)
    for one, other in permutations((typ, with_hash(typ, Hasher.keccak256))):
        assert same_nodes(other.coerce_view(one.decode_bytes(data)).get_backing(), other.decode_bytes(data).get_backing())
        if not issubclass(typ, CompatibleUnion):
            assert same_nodes(other.coerce_view(one.default(None)).get_backing(), other.default_node())


@pytest.mark.parametrize("typ, element, steps", [
    (List[uint64, 100], lambda t, x: x, 400),
    (List[Pair, 33], pair, 400),
    (ProgressiveList[uint64], lambda t, x: x, 400),
    (ProgressiveList[Pair], pair, 400),
    (Bitlist[600], lambda t, x: bool(x & 1), 2400),  # past the first chunks
    (ProgressiveBitlist, lambda t, x: bool(x & 1), 2400),
])
def test_hashed_sequences(typ: Type[View], element: Callable[[Type[View], int], Any], steps: int):
    limit = typ.limit() if issubclass(typ, (List, Bitlist)) else steps  # progressive lists have none
    for hasher in (Hasher.sha256, Hasher.keccak256):
        rng = Random(0)
        values = (typ(), with_hash(typ, hasher)())
        for _ in range(steps):
            n, x, action = len(values[0]), rng.getrandbits(64), rng.random()
            for v in values:
                if n < limit and (action < 0.5 or n == 0):
                    v.append(element(type(v), x))
                elif action < 0.75:
                    v.pop()
                else:
                    v[x % n] = element(type(v), x)
            assert values[1].hash_tree_root() == rehash(values[0].get_backing(), hasher)
            assert built_by(values[1].get_backing(), hasher)


@pytest.mark.parametrize("name, typ, value, serialized, root, obj", [
    row for row in test_impl.test_data if issubclass(row[1], Container) and not issubclass(row[1], ProgressiveContainer)])
def test_hashed_nesting(name: str, typ: Type[View], value: View, serialized: str, root: str, obj: ObjType):
    # each type hashes with its own function, whatever holds it
    for outer, inner in permutations((Hasher.default, Hasher.keccak256)):
        base = Container(hash=outer)
        fields = {fkey: with_hash(ftype, inner) for fkey, ftype in typ.fields().items()}
        v = type(base)(typ.__name__, (base,), {'__annotations__': fields}).decode_bytes(bytes.fromhex(serialized))
        roots = [rehash(getattr(value, fkey).get_backing(), inner) for fkey in fields]
        assert v.hash_tree_root() == merkleize(roots, outer)


def test_hashed_coercion():
    # a value of another hash function goes into a slot as its bytes decoded by the slot's type
    k = Hasher.keccak256

    def nested(slot: Type[View], hasher: Hasher, base: View, e: View) -> PyList[View]:
        # every construction, append, set and change that puts `e` into a slot of type `slot`; `base` fills the others
        lst, vec, plist = List(hash=hasher)[slot, 4], Vector(hash=hasher)[slot, 2], ProgressiveList(hash=hasher)[slot]
        union, cu = Union(hash=hasher)[None, slot], CompatibleUnion({1: slot}, hash=hasher)
        wrappers = [type(c)('Wrapper', (c,), {'__annotations__': {'x': slot}})
                    for c in (Container(hash=hasher), ProgressiveContainer(active_fields=[1], hash=hasher))]
        appended, assigned = [lst(), plist()], [lst(base), vec(base, base), plist(base)]
        changed = [union(), cu(selector=1, data=base)]
        for v in appended:
            v.append(e)
        for v in assigned:
            v[0] = e
        for v in changed:
            v.change(1, e)
        fields = [w(x=base) for w in wrappers]
        for v in fields:
            v.x = e
        built = [lst(e), lst([e]), vec(e, e), vec([e, base]), plist(e), union(selector=1, value=e),
                 cu(selector=1, data=e)] + [w(x=e) for w in wrappers]
        return built + appended + assigned + changed + fields

    class Lists(Container):
        bits: Bitlist[600]
        data: ByteList[100]

    pair = Pair(a=7, b=[1, 2, 3])
    cases = [(type(v), with_hash(type(v), k), v.encode_bytes()) for v in (
        pair, List[Pair, 4](pair, pair), Lists(bits=[True, False] * 300, data=b'\x05' * 70), Vector[uint64, 8](*range(8)),
        Bitlist[600]([True, False] * 300), Bytes48(b'\x03' * 48),
        ProgressiveByteList(b'\x05' * 40), ProgressiveBitlist([True, False] * 300),
        Union[None, Pair](selector=1, value=pair), CompatibleUnion({1: Pair})(selector=1, data=pair))]
    # also where only the element type is written with the keyword
    cases.append((Vector[Pair, 2], Vector[with_hash(Pair, k), 2], Vector[Pair, 2](pair, pair).encode_bytes()))
    # also where the limits differ, and between classes of the same functions
    cases.append((List[uint64, 8], with_hash(List[uint64, 4], k), List[uint64, 8](1, 2, 3).encode_bytes()))
    cases.append((Pair, with_hash(Pair, Hasher.default), pair.encode_bytes()))
    # also where only the union is written with the keyword, and its option's limit differs
    held = CompatibleUnion({1: List[uint64, 8]})(selector=1, data=List[uint64, 8](1, 2, 3))
    cases.append((type(held), CompatibleUnion({1: List[uint64, 4]}, hash=k), held.encode_bytes()))
    # also between unions whose options line up by position but not by selector
    x_hashed, x_plain, y_hashed, y_plain = [type(base)('Option', (base,), {'__annotations__': {fkey: ftype}})
                                            for base, fkey in ((ProgressiveContainer(active_fields=[1]), 'x'),
                                                               (ProgressiveContainer(active_fields=[0, 1]), 'y'))
                                            for ftype in (List(hash=k)[uint64, 4], List[uint64, 4])]
    one, other = CompatibleUnion({2: x_hashed, 3: y_plain}), CompatibleUnion({1: y_hashed, 2: x_plain})
    cases.append((one, other, one(selector=2, data=x_hashed(x=[1, 2])).encode_bytes()))
    for typ, hashed, data in cases:
        for slot, other in permutations((typ, hashed)):
            decoded = slot.decode_bytes(data)
            for hasher in (Hasher.default, k):
                for got, expected in zip(nested(slot, hasher, decoded, other.decode_bytes(data)),
                                         nested(slot, hasher, decoded, decoded)):
                    assert same_nodes(got.get_backing(), expected.get_backing())

    # where only types of one chunk, which invoke no hash, differ in their function, the nodes are kept
    for typ, hashed, data in ((List[Bytes32, 4], List[Bytes32(hash=k), 4], b'\x01' * 64),
                              (Vector[Single, 3], Vector[with_hash(Single, k), 3], bytes(range(24))),
                              (Single, with_hash(Single, k), bytes(range(8)))):
        for one, other in permutations((typ, hashed)):
            v = one.decode_bytes(data)
            assert other.coerce_view(v).get_backing() is v.get_backing()
    # and beside a field that is rehashed, the pairs over the other fields
    quad = [type(Container)('Quad', (Container,), {'__annotations__': {'a': with_hash(Bytes48, h), 'b': uint64,
                                                                       'c': uint64, 'd': uint64}})
            for h in (Hasher.default, k)]
    for one, other in permutations(quad):
        v = one.decode_bytes(bytes(72))
        assert other.coerce_view(v).get_backing().get_right() is v.get_backing().get_right()

    # a subclass that adds a field hashes as itself, also once its parent of one chunk is coerced
    parents = (Single, with_hash(Single, k))
    for one, other in permutations(parents):
        _ = other.coerce_view(one.decode_bytes(bytes(8)))
    wider = [type(Container)('Wider', (t,), {'__annotations__': {'b': with_hash(Bytes48, t._hasher)}}) for t in parents]
    for one, other in permutations(wider):
        v = one.decode_bytes(bytes(56))
        assert same_nodes(other.coerce_view(v).get_backing(), other.decode_bytes(bytes(56)).get_backing())


def test_hashed_zero_chunks():
    # nodes that stand for no value are of the type's hasher, so that an expanding write below them uses it
    k = Hasher.keccak256

    class Sparse(ProgressiveContainer(active_fields=[1, 0, 1], hash=k)):
        a: uint64
        b: uint64

    union = Union(hash=k)[None, uint64]
    u = union(selector=1, value=uint64(5))
    u.change(0, None)
    plist, pbits = ProgressiveList(hash=k)[uint64], ProgressiveBitlist(hash=k)
    popped = [plist(*range(n)) for n in (1, 5)] + [pbits([True] * n) for n in (1, 257)]
    for v in popped:
        v.pop()  # to empty, or the last subtree goes
    appended = [plist(), pbits()]
    appended[0].append(1)
    appended[1].append(True)
    vector = Vector(hash=k)[uint64, 20]  # five chunks
    for backing, gindex in (
            # an inactive field
            (Sparse(a=1, b=2).get_backing(), Sparse.chunk_to_gindex(1)),
            (Sparse.default_node(), Sparse.chunk_to_gindex(1)),
            # the None option
            (union().get_backing(), 2), (union(selector=0, value=None).get_backing(), 2), (u.get_backing(), 2),
            (union.default_node(), 2),
            # empty contents, and the subtree a pop empties
            (plist().get_backing(), 2), (plist.default_node(), 2), (pbits.default_node(), 2),
            (popped[0].get_backing(), 2), (popped[1].get_backing(), 5), (popped[2].get_backing(), 2),
            (popped[3].get_backing(), 5),
            # the chunk after the last subtree, filled or appended
            (plist(1).get_backing(), 5), (appended[0].get_backing(), 5), (appended[1].get_backing(), 5),
            # padding after the last chunk, of a list and of a vector's default
            (List(hash=k)[uint64, 12](*range(9)).get_backing(), 11), (vector.default_node(), 13),
    ):
        node = backing.getter(Gindex(gindex))
        assert type(backing) is k.pair_node and type(node) is k.root_node and node.root == ZERO_ROOT
    assert vector.default_node().merkle_root() == k.zero_hashes[3]  # and the two padding chunks at gindex 7

    # a union's pair is of its hasher, whatever its content
    c = CompatibleUnion({1: uint64}, hash=k)(selector=1, data=uint64(5))
    built = c.get_backing()
    c.change(1, uint64(6))
    u.change(1, uint64(6))
    assert type(built) is type(c.get_backing()) is type(u.get_backing()) is k.pair_node


def test_eip_8526_vectors():
    k = Hasher.keccak256
    # Test Cases: a SHA-256 list of one Keccak-256 element, two zero chunks
    t = List[ByteVector(hash=k)[64], 1](bytes(64))
    assert t.get_backing().getter(Gindex(2)).merkle_root().hex() == \
        'ad3228b676f7d3cd4284a5443f17f1962b36e491b30a40b2405849e597ba5fb5'
    assert t.hash_tree_root().hex() == '69335a635977117abab65bb8c344f71463eb500380c8861f7fa81ecba782196e'
    # the other way round: the SHA-256 element keeps its root; the zero chunks above it and the mix-in use Keccak-256
    v = List(hash=k)[ByteVector[64], 4](bytes(64))
    assert [v.get_backing().getter(Gindex(g)).merkle_root().hex() for g in (8, 5, 4, 2, 1)] == [
        'f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b',
        'ad3228b676f7d3cd4284a5443f17f1962b36e491b30a40b2405849e597ba5fb5',
        '7298b933d58cf3cf14355044c24bb6777c58a1cbbb71dd4e72e859cef2b455f9',
        'deaffebadde8ed0337d5bdc5b64905ba1f95cc8cd320c3dfc9516ff785ff4a27',
        'ff2a12faced5f99d412248bc65acb6d631ee95cb13b5471cd8b19b3e00660f39']
