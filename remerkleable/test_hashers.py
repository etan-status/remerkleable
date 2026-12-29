from hashlib import sha3_256
from io import BytesIO
from itertools import batched, permutations
from random import Random
from typing import Any, Callable, List as PyList, Sequence, Type

import pytest

from remerkleable import test_impl
from remerkleable.basic import boolean, uint8, uint16, uint32, uint64, uint128, uint256
from remerkleable.bitfields import Bitlist, Bitvector
from remerkleable.byte_arrays import ByteList, ByteVector, Bytes1, Bytes4, Bytes8, Bytes32, Bytes40, Bytes48, Bytes96, \
    hash_tree_root, root_type
from remerkleable.complex import Container, List, MonoSubtreeView, Vector
from remerkleable.core import BasicView, ObjType, Path, View, assert_single_hash_func, same_tree_layout
from remerkleable.progressive import CompatibleUnion, ProgressiveBitlist, ProgressiveByteList, ProgressiveContainer, \
    ProgressiveList
from remerkleable.settings import Root, ZERO_ROOT, shake256_320_zero_hashes, zero_hashes, \
    hash_function, merkle_hash, sha256_hash, shake256_320_hash, shake256_320_merkle_hash
from remerkleable.tree import Gindex, Hasher, Node, PairNode, RootNode, Sha256PairNode, Sha256RootNode, Shake256_320PairNode, \
    Shake256_320RootNode, subtree_fill_to_contents, subtree_fill_to_depth, zero_node
from remerkleable.union import Union


def sha3_256_hash(data: bytes) -> bytes:
    return sha3_256(data).digest()


def sha3_256_merkle_hash(left: Root, right: Root) -> Root:
    return Root(sha3_256(left + right).digest())


sha3_256_zero_hashes: PyList[Root] = [ZERO_ROOT]
for _ in range(64):
    sha3_256_zero_hashes.append(sha3_256_merkle_hash(sha3_256_zero_hashes[-1], sha3_256_zero_hashes[-1]))


class Sha3_256PairNode(PairNode):
    __slots__ = ()


class Sha3_256RootNode(RootNode):
    __slots__ = ()


SHA3_256 = Hasher('sha3_256', sha3_256_hash, sha3_256_merkle_hash, sha3_256_zero_hashes, Sha3_256PairNode, Sha3_256RootNode)


def test_hashers():
    h = Hasher.shake256_320
    assert [repr(hasher) for hasher in (Hasher.default, Hasher.sha256, h)] == \
        ['Hasher.default', 'Hasher.sha256', 'Hasher.shake256_320']
    assert (Hasher.default.pair_node, Hasher.default.root_node) == (PairNode, RootNode)
    assert (Hasher.sha256.pair_node, Hasher.sha256.root_node) == (Sha256PairNode, Sha256RootNode)
    assert (Hasher.default.hash, Hasher.sha256.hash) == (hash_function, sha256_hash)
    assert (h.pair_node, h.root_node, h.hash) == (Shake256_320PairNode, Shake256_320RootNode, shake256_320_hash)
    assert Hasher.default.zero_hashes == Hasher.sha256.zero_hashes
    assert [hasher.bytes_per_chunk for hasher in (Hasher.default, Hasher.sha256, h)] == [32, 32, 40]
    # SHA-256 of 64 zero bytes, and SHAKE256/320 of 80
    assert Hasher.sha256.zero_hashes[1].hex() == 'f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b'
    assert h.zero_hashes[1].hex() == 'e23705e003f45d695b63c3e87ab8fdc8226b493e61c42df923cc0f03b553aaafeb3e73f6eebbc399'
    assert h.zero_hashes[2].hex() == '4b60482917ba589454090488e0b7246f1b559a69449c96b77fb7fec6159b17b5c4a785d238c5d69a'
    assert h.zero_hashes[255].hex() == '56a7af9d46400898ad6df8b26f2f3c52f483057622e8a3306603448956585629de06256f5f343e07'
    a, b = Shake256_320RootNode(Root(b'\x01' * 40)), Shake256_320RootNode(Root(b'\x02' * 40))
    assert Shake256_320PairNode(a, b).merkle_root().hex() == \
        'b807065bb97bd85bd7504893cafb57bd8dfce2611d64587d37336189db6b4c30a20f8cfe7dc97d2a'
    assert type(h.zero_node(3)) is Shake256_320RootNode and h.zero_node(3).merkle_root() == h.zero_hashes[3]
    # called on two nodes, the same as `merkle_hash` of them
    for hasher in (Hasher.default, Hasher.sha256, h):
        left, right = (Root(byte * hasher.bytes_per_chunk) for byte in (b'\x01', b'\x02'))
        assert hasher(left + right) == hasher.merkle_hash(left, right)
    # on 64 and 65 bytes
    root, domain = b'\x11' * 32, bytes.fromhex('22334455' + '66' * 28)
    assert Hasher.sha256(root + domain).hex() == '0a625b7d56df9fa3a06ed2588119f685dbedb9668b824f474913731107022ee0'
    assert h(b'\x81' + root + domain).hex() == \
        '9fb973d8f50607e3065b1262f4e5df4350576ab34ab8692020a179b81df813239a664fff5c2b5c2d'
    # and on other lengths, also past a SHAKE256 block of 136 bytes
    assert Hasher.sha256(b'\x81' + root + domain).hex() == 'fe977e7a7a8e72fb16d9ea8eb6061b922fbcd75fc43c7cb4da73d96c274bb3cd'
    assert h(root * 5).hex() == '1c9765fb82a9bbfb13abeb433f7570cbd46512a2312e36fbbc67d141745998da856e494fae057a51'
    # the default's call raises on other lengths
    for data in (root, b'\x81' + root + domain):
        with pytest.raises(ValueError, match=f'hashes 64 bytes only, as a pair, not {len(data)};'):
            _ = Hasher.default(data)


def test_hashers_expand():
    chunk = RootNode(Root(b'\x03' * 32))
    for inner, outer in permutations((Hasher.default, Hasher.sha256, SHA3_256), 2):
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
    h = Hasher.shake256_320
    a, b = RootNode(Root(b'\x01' * 40)), RootNode(Root(b'\x02' * 40))
    assert h.pair_node(a, b).merkle_root() == h(b'\x01' * 40 + b'\x02' * 40)
    assert h.zero_node(1).merkle_root() == h(bytes(80))
    # below a zero subtree, which expands with nodes of its size
    written = h.zero_node(2).setter(Gindex(5), expand=True)(b)
    assert written.merkle_root() == h(h(bytes(40) + b'\x02' * 40) + h(bytes(80)))
    assert written.getter(Gindex(4)).root == bytes(40)


def test_hasher_binding():
    class Pair(PairNode):
        __slots__ = ()

    class Leaf(RootNode):
        __slots__ = ()

    with pytest.raises(TypeError, match='Shake256_320RootNode already has a hasher'):
        _ = Hasher('test', shake256_320_hash, shake256_320_merkle_hash, shake256_320_zero_hashes, Pair, Shake256_320RootNode)
    with pytest.raises(TypeError, match='Shake256_320PairNode already has a hasher'):
        _ = Hasher('test', shake256_320_hash, shake256_320_merkle_hash, shake256_320_zero_hashes, Shake256_320PairNode, Leaf)
    assert 'hasher' not in Pair.__dict__ and 'hasher' not in Leaf.__dict__

    h = Hasher.shake256_320
    for root_node in (Shake256_320RootNode, RootNode):
        with pytest.raises(TypeError, match=f'^{root_node.__name__} already has a hasher'):
            h.__init__('test', hash_function, merkle_hash, zero_hashes, Pair, root_node)
        assert (h.name, h.hash, h.merkle_hash, h.zero_hashes, h.pair_node, h.root_node) == \
            ('shake256_320', shake256_320_hash, shake256_320_merkle_hash, shake256_320_zero_hashes,
             Shake256_320PairNode, Shake256_320RootNode)
    assert 'hasher' not in Pair.__dict__

    test = Hasher('test', sha3_256_hash, sha3_256_merkle_hash, sha3_256_zero_hashes, Pair, Leaf)
    assert Pair.hasher is test and Leaf.hasher is test
    a, b = Leaf(Root(b'\x01' * 32)), Leaf(Root(b'\x02' * 32))
    assert Pair(a, b).merkle_root() == sha3_256_merkle_hash(a.root, b.root) == test(a.root + b.root)


COMPOSITES = (List, Vector, Bitlist, Bitvector, ByteList, ByteVector, ProgressiveList, ProgressiveBitlist,
              ProgressiveByteList, Container, Union)


def test_hash_keyword():
    for composite in COMPOSITES:
        assert composite(hash=Hasher.default) is composite
        for hasher in (Hasher.sha256, Hasher.shake256_320):
            bound = composite(hash=hasher)
            assert bound is composite(hash=hasher) and bound.__bases__ == (composite,) and bound._hasher is hasher
            assert repr(bound) == f"<class '{composite.__module__}.{composite.__name__}(hash={hasher!r})'>"

    h = Hasher.shake256_320
    for typ, hasher, name in (
            (List(hash=h)[uint64, 4], h, 'List(hash=Hasher.shake256_320)[uint64, 4]'),
            (List(hash=Hasher.sha256)[uint64, 4], Hasher.sha256, 'List(hash=Hasher.sha256)[uint64, 4]'),
            (List[uint64, 4], Hasher.default, 'List[uint64, 4]'),
            (Vector(hash=h)[uint64, 4], h, 'Vector(hash=Hasher.shake256_320)[uint64, 4]'),
            (Bitlist(hash=h)[8], h, 'Bitlist(hash=Hasher.shake256_320)[8]'),
            (Bitvector(hash=h)[8], h, 'Bitvector(hash=Hasher.shake256_320)[8]'),
            (ByteList(hash=h)[8], h, 'ByteList(hash=Hasher.shake256_320)[8]'),
            (ByteVector(hash=h)[8], h, 'ByteVector(hash=Hasher.shake256_320)[8]'),
            (ProgressiveList(hash=h)[uint64], h, 'ProgressiveList(hash=Hasher.shake256_320)[uint64]'),
            (ProgressiveByteList(hash=h), h, 'ProgressiveByteList(hash=Hasher.shake256_320)'),
            (ProgressiveBitlist(hash=h), h, 'ProgressiveBitlist(hash=Hasher.shake256_320)'),
            (Union(hash=h)[None, uint8], h, 'Union(hash=Hasher.shake256_320)[None, uint8]'),
            (CompatibleUnion({1: uint8}, hash=h), h, 'CompatibleUnion({\n    1: uint8}, hash=Hasher.shake256_320)'),
            (CompatibleUnion({1: uint8}, hash=Hasher.sha256), Hasher.sha256,
             'CompatibleUnion({\n    1: uint8}, hash=Hasher.sha256)'),
    ):
        assert typ._hasher is hasher and typ.type_repr() == name
    for alias in (Bytes1, Bytes4, Bytes8, Bytes32, Bytes40, Bytes48, Bytes96):
        n = alias.vector_length()
        for hasher in (Hasher.sha256, h):
            typ = alias(hash=hasher)
            assert typ._hasher is hasher and not issubclass(typ, alias)
            assert typ.type_repr() == f'ByteVector(hash={hasher!r})[{n}]'
        assert alias(hash=Hasher.default) is alias and alias(b'\x01' * n) == b'\x01' * n

    # a field named hash
    for hasher in (Hasher.sha256, h):
        class Block(Container(hash=hasher)):
            hash: Bytes32(hash=hasher)
            number: uint64

        class Frame(ProgressiveContainer(active_fields=[1, 0, 1], hash=hasher)):
            hash: Bytes32(hash=hasher)
            number: uint64

        for typ, keyword in ((Block, f'Container(hash={hasher!r})'),
                             (Frame, f'ProgressiveContainer(active_fields=[1, 0, 1], hash={hasher!r})')):
            assert typ._hasher is hasher and typ.type_repr().startswith(f'{typ.__name__}({keyword}):\n')
            assert typ(hash=b'\x02' * 32, number=5).hash == b'\x02' * 32

    # the keyword goes before brackets, on composite types, and gives a type
    for typ in (List[uint64, 4], Vector[uint64, 4], Bitlist[8], Bitvector[8], ByteList[8], ByteVector[48],
                ProgressiveList[uint64], ProgressiveBitlist(hash=h), ProgressiveByteList(hash=h), Union[None, uint8], uint64):
        with pytest.raises(TypeError):
            typ(hash=h)
    for call in (lambda: ProgressiveByteList(b'abc', hash=h), lambda: List(hash=Hasher.default, limit=4),
                 lambda: Bytes32(bytes(32), hash=Hasher.default)):
        with pytest.raises(TypeError, match='takes no other arguments'):
            call()
    for composite in COMPOSITES:
        for name in ('backing', 'hook', 'append_nodes', 'selector', 'value'):
            for hasher in (Hasher.default, h):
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
         for h in (Hasher.default, Hasher.sha256, Hasher.shake256_320, SHA3_256)}


def built_by(node: Node, hasher: Hasher) -> bool:
    # every pair node and zero subtree of the hasher's classes, and every leaf of its chunk size
    if node.is_leaf():
        return len(node.root) == hasher.bytes_per_chunk and (
            node.root not in ZEROS[hasher] or type(node) is hasher.root_node)
    return type(node) is hasher.pair_node and built_by(node.get_left(), hasher) and built_by(node.get_right(), hasher)


def same_nodes(a: Node, b: Node) -> bool:
    # the same node classes and roots at every position
    if type(a) is not type(b) or a.merkle_root() != b.merkle_root():
        return False
    return a.is_leaf() or (same_nodes(a.get_left(), b.get_left()) and same_nodes(a.get_right(), b.get_right()))


def merkleize(roots: Sequence[Root], hasher: Hasher) -> Root:
    # with zero chunks up to a power of two
    nodes = list(roots) + [hasher.zero_hashes[0]] * ((1 << (max(len(roots), 1) - 1).bit_length()) - len(roots))
    while len(nodes) > 1:
        nodes = [hasher.merkle_hash(left, right) for left, right in zip(nodes[::2], nodes[1::2])]
    return nodes[0]


def merkleize_progressive(roots: Sequence[Root], hasher: Hasher, count: int = 1) -> Root:
    # subtrees of 1, 4, 16, ... chunks
    if len(roots) == 0:
        return hasher.zero_hashes[0]
    subtree = list(roots[:count]) + [hasher.zero_hashes[0]] * (count - len(roots))
    return hasher.merkle_hash(merkleize(subtree, hasher), merkleize_progressive(roots[count:], hasher, 4 * count))


def pack(data: bytes, hasher: Hasher) -> PyList[Root]:
    size = hasher.bytes_per_chunk
    return [Root(data[i:i + size].ljust(size, b'\x00')) for i in range(0, len(data), size)]


def pack_bits(bits: Any, hasher: Hasher) -> PyList[Root]:
    return pack(sum(1 << i for i, bit in enumerate(bits) if bit).to_bytes((len(bits) + 7) // 8, 'little'), hasher)


def spec_chunks(v: Any, hasher: Hasher) -> tuple[PyList[Root], int]:
    # the chunks of a vector or list, and how many elements fit into one
    typ: Any = type(v)
    if isinstance(v, (Bitvector, Bitlist, ProgressiveBitlist)):
        return pack_bits(v, hasher), 8 * hasher.bytes_per_chunk
    if isinstance(v, bytes):
        return pack(v, hasher), hasher.bytes_per_chunk
    if typ.is_packed():
        elems_per_chunk = hasher.bytes_per_chunk // typ.element_cls().type_byte_length()
        elems = (el.encode_bytes() for el in v)
        return [pack(b''.join(part), hasher)[0] for part in batched(elems, elems_per_chunk)], elems_per_chunk
    return [spec_root(el, hasher) for el in v], 1


def spec_root(v: Any, hasher: Hasher) -> Root:
    # `hash_tree_root` by the rules of the specification
    typ: Any = type(v)
    zero = hasher.zero_hashes[0]
    if isinstance(v, (Union, CompatibleUnion)):
        content = v.value() if isinstance(v, Union) else v.data()
        root, mixed_in = zero if content is None else spec_root(content, hasher), v.selector()
    elif isinstance(v, Container):
        roots = [spec_root(getattr(v, fkey), hasher) for fkey in typ.fields()]
        if not isinstance(v, ProgressiveContainer):
            return merkleize(roots, hasher)
        active_fields, fields = typ._active_fields, iter(roots)
        chunks = [next(fields) if active else zero for active in active_fields]
        return hasher.merkle_hash(merkleize_progressive(chunks, hasher), pack_bits(active_fields, hasher)[0])
    elif isinstance(v, BasicView):
        return pack(v.encode_bytes(), hasher)[0]
    else:
        chunks, elems_per_chunk = spec_chunks(v, hasher)
        if isinstance(v, (Vector, Bitvector, ByteVector)):
            return merkleize(chunks, hasher)
        if isinstance(v, (List, Bitlist, ByteList)):
            chunk_limit = (typ.limit() + elems_per_chunk - 1) // elems_per_chunk
            root = merkleize(chunks + [zero] * (chunk_limit - len(chunks)), hasher)
        else:
            root = merkleize_progressive(chunks, hasher)
        mixed_in = len(v)
    return hasher.merkle_hash(root, pack(uint256(mixed_in).encode_bytes(), hasher)[0])


class Pair(Container):
    a: uint64
    b: List[uint16, 5]


class Single(Container):
    a: uint64


def pair(typ: Type[MonoSubtreeView], x: int) -> View:
    return typ.element_cls()(a=x, b=[x & 0xffff] * (x % 4))


def chunk(data: bytes) -> Root:
    return Root(data.ljust(40, b'\x00'))


def test_wide_leaves():
    h = Hasher.shake256_320
    # the leaves of fields, options, lengths and selectors have the size of a chunk
    class One(Container(hash=h)):
        x: uint16

    class Two(Container(hash=h)):
        x: uint8
        y: uint256

    class Prog(ProgressiveContainer(active_fields=[1, 0, 1], hash=h)):
        x: uint8
        y: uint256

    z = h.zero_hashes
    types: PyList[Any] = [List(hash=h)[One, 4], ProgressiveList(hash=h)[One],
                          Union(hash=h)[None, uint16], CompatibleUnion({1: uint16}, hash=h)]
    lst, plist, union, cu = types
    big = int.from_bytes(b'\x06' * 32, 'little')
    first, five, six = chunk(b'\x01'), chunk(b'\x05'), chunk(b'\x06' * 32)

    changed: PyList[Any] = [One(), Two(), union(), cu(selector=1), lst(), plist()]
    changed[0].x = 5
    changed[1].x, changed[1].y = 5, big
    changed[2].change(1, 5)
    changed[3].change(1, 5)
    for v in changed[4:]:
        v.append(One(x=5))
        v.append(One(x=6))
        v.pop()
    for v, root in (
            (One(), z[0]), (One(x=5), five), (changed[0], five),
            (Two(), z[1]), (Two(x=5, y=big), h(five + six)), (changed[1], h(five + six)),
            (union(), h(z[0] + z[0])), (union(selector=1), h(z[0] + first)),
            (union(selector=1, value=5), h(five + first)), (changed[2], h(five + first)),
            (Union(hash=h)[uint16, uint8](), h(z[0] + z[0])),
            (cu(selector=1), h(z[0] + first)), (cu(selector=1, data=5), h(five + first)), (changed[3], h(five + first)),
            (lst(), h(z[2] + z[0])), (lst(One(x=5)), h(h(h(five + z[0]) + z[1]) + first)),
            (changed[4], h(h(h(five + z[0]) + z[1]) + first)),
            (plist(), h(z[0] + z[0])), (plist(One(x=5)), h(h(five + z[0]) + first)), (changed[5], h(h(five + z[0]) + first)),
    ):
        assert v.hash_tree_root() == root and built_by(v.get_backing(), h)
    for v in changed[4:]:
        v.pop()
        assert v.hash_tree_root() == type(v)().hash_tree_root() and built_by(v.get_backing(), h)
    assert union().value() is None
    types = [ByteList(hash=h)[8], Bitlist(hash=h)[8], ProgressiveByteList(hash=h), ProgressiveBitlist(hash=h)]
    for typ in types:
        assert typ().hash_tree_root() == h(z[0] + z[0]) and built_by(typ.default_node(), h)

    v = Prog(x=5, y=big)
    for contents, root in ((v.get_backing().get_left(), h(five + h(h(h(z[0] + six) + z[1]) + z[0]))),
                           (Prog.default_node().get_left(), h(z[0] + h(z[2] + z[0])))):
        assert contents.merkle_root() == root and built_by(contents, h)
    v.x = 6
    assert v.get_backing().get_left().get_left().root == chunk(b'\x06')


def test_wide_packing():
    h = Hasher.shake256_320
    # whole values only: two of 16 bytes, one of 32 bytes
    for typ, per_chunk in ((uint8, 40), (uint16, 20), (uint32, 10), (uint64, 5), (uint128, 2), (uint256, 1)):
        limit = 4 * per_chunk
        elems = [typ(i + 1) for i in range(limit - per_chunk + 1)]
        data = [x.encode_bytes() for x in elems]
        chunks = [chunk(b''.join(data[i:i + per_chunk])) for i in range(0, len(elems), per_chunk)]
        length = chunk(bytes([len(elems)]))
        types: PyList[Any] = [List(hash=h)[typ, limit], ProgressiveList(hash=h)[typ], Vector(hash=h)[typ, len(elems)],
                              List(hash=h)[typ, limit + 1], Vector(hash=h)[typ, limit + 1]]
        lst, plist, vec, longer_lst, longer_vec = types
        assert lst.contents_depth() == vec.tree_depth() == 2
        assert longer_lst.contents_depth() == longer_vec.tree_depth() == 3
        for t, root in ((lst, h(merkleize(chunks, h) + length)), (vec, merkleize(chunks, h)),
                        (plist, h(merkleize_progressive(chunks, h) + length))):
            assigned = t() if t is vec else t(elems[::-1])
            for i, x in enumerate(elems):
                assigned[i] = x
            values = [t(elems), t.decode_bytes(b''.join(data)), assigned]
            if t is not vec:
                appended, popped = t(), t(elems + elems[:per_chunk - 1])
                for x in elems:
                    appended.append(x)
                while len(popped) > len(elems):
                    popped.pop()
                values += [appended, popped]
            for v in values:
                assert v.hash_tree_root() == root and built_by(v.get_backing(), h)
                assert list(v) == list(v.readonly_iter()) == elems and v.encode_bytes() == b''.join(data)
        for i in range(len(elems)):
            for t, first in ((lst, 8), (vec, 4)):
                assert (t / i).gindex() == first + i // per_chunk
            assert (plist / i).gindex() == plist.chunk_to_gindex(i // per_chunk)
        for t in (lst, plist):
            v = t(elems)
            for n in range(len(elems) - 1, -1, -1):
                v.pop()
                assert v.hash_tree_root() == t(elems[:n]).hash_tree_root() and built_by(v.get_backing(), h)


def test_wide_bytes():
    h = Hasher.shake256_320
    z = h.zero_hashes
    for n in (1, 31, 32, 33, 39, 40, 41, 80, 81, 200, 201):
        data = bytes(range(1, n + 1))
        chunks = [chunk(data[i:i + 40]) for i in range(0, n, 40)]
        length = chunk(bytes([n]))
        cases: PyList[tuple[Any, bytes]] = [
            (ByteVector(hash=h)[n], merkleize(chunks, h)),
            (ByteList(hash=h)[n], h(merkleize(chunks, h) + length)),
            (ByteList(hash=h)[16 * 40], h(merkleize(chunks + [z[0]] * (16 - len(chunks)), h) + length)),
            (ProgressiveByteList(hash=h), h(merkleize_progressive(chunks, h) + length))]
        for typ, root in cases:
            v = typ(data)
            assert v.hash_tree_root() == root and built_by(v.get_backing(), h)
            assert typ.view_from_backing(v.get_backing()).encode_bytes() == data
            for i in range(n):
                assert v.get_backing().getter((typ / i).gindex()).root == chunks[i // 40]
            default = typ.default_node()
            assert default.merkle_root() == typ().hash_tree_root() and built_by(default, h)


def test_wide_bits():
    h = Hasher.shake256_320
    z = h.zero_hashes
    for n in (1, 7, 8, 255, 256, 257, 319, 320, 321, 639, 640, 641, 1600, 1601):
        bits = [i % 3 == 0 or i == n - 1 for i in range(n)]
        number = sum(1 << i for i, bit in enumerate(bits) if bit)
        data, delimited = number.to_bytes((n + 7) // 8, 'little'), (number + (1 << n)).to_bytes(n // 8 + 1, 'little')
        chunks = [chunk(data[i:i + 40]) for i in range(0, len(data), 40)]
        length = chunk(n.to_bytes(2, 'little'))
        vec: Any = Bitvector(hash=h)[n]
        cases: PyList[tuple[Any, bytes, bytes]] = [
            (vec, merkleize(chunks, h), data),
            (Bitlist(hash=h)[n], h(merkleize(chunks, h) + length), delimited),
            (Bitlist(hash=h)[16 * 320], h(merkleize(chunks + [z[0]] * (16 - len(chunks)), h) + length), delimited),
            (ProgressiveBitlist(hash=h), h(merkleize_progressive(chunks, h) + length), delimited)]
        for typ, root, serialized in cases:
            assigned = typ() if typ is vec else typ([not bit for bit in bits])
            for i, bit in enumerate(bits):
                assigned[i] = bit
            values = [typ(bits), typ.decode_bytes(serialized), assigned]
            if typ is not vec:
                appended, popped = typ(), typ(bits)
                for bit in bits:
                    appended.append(bit)
                values.append(appended)
                for i in range(n - 1, -1, -1):
                    popped.pop()
                    if i % 80 in {0, 79}:
                        assert popped.hash_tree_root() == typ(bits[:i]).hash_tree_root()
                        assert built_by(popped.get_backing(), h)
            for v in values:
                assert v.hash_tree_root() == root and built_by(v.get_backing(), h)
                assert list(v) == [v[i] for i in range(n)] == bits and v.encode_bytes() == serialized
            for i in range(len(chunks)):
                assert values[0].get_backing().getter(typ.chunk_to_gindex(i)).root == chunks[i]
        for typ, _, _ in cases:
            for i in range(n):
                assert (typ / i).gindex() == typ.chunk_to_gindex(i // 320)
        assert vec.default_node().merkle_root() == z[vec.tree_depth()] and built_by(vec.default_node(), h)


def test_wide_active_fields():
    for hasher, limit in ((Hasher.default, 256), (SHA3_256, 256), (Hasher.shake256_320, 320)):
        size = hasher.bytes_per_chunk
        one, last_bit = Root(b'\x01'.ljust(size, b'\x00')), Root(b'\x80'.rjust(size, b'\x00'))
        at_limit: Any = [0] * (limit - 1) + [1]

        class Full(ProgressiveContainer(active_fields=at_limit, hash=hasher)):
            more: uint8

        v = Full(more=1)
        fields_root = merkleize_progressive([hasher.zero_hashes[0]] * (limit - 1) + [one], hasher)
        assert v.hash_tree_root() == hasher.merkle_hash(fields_root, last_bit) and built_by(v.get_backing(), hasher)
        assert v.get_backing().getter((Full / 'more').gindex()).root == one
        assert list(v.active_fields()) == at_limit and v.active_fields()._hasher is hasher
        assert (Full / '__active_fields__').navigate_type() is type(v.active_fields())
        assert Full().hash_tree_root() == Full.default_node().merkle_root()

        class OneLeft(ProgressiveContainer(active_fields=at_limit[1:], hash=hasher)):
            x: uint8

        assert list(OneLeft().active_fields()) == at_limit[1:] + [0]

        with pytest.raises(TypeError, match='no `more` field present'):
            class NoMore(ProgressiveContainer(active_fields=at_limit, hash=hasher)):
                x: uint8
        with pytest.raises(TypeError, match=f'cannot have more than {limit} entries'):
            class TooMany(ProgressiveContainer(active_fields=[0] + at_limit, hash=hasher)):
                more: uint8


def wrappers(h: Hasher) -> Sequence[tuple[str, Callable[[Any], Any]]]:
    base = ProgressiveContainer(active_fields=[1], hash=h)
    return (
        ('element', lambda t: List(hash=h)[t, 4]),
        ('element', lambda t: Vector(hash=h)[t, 2]),
        ('element', lambda t: ProgressiveList(hash=h)[t]),
        ('option[1]', lambda t: Union(hash=h)[None, t]),
        ('option[1]', lambda t: CompatibleUnion({1: t}, hash=h)),
        ('x', lambda t: type(Container)('Wrapper', (Container(hash=h),), {'__annotations__': {'x': t}})),
        ('x', lambda t: type(base)('Wrapper', (base,), {'__annotations__': {'x': t}})),
    )


def test_hash_shapes():
    h = Hasher.shake256_320

    def new_hasher(name: str, hash: Callable[[bytes], bytes], function: Callable[[Root, Root], Root],
                   zeros: PyList[Root]) -> Hasher:
        class NewPairNode(PairNode):
            __slots__ = ()

        class NewRootNode(RootNode):
            __slots__ = ()

        return Hasher(name, hash, function, zeros, NewPairNode, NewRootNode)

    class Sha3_256:  # equal to every other Sha3_256, so unhashable: the rule is identity
        def __eq__(self, other: object) -> bool:
            return isinstance(other, Sha3_256)

        def __call__(self, a: Root, b: Root) -> Root:
            return Root(sha3_256(a + b).digest())

    sha3_256a, sha3_256b = (new_hasher(name, sha3_256_hash, Sha3_256(), [ZERO_ROOT]) for name in ('sha3_256a', 'sha3_256b'))
    h2 = new_hasher('h2', shake256_320_hash, shake256_320_merkle_hash, shake256_320_zero_hashes)
    default2 = new_hasher('default2', hash_function, merkle_hash, zero_hashes)
    # a hasher's call takes its hash function on bytes, also where its hash function on pairs is another
    mixed = new_hasher('mixed', sha3_256_hash, merkle_hash, zero_hashes)
    for data in (bytes(64), bytes(65)):
        assert mixed(data) == sha3_256_hash(data) != sha256_hash(data)
    # types are compatible only if they share the hash function, also where they never invoke it
    for typ in (List[uint64, 4], Vector[uint64, 5], Bitlist[8], Bitvector[257], ByteList[8], ByteVector[33],
                ProgressiveList[uint64], ProgressiveBitlist, ProgressiveByteList, Union[None, uint8],
                CompatibleUnion({1: uint8}), test_impl.SmallTestStruct, test_impl.ProgressiveSingleFieldContainerTestStruct,
                List[List[uint8, 4], 2], Union[None, Pair], Vector[uint64, 4], Bitvector[256], ByteVector[32], Single):
        _ = CompatibleUnion({1: with_hash(typ, h), 2: with_hash(typ, h2)}, hash=h)
        assert_single_hash_func(with_hash(typ, h2), h)
        assert same_tree_layout(with_hash(typ, h2), with_hash(typ, h))
        for one, other in permutations((typ, with_hash(typ, sha3_256a), with_hash(typ, sha3_256b), with_hash(typ, h)), 2):
            with pytest.raises(TypeError, match='compatible Merkleization'):
                _ = CompatibleUnion({1: one, 2: other})
            with pytest.raises(TypeError, match='is Merkleized with'):
                assert_single_hash_func(one, other._hasher)
            assert not same_tree_layout(one, other)
    assert same_tree_layout(ProgressiveByteList, ProgressiveList[uint8])
    assert not same_tree_layout(ProgressiveByteList, ByteList[8])

    # a type holds types of its own hash function only
    for outer, inner in permutations((Hasher.default, h)):
        for name, wrap in wrappers(outer):
            for typ in (Bytes32, Pair):
                with pytest.raises(TypeError) as e:
                    wrap(with_hash(typ, inner))
                assert str(e.value) == f'{name}: {with_hash(typ, inner).__name__} is Merkleized with {inner!r}, not {outer!r}'

    # with the default's function, whatever they are written with
    for typ in (List[uint64, 4], Vector[uint64, 4], Bitvector[256], ByteVector[32], Single):
        _ = CompatibleUnion({1: typ, 2: with_hash(typ, Hasher.sha256), 3: with_hash(typ, default2)})
        assert_single_hash_func(with_hash(typ, default2), Hasher.sha256)
        assert same_tree_layout(with_hash(typ, default2), typ)

    # coerced to and from a function that the library does not have
    pair = Pair(a=7, b=[1, 2, 3])
    for v in (Vector[uint64, 5](*range(5)), Vector[Pair, 2](pair, pair), List[Pair, 2](pair, pair)):
        data = v.encode_bytes()
        for one, other in permutations((type(v), with_hash(type(v), sha3_256a))):
            assert same_nodes(other.coerce_view(one.decode_bytes(data)).get_backing(),
                              other.decode_bytes(data).get_backing())


def test_hash_tree_root():
    h = Hasher.shake256_320
    for hasher, name in ((Hasher.default, 'ByteVector[32]'), (Hasher.sha256, 'ByteVector(hash=Hasher.sha256)[32]'),
                         (h, 'ByteVector(hash=Hasher.shake256_320)[40]')):
        assert root_type(hasher) is root_type(hasher) and root_type(hasher).type_repr() == name

    # a basic value takes the chunk size of the hasher that is named
    for v in (boolean(True), uint8(1), uint64(1), uint256(1)):
        for root, hasher, size in ((hash_tree_root(v), Hasher.default, 32), (hash_tree_root(v, hash=h), h, 40),
                                   (hash_tree_root(v, hash=SHA3_256), SHA3_256, 32)):
            assert root == b'\x01' + bytes(size - 1) and type(root) is root_type(hasher)

    # a composite value has the hasher of its type, and naming another hash function is an error
    for typ in (Single, Bytes1, List[uint64, 4], Union[None, uint8]):
        for hasher in (Hasher.default, Hasher.sha256, h, SHA3_256):
            hashed = with_hash(typ, hasher).default(None)
            assert type(hash_tree_root(hashed)) is type(hash_tree_root(hashed, hash=hasher)) is root_type(hasher)
            assert hash_tree_root(hashed) == hash_tree_root(hashed, hash=hasher) == hashed.hash_tree_root()
            for other in (x for x in (Hasher.default, h, SHA3_256) if x.merkle_hash is not hasher.merkle_hash):
                with pytest.raises(TypeError) as e:
                    _ = hash_tree_root(hashed, hash=other)
                assert str(e.value) == f'{type(hashed).__name__} is Merkleized with {hasher!r}, not {other!r}'
        assert type(hash_tree_root(typ.default(None), hash=Hasher.sha256)) is root_type(Hasher.default)  # same function


def test_path_hashers():
    class Frame(ProgressiveContainer(active_fields=[0, 1])):
        bits: ProgressiveBitlist

    for h in (Hasher.default, Hasher.shake256_320, SHA3_256):
        frames: Any = with_hash(List[Frame, 4], h)
        assert Path(frames).hashers() == []
        assert (frames / 3).hashers() == [h, h, h]

        frame = frames.element_cls()(bits=[True] * 700)
        tree = frames(frame, frame, frame, frame).get_backing()
        path = frames / 3 / 'bits' / 699
        gindex = path.gindex()
        node = tree.getter(gindex).merkle_root()
        for hasher in reversed(path.hashers()):
            sibling = tree.getter(Gindex(gindex ^ 1)).merkle_root()
            node = hasher.merkle_hash(sibling, node) if gindex & 1 else hasher.merkle_hash(node, sibling)
            gindex = Gindex(gindex >> 1)
        assert gindex == 1
        assert node == tree.merkle_root()


@pytest.mark.parametrize("name, typ, value, serialized, root, obj", test_impl.test_data)
def test_impl_rows_hashed(name: str, typ: Type[View], value: View, serialized: str, root: str, obj: ObjType):
    assert spec_root(value, Hasher.default).hex() == root
    for hasher in (Hasher.sha256, Hasher.shake256_320, SHA3_256):
        if (hashed := with_hash(typ, hasher)) is typ:  # basic types take no keyword
            continue
        expected = spec_root(value, hasher)
        values = [hashed.decode_bytes(bytes.fromhex(serialized)), hashed.from_obj(obj),
                  hashed.deserialize(BytesIO(bytes.fromhex(serialized)), len(serialized) // 2)]
        values.append(hashed.view_from_backing(values[0].get_backing()))
        if issubclass(typ, (Bitlist, Bitvector, ProgressiveBitlist)):
            values.append(hashed(list(values[0])))
        for v in values:
            assert v.hash_tree_root() == hash_tree_root(v) == expected and built_by(v.get_backing(), hasher)
            assert v.encode_bytes().hex() == serialized and v.to_obj() == obj
        if not issubclass(typ, CompatibleUnion):  # no default
            default = hashed.default_node()
            assert default.merkle_root() == spec_root(typ.default(None), hasher) and built_by(default, hasher)
    # coerced to and from another hash function, of the same and of another chunk size
    data = bytes.fromhex(serialized)
    for one, other in permutations((typ, with_hash(typ, SHA3_256), with_hash(typ, Hasher.shake256_320)), 2):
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
    for hasher in (Hasher.sha256, Hasher.shake256_320, SHA3_256):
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
            assert values[1].hash_tree_root() == spec_root(values[0], hasher)
            assert built_by(values[1].get_backing(), hasher)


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


def test_hashed_coercion():
    # a value of another hash function goes into a slot as its bytes decoded by the slot's type
    class Lists(Container):
        bits: Bitlist[600]
        data: ByteList[100]

    pair = Pair(a=7, b=[1, 2, 3])
    cases = [(type(v), with_hash(type(v), h), v.encode_bytes()) for h in (Hasher.shake256_320, SHA3_256) for v in (
        pair, List[Pair, 4](pair, pair), Lists(bits=[True, False] * 300, data=b'\x05' * 70), Vector[uint64, 8](*range(8)),
        Vector[Pair, 2](pair, pair), Bitlist[600]([True, False] * 300), Bytes48(b'\x03' * 48),
        ProgressiveByteList(b'\x05' * 40), ProgressiveBitlist([True, False] * 300),
        Union[None, Pair](selector=1, value=pair), CompatibleUnion({1: Pair})(selector=1, data=pair))]
    # also where the limits differ, and between classes of the same functions
    cases.append((List[uint64, 8], with_hash(List[uint64, 4], SHA3_256), List[uint64, 8](1, 2, 3).encode_bytes()))
    cases.append((Pair, with_hash(Pair, Hasher.default), pair.encode_bytes()))
    # also where the limit of a union's option differs
    held = CompatibleUnion({1: List[uint64, 8]})(selector=1, data=List[uint64, 8](1, 2, 3))
    cases.append((type(held), CompatibleUnion({1: List(hash=SHA3_256)[uint64, 4]}, hash=SHA3_256), held.encode_bytes()))
    # also between unions whose options line up by position but not by selector
    x, y = [type(base)('Option', (base,), {'__annotations__': {fkey: List[uint64, 4]}})
            for base, fkey in ((ProgressiveContainer(active_fields=[1]), 'x'),
                               (ProgressiveContainer(active_fields=[0, 1]), 'y'))]
    one, other = CompatibleUnion({2: x, 3: y}), with_hash(CompatibleUnion({1: y, 2: x}), SHA3_256)
    cases.append((one, other, one(selector=2, data=x(x=[1, 2])).encode_bytes()))
    for typ, hashed, data in cases:
        for slot, other in permutations((typ, hashed)):
            decoded = slot.decode_bytes(data)
            for got, expected in zip(nested(slot, slot._hasher, decoded, other.decode_bytes(data)),
                                     nested(slot, slot._hasher, decoded, decoded)):
                assert same_nodes(got.get_backing(), expected.get_backing())

    # types of one chunk invoke no hash, so the nodes are the same
    for one, other in permutations((Single, with_hash(Single, SHA3_256))):
        v = one.decode_bytes(bytes(range(8)))
        assert same_nodes(other.coerce_view(v).get_backing(), v.get_backing())

    # a subclass that adds a field hashes as itself, also once its parent of one chunk is coerced
    parents = (Single, with_hash(Single, SHA3_256))
    for one, other in permutations(parents):
        _ = other.coerce_view(one.decode_bytes(bytes(8)))
    wider = [type(Container)('Wider', (t,), {'__annotations__': {'b': with_hash(Bytes48, t._hasher)}}) for t in parents]
    for one, other in permutations(wider):
        v = one.decode_bytes(bytes(56))
        assert same_nodes(other.coerce_view(v).get_backing(), other.decode_bytes(bytes(56)).get_backing())


def test_embedded_trees():
    # a value goes into a slot as the slot's type builds it, whatever limit or kind its own type has
    class Named(Container):
        c: uint64
        d: List[uint16, 5]

    class More(Pair):
        c: uint64

    class Limit(Pair):
        b: List[uint16, 50]

    pair = Pair(a=7, b=[1, 2, 3])
    ints, abc, bits = List[uint64, 4](1, 2), ByteList[33](b'abc'), [True] * 300
    for value, v in (
            (ints, List[uint64, 8](1, 2)), (ints, ProgressiveList[uint64](1, 2)), (ProgressiveList[uint64](1, 2), ints),
            (abc, ByteList[32](b'abc')), (abc, ProgressiveByteList(b'abc')), (ProgressiveByteList(b'abc'), abc),
            (abc, List[uint8, 33](b'abc')), (List[uint8, 33](b'abc'), ByteList[32](b'abc')),
            (Bitlist[300](bits), Bitlist[600](bits)), (ProgressiveBitlist(bits), Bitlist[600](bits)),
            (Bitvector[300](bits), Bitlist[300](bits)), (List[Pair, 4](pair), List[Pair, 2](pair)),
            (List[List[uint8, 4], 2]([1, 2], [3]), List[List[uint8, 8], 2]([1, 2], [3])),
            (pair, Limit(a=7, b=[1, 2, 3])), (pair, More(a=7, b=[1, 2, 3], c=4)),
            (Union[None, List[uint64, 4]](selector=1, value=ints), Union[None, List[uint64, 8]](selector=1, value=ints)),
            (CompatibleUnion({1: Pair, 2: Pair})(selector=1, data=pair),
             CompatibleUnion({1: Limit})(selector=1, data=Limit(a=7, b=[1, 2, 3]))),
    ):
        for hasher in (Hasher.default, SHA3_256, Hasher.shake256_320):
            built, other = [with_hash(type(x), hasher).decode_bytes(x.encode_bytes()) for x in (value, v)]
            for got, expected in zip(nested(type(built), hasher, built, other), nested(type(built), hasher, built, built)):
                assert same_nodes(got.get_backing(), expected.get_backing())
    for _, wrap in wrappers(Hasher.default):
        assert same_tree_layout(wrap(Named), wrap(Pair))
    assert same_tree_layout(CompatibleUnion({2: Pair, 1: Pair}), CompatibleUnion({1: Pair, 2: Pair}))


def test_own_view_type():
    class Own(MonoSubtreeView):  # a type that no factory of the library makes, and that states no shape
        pass

    class Other(Own):
        pass

    assert same_tree_layout(List[Own, 4], List[Own, 4]) and not same_tree_layout(List[Own, 5], List[Own, 4])
    for typ in (Other, Vector[uint64, 4]):
        assert not same_tree_layout(typ, Own) and not same_tree_layout(Own, typ)


def test_wide_coercion():
    class Chunks(Container):  # up to 3 chunks of 32 bytes or 2 chunks of 40 bytes in each field
        bits: Bitlist[640]
        data: ByteList[80]
        ints: List[uint16, 40]
        bit_vector: Bitvector[640]
        byte_vector: ByteVector[80]
        int_vector: Vector[uint16, 40]

    data = Chunks(bits=[True] * 300, data=b'\x05' * 35, ints=range(20), bit_vector=[True] * 640,
                  byte_vector=b'\x06' * 80, int_vector=range(40)).encode_bytes()
    for h1, h2 in permutations((Hasher.default, Hasher.shake256_320, SHA3_256), 2):
        one, other = with_hash(Chunks, h1), with_hash(Chunks, h2)
        v = other.coerce_view(one.decode_bytes(data))
        assert same_nodes(v.get_backing(), other.decode_bytes(data).get_backing())
        assert v.hash_tree_root() == spec_root(v, h2)
        assert same_nodes(other.coerce_view(one()).get_backing(), other.default_node())


def test_hashed_zero_chunks():
    # nodes that stand for no value are of the type's hasher, so that an expanding write below them uses it
    h = Hasher.shake256_320

    class Sparse(ProgressiveContainer(active_fields=[1, 0, 1], hash=h)):
        a: uint64
        b: uint64

    union = Union(hash=h)[None, uint64]
    u = union(selector=1, value=uint64(5))
    u.change(0, None)
    plist, pbits = ProgressiveList(hash=h)[uint64], ProgressiveBitlist(hash=h)
    popped = [plist(*range(n)) for n in (1, 6)] + [pbits([True] * n) for n in (1, 321)]
    for v in popped:
        v.pop()  # to empty, or the last subtree goes
    appended = [plist(), pbits()]
    appended[0].append(1)
    appended[1].append(True)
    vector = Vector(hash=h)[uint64, 25]  # five chunks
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
            (List(hash=h)[uint64, 15](*range(11)).get_backing(), 11), (vector.default_node(), 13),
    ):
        node = backing.getter(Gindex(gindex))
        assert type(backing) is h.pair_node and type(node) is h.root_node and node.root == h.zero_hashes[0]
    assert vector.default_node().merkle_root() == h.zero_hashes[3]  # and the two padding chunks at gindex 7

    # a union's pair is of its hasher, whatever its content
    c = CompatibleUnion({1: uint64}, hash=h)(selector=1, data=uint64(5))
    built = c.get_backing()
    c.change(1, uint64(6))
    u.change(1, uint64(6))
    assert type(built) is type(c.get_backing()) is type(u.get_backing()) is h.pair_node


def test_eip_8526_vectors():
    h = Hasher.shake256_320
    # the EIP's Test Cases
    A: Any = Vector(hash=h)[uint64, 6]
    B: Any = Vector(hash=h)[uint128, 5]
    C: Any = Bitvector(hash=h)[577]
    D: Any = List(hash=h)[ByteVector(hash=h)[80], 4]

    class E(Container(hash=h)):
        x: uint64

    F: Any = List(hash=h)[uint64, 9]
    G: Any = Vector(hash=h)[uint256, 3]
    H: Any = Bitlist(hash=h)[577]
    I: Any = ProgressiveList(hash=h)[uint256]  # noqa: E741
    J: Any = ProgressiveBitlist(hash=h)

    class Square(ProgressiveContainer(active_fields=[1, 0, 1], hash=h)):
        side: uint16
        color: uint8

    class Circle(ProgressiveContainer(active_fields=[0, 1, 1], hash=h)):
        radius: uint16
        color: uint8

    K: Any = Union(hash=h)[None, uint64]
    L: Any = CompatibleUnion({1: Square, 2: Circle}, hash=h)

    bits = [k in [0, 256, 320] for k in range(577)]
    square = Square(side=1, color=2)
    for value, root in (
            (A([1, 2, 3, 4, 5, 6]), 'e0ba061b2cfabf115e5dc6385ef6cb07a720bc9fd7392b7f27788183dacbd49b9ea9457368fe3adf'),
            (B([1, 2, 3, 4, 5]), '4b8d49e8c364fec34f884a018c1886fe97eaac0fb68f4c50df9c88c82d17dfb12c08c90ec5841ebd'),
            (C(bits), '1c5d47c0c5c84cad68e87016f81762da0cac30c9ef32c2f968a4a80ec5719f880596214245d5c919'),
            (D([]), '5aa47a6cc1181945fb9ccec08782030cbd1d85469edb636cd2bbe12228769246ad827dd3bf024749'),
            (D([bytes(range(80))]), 'e469c66c2c0dcc9cc80c6b9a93db9e4c2282ff2fb3d6a34b9a33a2c96ca2173bff0fbfadeb8b788f'),
            (E(x=1), '01000000000000000000000000000000000000000000000000000000000000000000000000000000'),
            (F([1, 2, 3, 4, 5, 6]), '3d39c44e3a67974c80711572ac457d9f7d532265ab549436105113033d541d9bf76a1c3f66360930'),
            (G([1, 2, 3]), 'b9de43be23ea0b4056026192fd00b00f2399193bcbf9c72c2aec006b80cbf7a266015fbb2c74182f'),
            (H([]), '95f95044f85bd866b2acad61852750b5bfe39fc298cc9367189df221e54a13b72ee52b412c4003c3'),
            (H(bits), '840c79dc9ee4c2a963c24fe0df9959599487d60d8a4f8c6534d5bef8cf0401650438609c60d67460'),
            (I([]), 'e23705e003f45d695b63c3e87ab8fdc8226b493e61c42df923cc0f03b553aaafeb3e73f6eebbc399'),
            (I([1, 2, 3, 4, 5, 6]), '5059cc77c3f7eeb15ee0a4233082ebafdfda9cf3415f135e7ed6007c21afe21367ca7dc7219fd112'),
            (J([]), 'e23705e003f45d695b63c3e87ab8fdc8226b493e61c42df923cc0f03b553aaafeb3e73f6eebbc399'),
            (J(bits[:321]), '108b35c628beb68e3fc0f712c86a03cf654800bec2087ac7fcbd747fc79df2e110886cf01ae91cca'),
            (square, 'cdc2e51953ba909eea00328a4d870707b5c3407ed33dd0a58759d0a406661e5379b4738d67c44ed4'),
            (K(selector=0, value=None), 'e23705e003f45d695b63c3e87ab8fdc8226b493e61c42df923cc0f03b553aaafeb3e73f6eebbc399'),
            (K(selector=1, value=uint64(1)),
             'b516c8f362fc2f816a36b40a83184f675ae33b261f60199c5a04fac7a85b858be6f45d22bfbb4b69'),
            (L(selector=1, data=square), '3fd5b3d00199ccfb8dfbc4ab62cbf3e02dc57259676372adec3b43e2c007d1cce903d5ab95bb688c'),
    ):
        assert hash_tree_root(value).hex() == root


def test_eip_6493_vectors():
    h = Hasher.shake256_320
    Root: Any = root_type(h)
    Hash40: Any = Bytes40(hash=h)
    Domain: Any = Bytes40(hash=h)

    class SigningData(Container(hash=h)):
        object_root: Root
        domain: Domain

    def compute_signing_hash(ssz_object: Any, domain: Any) -> Any:
        signing_data = SigningData(object_root=hash_tree_root(ssz_object, hash=h), domain=domain)
        return Hash40(h(b'\x81' + signing_data.encode_bytes()))

    ssz_object = Root('0x' + '11' * 40)
    for domain, signing_hash in (
            ('0x22334455' + '66' * 36, '540f60754e9ca8011d7e9a23beeac1be9f038f0563ed6d397152f56b95d86584f226a633970078b8'),
            ('0x22334455' + '00' * 36, '179e83318fdbda5c9b724f81414a1b9fc9ebeba9ac1730f59872fe2c36ae1f2e0e87a57bcd958fc7'),
    ):
        assert compute_signing_hash(ssz_object, Domain(domain)).hex() == signing_hash
