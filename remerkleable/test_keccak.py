from hashlib import sha3_256
from itertools import permutations

import pytest

from remerkleable.settings import Root, ZERO_ROOT, keccak256_merkle_hash, keccak256_zero_hashes, merkle_hash, zero_hashes
from remerkleable.tree import Gindex, Hasher, Keccak256PairNode, Keccak256RootNode, PairNode, RootNode, \
    Sha256PairNode, Sha256RootNode, subtree_fill_to_contents, subtree_fill_to_depth, zero_node


def test_hashers():
    assert [repr(h) for h in (Hasher.default, Hasher.sha256, Hasher.keccak256)] == \
        ['Hasher.default', 'Hasher.sha256', 'Hasher.keccak256']
    assert (Hasher.default.pair_node, Hasher.default.root_node) == (PairNode, RootNode)
    assert (Hasher.sha256.pair_node, Hasher.sha256.root_node) == (Sha256PairNode, Sha256RootNode)
    assert (Hasher.keccak256.pair_node, Hasher.keccak256.root_node) == (Keccak256PairNode, Keccak256RootNode)
    assert Hasher.default.zero_hashes == Hasher.sha256.zero_hashes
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


def test_hasher_binding():
    class Pair(PairNode):
        __slots__ = ()

    class Leaf(RootNode):
        __slots__ = ()

    with pytest.raises(TypeError, match='Keccak256RootNode already has a hasher'):
        Hasher('test', keccak256_merkle_hash, keccak256_zero_hashes, Pair, Keccak256RootNode)
    with pytest.raises(TypeError, match='Keccak256PairNode already has a hasher'):
        Hasher('test', keccak256_merkle_hash, keccak256_zero_hashes, Keccak256PairNode, Leaf)
    assert 'hasher' not in Pair.__dict__ and 'hasher' not in Leaf.__dict__

    h = Hasher.keccak256
    for root_node in (Keccak256RootNode, RootNode):
        with pytest.raises(TypeError, match=f'^{root_node.__name__} already has a hasher'):
            h.__init__('test', merkle_hash, zero_hashes, Pair, root_node)
        assert (h.name, h.merkle_hash, h.zero_hashes, h.pair_node, h.root_node) == \
            ('keccak256', keccak256_merkle_hash, keccak256_zero_hashes, Keccak256PairNode, Keccak256RootNode)
    assert 'hasher' not in Pair.__dict__

    def sha3_merkle_hash(left: Root, right: Root) -> Root:
        return Root(sha3_256(left + right).digest())

    test = Hasher('test', sha3_merkle_hash, [ZERO_ROOT, sha3_merkle_hash(ZERO_ROOT, ZERO_ROOT)], Pair, Leaf)
    assert Pair.hasher is test and Leaf.hasher is test
    a, b = Leaf(Root(b'\x01' * 32)), Leaf(Root(b'\x02' * 32))
    assert Pair(a, b).merkle_root() == sha3_merkle_hash(a.root, b.root)
