from typing import Literal, Union as PyUnion, NewType, Callable, List as PyList
from hashlib import new as _new, sha256, shake_256

# To override the endianness
ENDIANNESS: PyUnion[Literal['little'], Literal['big']] = 'little'

Root = NewType("Root", bytes)

MerkleFn = Callable[[Root, Root], Root]

ZERO_ROOT: Root = Root(b'\x00' * 32)


def sha256_hash(data: bytes) -> bytes:
    return sha256(data).digest()


def sha256_merkle_hash(left: Root, right: Root) -> Root:
    return Root(sha256(left + right).digest())


sha256_zero_hashes: PyList[Root] = [ZERO_ROOT]
for _ in range(255):
    sha256_zero_hashes.append(sha256_merkle_hash(sha256_zero_hashes[-1], sha256_zero_hashes[-1]))


# copied for each hash: faster on CPython than finding the function by its name
_KECCAK_256 = _new('keccak-256', usedforsecurity=False)  # needs OpenSSL 3.2 or newer


def keccak256_hash(data: bytes) -> bytes:
    h = _KECCAK_256.copy()
    h.update(data)
    return h.digest()


def keccak256_merkle_hash(left: Root, right: Root) -> Root:
    h = _KECCAK_256.copy()
    h.update(left + right)
    return Root(h.digest())


keccak256_zero_hashes: PyList[Root] = [ZERO_ROOT]
for _ in range(255):
    keccak256_zero_hashes.append(keccak256_merkle_hash(keccak256_zero_hashes[-1], keccak256_zero_hashes[-1]))


def shake256_320_hash(data: bytes) -> bytes:
    return shake_256(data).digest(40)


def shake256_320_merkle_hash(left: Root, right: Root) -> Root:
    return Root(shake_256(left + right).digest(40))


shake256_320_zero_hashes: PyList[Root] = [Root(b'\x00' * 40)]
for _ in range(255):
    shake256_320_zero_hashes.append(shake256_320_merkle_hash(shake256_320_zero_hashes[-1], shake256_320_zero_hashes[-1]))


# To override the hash function of `Hasher.default` on bytes
def hash_function(data: bytes) -> bytes:
    if len(data) != 64:
        raise ValueError(f"settings.hash_function hashes 64 bytes only, as a pair, not {len(data)}; "
                         "to hash other lengths, override it before remerkleable.tree is imported")
    return merkle_hash(Root(data[:32]), Root(data[32:]))


# To override the hash function of `Hasher.default` on pairs; then call `init_zero_hashes()` for its zero-hashes
merkle_hash = sha256_merkle_hash

# hashes of hashes of zeroes etc.
zero_hashes: PyList[Root] = [ZERO_ROOT]


def init_zero_hashes(n=255):
    global zero_hashes
    zero_hashes = [ZERO_ROOT]
    for i in range(n):
        zero_hashes.append(merkle_hash(zero_hashes[i], zero_hashes[i]))


init_zero_hashes()
