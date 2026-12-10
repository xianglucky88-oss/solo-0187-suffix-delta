"""Packed wavelet matrix for rank and access over the Burrows–Wheeler column."""
from dataclasses import dataclass
from itertools import accumulate

WORD = 64


@dataclass(frozen=True)
class BitRank:
    words: tuple
    prefixes: tuple

    @classmethod
    def from_bits(cls, bits):
        words = [0] * ((len(bits) + WORD - 1) // WORD)
        for index, bit in enumerate(bits):
            words[index // WORD] |= bit << (index % WORD)
        return cls(tuple(words), tuple(accumulate(map(int.bit_count, words), initial=0)))

    def ones(self, end):
        block, offset = divmod(end, WORD)
        return self.prefixes[block] + ((self.words[block] & ((1 << offset) - 1)).bit_count() if offset else 0)

    def at(self, index):
        return (self.words[index // WORD] >> (index % WORD)) & 1


@dataclass(frozen=True)
class Wavelet:
    levels: tuple

    @classmethod
    def build(cls, symbols):
        levels = []
        for shift in reversed(range(max(symbols).bit_length())):
            zero, one, bits = [], [], []
            for symbol in symbols:
                bit = symbol >> shift & 1
                bits.append(bit)
                (one if bit else zero).append(symbol)
            levels.append((shift, len(zero), BitRank.from_bits(bits)))
            symbols = zero + one
        return cls(tuple(levels))

    def rank(self, symbol, end):
        start = 0
        for shift, zeros, bits in self.levels:
            left, right = bits.ones(start), bits.ones(end)
            if symbol >> shift & 1:
                start, end = zeros + left, zeros + right
            else:
                start, end = start - left, end - right
        return end - start

    def at(self, index):
        symbol = 0
        for shift, zeros, bits in self.levels:
            bit = bits.at(index)
            before = bits.ones(index)
            if bit:
                symbol |= 1 << shift
                index = zeros + before
            else:
                index -= before
        return symbol
