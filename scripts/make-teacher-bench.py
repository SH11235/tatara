"""Generate shuffled PSV layouts to stress feature extraction, not for training."""
import random
import sys


def record(rng):
    # Low bits and lengths from the board Huffman codes, before color and promotion.
    pieces = ([(1, 2)] * 18 + [(3, 4), (11, 4), (7, 4), (15, 5)] * 4
              + [(31, 6), (63, 6)] * 2)
    rng.shuffle(pieces)
    hands = pieces[:rng.randrange(12)]
    board = pieces[len(hands):] + [(0, 1)] * (41 + len(hands))
    rng.shuffle(board)
    black, white = rng.sample(range(81), 2)
    bits = rng.randrange(2) + (black << 1) + (white << 8)
    cursor = 15
    for hand, group in enumerate((board, hands)):
        for value, length in group:
            if value:
                if length != 5:  # Gold has no promotion bit.
                    value |= (not hand and rng.randrange(7) == 0) << length
                    length += 1
                value |= rng.randrange(2) << length
                length += 1
            # A hand code omits the first bit.
            bits |= (value >> hand) << cursor
            cursor += length - hand
    assert cursor == 256
    return bits.to_bytes(40, "little")


if __name__ == "__main__":
    random_source = random.Random(42)
    with open(sys.argv[1], "xb") as output:
        for _ in range(32768):
            output.write(record(random_source))
