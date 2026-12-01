"""Minimal reproduction: TensorRT-Edge-LLM 0.10.0 BPE left-neighbour update with merge priorities.

A line-for-line Python port of the merge loop in `TokenEncoder::bytePairEncode`
(`cpp/tokenizer/tokenEncoder.cpp`), run on a four-character toy piece. With merge priorities
(SentencePiece / Hugging Face style, keyed by the split `left + "\\0" + right`), the released update
of the left neighbour asks for the wrong pair, so a valid merge is never found. Standard library
only:

    python docs/upstream/bpe_merge_priority_repro.py
"""

from __future__ import annotations

MAX_RANK = 2**31 - 1

# Toy vocabulary: merge priority 0 is "b" + "c", priority 1 is "a" + "bc". The piece "abcd" is not
# itself a token, so the merge loop runs; reference BPE gives "abc" + "d".
MERGES = {("b", "c"): 0, ("a", "bc"): 1}
VOCAB = {"a", "b", "c", "d", "bc", "abc"}


def encode(piece: str, fixed: bool) -> list[str]:
    """Port of the 0.10.0 loop (`fixed=False`) or the patched one (`fixed=True`)."""

    def priority(left: str, right: str) -> int:  # getPairPriority with merge priorities
        return MERGES.get((left, right), MAX_RANK)

    if piece in VOCAB:  # a piece that is already a token is returned as is
        return [piece]
    # parts: (start, rank of the pair starting here), plus two sentinels, as in the C++ code
    parts = [(i, priority(piece[i], piece[i + 1])) for i in range(len(piece) - 1)]
    parts += [(len(piece) - 1, MAX_RANK), (len(piece), MAX_RANK)]

    def merged_rank(i: int) -> int:  # getMergedRank: (parts[i..i+2] merged, parts[i+2..i+3])
        if i + 3 >= len(parts):
            return MAX_RANK
        s = [p[0] for p in parts]
        return priority(piece[s[i] : s[i + 2]], piece[s[i + 2] : s[i + 3]])

    while True:
        i, rank = min(enumerate(p[1] for p in parts[:-1]), key=lambda x: x[1])
        if rank == MAX_RANK:
            break
        s = [p[0] for p in parts]
        if i > 0:
            if fixed:  # the left neighbour's new pair is (parts[i-1], merged parts[i..i+2])
                left_rank = priority(piece[s[i - 1] : s[i]], piece[s[i] : s[i + 2]])
            else:  # 0.10.0: getMergedRank(i - 1) keys (parts[i-1..i+1], parts[i+1..i+2])
                left_rank = merged_rank(i - 1)
            parts[i - 1] = (parts[i - 1][0], left_rank)
        parts[i] = (parts[i][0], merged_rank(i))
        del parts[i + 1]
    starts = [p[0] for p in parts]
    return [piece[a:b] for a, b in zip(starts[:-1], starts[1:])]


def main() -> None:
    released, patched = encode("abcd", fixed=False), encode("abcd", fixed=True)
    print(f"0.10.0 : {released}")  # ['a', 'bc', 'd']: the (a, bc) merge is never looked up
    print(f"patched: {patched}")  # ['abc', 'd']: matches reference BPE
    assert released == ["a", "bc", "d"] and patched == ["abc", "d"]


if __name__ == "__main__":
    main()
