"""Structural dot-bracket parsing utilities."""


def parse_pairs(structure: str) -> set[tuple[int, int]]:
    """Parse ordinary dot-bracket notation into zero-based (i, j) pair tuples."""
    if not isinstance(structure, str):
        raise ValueError("structure must be a string")
    stack: list[int] = []
    pairs: set[tuple[int, int]] = set()
    for i, c in enumerate(structure):
        if c == "(":
            stack.append(i)
        elif c == ")":
            if not stack:
                raise ValueError("unmatched closing bracket")
            pairs.add((stack.pop(), i))
        elif c != ".":
            raise ValueError("unsupported structure symbol")
    if stack:
        raise ValueError("unmatched opening bracket")
    return pairs
