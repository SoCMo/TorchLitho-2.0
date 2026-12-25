"""Shared monotonic task cursor. IDs are round * 8 + zero-based case."""


def claim(cursor, rounds, batch):
    if batch <= 0 or rounds <= 0:
        raise ValueError("Expected positive batch and rounds")
    with cursor.get_lock():
        start = cursor.value
        if start >= rounds * 8:
            return None
        size = min(batch, 8 - start % 8)
        cursor.value += size
        return start, size


def dispatch(cases, rounds, batch, cursor=None):
    if cursor is None:
        for r in range(rounds):
            for offset in range(0, len(cases), batch):
                ids = [8*r + c-1 for c in cases[offset:offset+batch]]
                yield offset, ids
    else:
        if cases != list(range(1, 9)):
            raise ValueError("Dynamic workers need the complete input set")
        while True:
            task = claim(cursor, rounds, batch)
            if task is None:
                return
            start, size = task
            yield start % 8, list(range(start, start+size))


def audit(counts, rounds):
    totals = [sum(row) for row in counts]
    if not counts or any(len(row) != rounds*8 for row in counts):
        raise ValueError("Invalid completion table")
    for task, completed in enumerate(zip(*counts)):
        if sum(completed) != 1:
            raise RuntimeError(f"Task {task} completed {sum(completed)} times")
    return totals
