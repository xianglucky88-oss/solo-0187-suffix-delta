"""Build suffix order by doubling equivalence classes on a sentinel-terminated text."""
def stable_classes(positions, classes, count):
    ends = [0] * count
    for position in positions:
        ends[classes[position]] += 1
    for index in range(1, count):
        ends[index] += ends[index - 1]
    ordered = [0] * len(positions)
    for position in reversed(positions):
        group = classes[position]
        ends[group] -= 1
        ordered[ends[group]] = position
    return ordered


def suffix_order(text):
    size = len(text)
    order = sorted(range(size), key=text.__getitem__)
    classes = list(text)
    groups = max(text) + 1
    width = 1
    while width < size and groups < size:
        shifted = [(position - width) % size for position in order]
        order = stable_classes(shifted, classes, groups)
        refined = [0] * size
        groups = 1
        previous = None
        for position in order:
            key = classes[position], classes[(position + width) % size]
            if previous is not None and key != previous:
                groups += 1
            refined[position] = groups - 1
            previous = key
        classes = refined
        width *= 2
    return order
