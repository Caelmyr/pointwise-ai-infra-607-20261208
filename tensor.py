"""Associate values in a reply with the reference tensor's coordinates."""

from math import prod

from repair import Repair, result


def leaves(value):
    if type(value) is list:
        for child in value:
            yield from leaves(child)
    elif type(value) is int:
        yield value
    else:
        raise ValueError('expected an integer or array')


def receipt(value, reference):
    if value is None:
        return result('invalid')
    repair = Repair(reference)
    capacity = prod(reference.shape)
    count = 0
    try:
        for item in leaves(value):
            if count < capacity:
                repair.take(item)
            count += 1
    except (ValueError, RecursionError):
        return result('invalid')
    if count != capacity:
        return result('shape')
    return repair.finish()
