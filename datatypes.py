def to_int16(bytes_):
    return int.from_bytes(bytes_, 'big', signed=True)


def to_int32(bytes_):
    return int.from_bytes(bytes_, 'big', signed=True)


def to_uint16(bytes_):
    return int.from_bytes(bytes_, 'big', signed=False)


def to_uint32(bytes_):
    return int.from_bytes(bytes_, 'big', signed=False)


def from_int16(i):
    return i.to_bytes(2, 'big', signed=True)


def from_int32(i):
    return i.to_bytes(4, 'big', signed=True)


def from_uint16(i):
    return i.to_bytes(2, 'big', signed=False)


def from_uint32(i):
    return i.to_bytes(4, 'big', signed=False)
