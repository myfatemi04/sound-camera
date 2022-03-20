from datatypes import from_int16, from_uint16, to_int16, to_uint16


def serialize_processing_packet(energies, potential_source_indexes) -> bytes:
    energies_serialized = b''.join(
        from_int16(int(max(0, energy) * 255))
        for energy in energies
    )
    potential_source_indexes_serialized = from_uint16(len(potential_source_indexes)) + b''.join(
        from_uint16(index) for index in potential_source_indexes
    )
    return energies_serialized + potential_source_indexes_serialized


def deserialize_processing_packet(packet: bytes, num_energies: int):
    energies_serialized = packet[:num_energies * 2]
    energies = [
        to_int16(energies_serialized[i * 2:i * 2 + 2])
        for i in range(num_energies)
    ]
    potential_source_indexes_serialized = packet[num_energies * 2:]
    potential_source_index_count = to_uint16(
        potential_source_indexes_serialized[:2])
    potential_source_indexes = [
        to_uint16(potential_source_indexes_serialized[i * 2 + 2:i * 2 + 4])
        for i in range(potential_source_index_count)
    ]
    return energies, potential_source_indexes
