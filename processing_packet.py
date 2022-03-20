def serialize_processing_packet(energies, potential_source_indexes) -> bytes:
    energies_serialized = b''.join(
        int(max(0, energy) * 255).to_bytes(2, 'big', signed=True)
        for energy in energies
    )
    potential_source_indexes_serialized = len(potential_source_indexes).to_bytes(2, 'big', signed=False) + b''.join(
        index.to_bytes(2, 'big', signed=False)
        for index in potential_source_indexes
    )
    return energies_serialized + potential_source_indexes_serialized

def deserialize_processing_packet(packet: bytes, num_energies: int):
    energies_serialized = packet[:num_energies * 2]
    energies = [
        int.from_bytes(energies_serialized[i * 2:i * 2 + 2], 'big', signed=True)
        for i in range(num_energies)
    ]
    potential_source_indexes_serialized = packet[num_energies * 2:]
    potential_source_index_count = int.from_bytes(potential_source_indexes_serialized[:2], 'big', signed=False)
    potential_source_indexes = [
        int.from_bytes(potential_source_indexes_serialized[i * 2 + 2:i * 2 + 4], 'big', signed=False)
        for i in range(potential_source_index_count)
    ]
    return energies, potential_source_indexes
