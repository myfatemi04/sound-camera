def _distance(a, b):
    return sum((a1 - b1) ** 2 for (a1, b1) in zip(a, b)) ** 0.5


def get_non_maximum_suppression_indexes(locations, energies, deduplication_radius, min_energy_to_be_considered):
    """
    Suppresses indicators with values greater than itself within a certain radius.

    Returns the indexes of locations that are not suppressed.
    """

    unsuppressed_indexes = []

    if len(locations) != len(energies):
        raise ValueError(f"{len(locations)=} != {len(energies)=}")

    for index in range(len(locations)):
        if energies[index] < min_energy_to_be_considered:
            continue

        location = locations[index]
        energy = energies[index]

        for other_index in range(len(locations)):
            if index == other_index:
                continue

            other_location = locations[other_index]
            other_energy = energies[other_index]

            if _distance(location, other_location) <= deduplication_radius:
                if other_energy > energy or (other_energy == energy and other_index > index):
                    break
        else:
            # Runs if the loop was not broken out of
            unsuppressed_indexes.append(index)

    return unsuppressed_indexes
