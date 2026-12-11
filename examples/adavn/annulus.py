"""Generate a straight, faceted tapered annulus in deal.II's UCD format."""

from bisect import bisect_right
from math import cos, isfinite, pi, sin


def write_annulus(path, axial_positions_m, reference_radii_m, wall_thickness_mm,
                  radial_cells, circumferential_cells, axial_cells):
    """Write hexes in mm with boundary IDs 1 (inner), 2 (outer), 3 (ends)."""
    positions = tuple(axial_positions_m)
    radii = tuple(reference_radii_m)
    if (len(positions) < 2 or len(positions) != len(radii)
            or positions[0] != 0 or not all(map(isfinite, positions))
            or any(a >= b for a, b in zip(positions, positions[1:]))
            or any(not isfinite(radius) or radius <= 0 for radius in radii)):
        raise ValueError("Expected positive reference radii on an increasing grid starting at zero")
    if (not isfinite(wall_thickness_mm) or wall_thickness_mm <= 0
            or radial_cells < 1 or circumferential_cells < 3 or axial_cells < 1):
        raise ValueError("Expected positive thickness and cell counts, with at least 3 angles")

    angles = [2 * pi * j / circumferential_cells for j in range(circumferential_cells)]
    first = [(cos(angle), sin(angle)) for angle in angles]

    def node(i, j, k):
        return 1 + ((k * (radial_cells + 1) + i) * circumferential_cells
                    + j % circumferential_cells)

    def ring_radius(z):
        upper = min(bisect_right(positions, z), len(positions) - 1)
        lower = upper - 1
        weight = (z - positions[lower]) / (positions[upper] - positions[lower])
        return 1000 * ((1 - weight) * radii[lower] + weight * radii[upper])

    points = (radial_cells + 1) * circumferential_cells * (axial_cells + 1)
    hexes = radial_cells * circumferential_cells * axial_cells
    quads = 2 * circumferential_cells * (radial_cells + axial_cells)

    with open(path, "w", encoding="ascii") as mesh:
        mesh.write(f"{points} {hexes + quads} 0 0 0\n")
        for k in range(axial_cells + 1):
            z = positions[-1] * k / axial_cells
            inner = ring_radius(z)
            for i in range(radial_cells + 1):
                r = inner + wall_thickness_mm * i / radial_cells
                for j, (x, y) in enumerate(first):
                    mesh.write(f"{node(i, j, k)} {r*x:.16g} {r*y:.16g} {1000*z:.16g}\n")

        index = 0

        def element(boundary_id, kind, vertices):
            nonlocal index
            index += 1
            mesh.write(f"{index} {boundary_id} {kind} {' '.join(map(str, vertices))}\n")

        def section(i, j, k):
            return (node(i, j, k), node(i+1, j, k),
                    node(i+1, j+1, k), node(i, j+1, k))

        # The local coordinates are outward, counterclockwise and axial.
        # The trilinear Jacobian has positive sign since its factors are
        # axial spacing, radial thickness, local radius and sin(angle spacing).
        for k in range(axial_cells):
            for i in range(radial_cells):
                for j in range(circumferential_cells):
                    element(0, "hex", section(i, j, k) + section(i, j, k+1))
            for j in range(circumferential_cells):
                for i, boundary_id in ((0, 1), (radial_cells, 2)):
                    element(boundary_id, "quad",
                            (node(i, j, k), node(i, j+1, k),
                             node(i, j+1, k+1), node(i, j, k+1)))
        for k in (0, axial_cells):
            for i in range(radial_cells):
                for j in range(circumferential_cells):
                    element(3, "quad", section(i, j, k))
