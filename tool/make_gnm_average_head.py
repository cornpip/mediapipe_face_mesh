"""Writes lib/src/gnm/average_head_data.dart: the average head that is
built into the package.

The canonical face points come from src/mediapipe_face_geometry_data.h. The
head is the average head of Google's GNM v4 (Apache 2.0), moved into the
canonical face space and reduced to about 3700 points.

    python tool/make_gnm_average_head.py <gnm head .npz>

The .npz is the GNM HEAD rig as numpy arrays: template_vertex_positions
(meters, y up, face toward +z), triangles, vertex_groups,
vertex_group_names, triangle_uvs and, for the face to move, the
expression_basis of the
OpenXR variant (gnm_openxr_head.npz).
"""

import base64
import pathlib
import re
import struct
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
CELL_CM = 0.8  # Size of the grid cells the head's points are merged in.
NECK_BELOW_CHIN_CM = 5.0  # The head is cut this far below the chin.
SMALLEST_SHIFT_CM = 0.01  # An expression moving a point less is left out.


def canonical_points() -> np.ndarray:
    src = (ROOT / "src/mediapipe_face_geometry_data.h").read_text()
    a = src.index("kCanonicalFaceModel[kCanonicalFaceLandmarkCount] = {")
    b = src.index("};", a)
    number = r"([-\d.e]+)f?"
    rows = re.findall(
        r"\{\s*" + number + r",\s*" + number + r",\s*" + number + r"\s*\}",
        src[a:b],
    )
    points = np.array(rows, dtype=np.float64)
    assert points.shape == (468, 3), points.shape
    return points


def similarity(source: np.ndarray, target: np.ndarray):
    """Scale, rotation and shift that take source onto target (Umeyama)."""
    ms, mt = source.mean(0), target.mean(0)
    s, t = source - ms, target - mt
    u, d, vt = np.linalg.svd(t.T @ s / len(source))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    r = u @ sign @ vt
    scale = np.trace(np.diag(d) @ sign) / s.var(0).sum()
    return scale, r, mt - scale * r @ ms


def largest_component(count: int, triangles: np.ndarray) -> np.ndarray:
    parent = np.arange(count)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in triangles:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    roots = np.array([find(i) for i in range(count)])
    values, counts = np.unique(roots, return_counts=True)
    return roots == values[counts.argmax()]

# The head's parts, in the order of GnmHeadPart in lib/src/gnm/head_mesh.dart. The inside
# of the skin is what GNM's skin has that skin_exterior does not: the mouth
# behind the lips and the eye sockets.
PART_GROUPS = [
    "skin",
    None,
    "left_eye",
    "right_eye",
    "upper_teeth_and_gums",
    "lower_teeth_and_gums",
    "tongue",
]


def vertex_parts(rig) -> np.ndarray:
    names = [str(n) for n in rig["vertex_group_names"]]
    groups = rig["vertex_groups"] > 0.5
    parts = np.full(groups.shape[1], 255, dtype=np.uint8)
    for part, name in enumerate(PART_GROUPS):
        if name is not None:
            parts[groups[names.index(name)]] = part
    parts[(parts == 0) & ~groups[names.index("skin_exterior")]] = 1
    assert parts.max() < len(PART_GROUPS)
    return parts


def main() -> None:
    rig = np.load(sys.argv[1], allow_pickle=False)
    head = rig["template_vertex_positions"].astype(np.float64)
    triangles = rig["triangles"].astype(np.int64)
    canonical = canonical_points()

    # The skin only: no eyeballs, teeth or tongue.
    skin = largest_component(len(head), triangles)
    # Without the inside of the mouth and of the eye sockets, which a canvas
    # that sorts triangles by distance lets show through the face.
    parts = vertex_parts(rig)
    exterior = parts == 0
    assert np.array_equal(skin, parts < 2)

    # Both face +z with y up, so start from meters to centimeters with the
    # nose tips together, then let the nearest points pull it into place.
    front = np.where(skin & (np.abs(head[:, 0]) < 0.01))[0]
    nose = head[front[head[front, 2].argmax()]]
    scale, rotation, shift = 100.0, np.eye(3), canonical[1] - 100.0 * nose
    candidates = np.where(skin & (head[:, 2] > nose[2] - 0.11))[0]
    for _ in range(40):
        moved = scale * head[candidates] @ rotation.T + shift
        distance = np.linalg.norm(
            canonical[:, None, :] - moved[None, :, :], axis=2
        )
        nearest = candidates[distance.argmin(1)]
        scale, rotation, shift = similarity(head[nearest], canonical)
    moved = scale * head @ rotation.T + shift
    scale = float(scale)
    error = np.linalg.norm(canonical - moved[nearest], axis=1)
    print(
        f"scale {scale:.2f}, canonical points to head: mean "
        f"{error.mean():.2f} cm, max {error.max():.2f} cm"
    )

    # Merge the points of each grid cell that face the same way, so the two
    # sides of something thin, such as a lip and the inside of the mouth
    # behind it, stay apart. Keep the triangles that still have three
    # different corners.
    keep = (
        skin
        & exterior
        & (moved[:, 1] > canonical[152, 1] - NECK_BELOW_CHIN_CM)
    )
    facing = np.zeros_like(moved)
    skin_triangles = triangles[skin[triangles[:, 0]]]
    face = np.cross(
        moved[skin_triangles[:, 1]] - moved[skin_triangles[:, 0]],
        moved[skin_triangles[:, 2]] - moved[skin_triangles[:, 0]],
    )
    for corner in range(3):
        np.add.at(facing, skin_triangles[:, corner], face)
    cells = np.concatenate(
        [np.floor(moved / CELL_CM), facing > 0], axis=1
    ).astype(np.int64)
    _, cell_of = np.unique(cells[keep], axis=0, return_inverse=True)
    index = np.full(len(head), -1)
    index[keep] = cell_of
    count = cell_of.max() + 1
    points = np.zeros((count, 3))
    np.add.at(points, cell_of, moved[keep])
    points /= np.bincount(cell_of, minlength=count)[:, None]
    merged = index[triangles]
    source = np.arange(len(triangles))
    whole = (merged >= 0).all(1)
    merged, source = merged[whole], source[whole]
    apart = (
        (merged[:, 0] != merged[:, 1])
        & (merged[:, 1] != merged[:, 2])
        & (merged[:, 0] != merged[:, 2])
    )
    merged, source = merged[apart], source[apart]
    _, first = np.unique(np.sort(merged, axis=1), axis=0, return_index=True)
    merged, source = merged[np.sort(first)], source[np.sort(first)]
    # Each triangle keeps the texture coordinates of the one it came from.
    uvs = rig["triangle_uvs"].astype(np.float64)[source]
    assert 0 <= uvs.min() <= uvs.max() <= 1
    uvs_encoded = base64.b64encode(
        np.round(uvs * 65535).astype("<u2").tobytes()
    ).decode("ascii")
    print(f"head: {count} points, {len(merged)} triangles")
    assert count < 65536

    # How each of GNM's OpenXR expressions moves the merged points: per
    # expression a count, then a point and its shift in steps of the
    # expression's scale for every point that moves.
    basis = rig["expression_basis"].astype(np.float64)
    assert len(basis) == 68, len(basis)
    sizes = np.bincount(cell_of, minlength=count)[:, None]
    scales, packed = [], bytearray()
    for delta in basis:
        shift_cm = np.zeros((count, 3))
        np.add.at(shift_cm, cell_of, (scale * delta @ rotation.T)[keep])
        shift_cm /= sizes
        step = max(np.abs(shift_cm).max() / 127, 1e-9)
        steps = np.round(shift_cm / step).astype(np.int8)
        moving = np.flatnonzero(
            np.abs(shift_cm).max(axis=1) > SMALLEST_SHIFT_CM
        )
        scales.append(step)
        packed += struct.pack("<H", len(moving))
        for point in moving:
            packed += struct.pack("<H3b", point, *steps[point])
    encoded = base64.b64encode(bytes(packed)).decode("ascii")
    print(f"expressions: {len(packed)} bytes")

    # The parts other than the outer skin are kept whole. A triangle of the
    # skin is inside when any of its corners is.
    triangle_part = parts[triangles].max(axis=1)
    all_uvs = rig["triangle_uvs"].astype(np.float64)
    part_data = [""]
    for part in range(1, len(PART_GROUPS)):
        chosen = np.flatnonzero(triangle_part == part)
        used, local = np.unique(triangles[chosen], return_inverse=True)
        assert len(used) < 65536 and len(chosen) < 65536
        blob = bytearray(struct.pack("<2H", len(used), len(chosen)))
        blob += np.round(moved[used] * 100).astype("<i2").tobytes()
        blob += local.reshape(-1, 3).astype("<u2").tobytes()
        blob += np.round(all_uvs[chosen] * 65535).astype("<u2").tobytes()
        for delta in basis:
            shift_cm = scale * delta[used] @ rotation.T
            step = max(np.abs(shift_cm).max() / 127, 1e-9)
            steps = np.round(shift_cm / step).astype(np.int8)
            moving = np.flatnonzero(
                np.abs(shift_cm).max(axis=1) > SMALLEST_SHIFT_CM
            )
            blob += struct.pack("<fH", step, len(moving))
            for point in moving:
                blob += struct.pack("<H3b", point, *steps[point])
        part_data.append(base64.b64encode(bytes(blob)).decode("ascii"))
        print(
            f"part {part}: {len(used)} points, {len(chosen)} triangles, "
            f"{len(blob)} bytes"
        )

    def ints(values: np.ndarray, per_line: int) -> str:
        flat = [str(int(v)) for v in values.reshape(-1)]
        return "\n".join(
            "  " + ", ".join(flat[i : i + per_line]) + ","
            for i in range(0, len(flat), per_line)
        )

    out = f"""// GENERATED by tool/make_gnm_average_head.py. Do not edit.

/// An average head's points as x, y, z in hundredths of a centimeter, in
/// canonical face space. Derived from the average head of GNM v4.
const List<int> averageHeadPointsCentiCm = <int>[
{ints(np.round(points * 100), 12)}
];

/// The average head's triangles, three indices into its points each,
/// counter-clockwise seen from outside.
const List<int> averageHeadTriangles = <int>[
{ints(merged, 15)}
];

/// The average head's texture coordinates in GNM's layout, in base64: u and
/// v of the three corners of each triangle as uint16 times 65535.
/// Little-endian.
const String averageHeadTriangleUvs =
    '{uvs_encoded}';

/// What one step of [averageHeadExpressions] is for each of GNM's 68 OpenXR
/// expressions, in centimeters.
const List<double> averageHeadExpressionSteps = <double>[
  {", ".join(repr(float(v)) for v in scales)},
];

/// How each expression moves the average head, in base64: per expression a
/// uint16 count, then for each point that moves its uint16 index and an
/// int8 shift in x, y and z, in steps. Little-endian.
const String averageHeadExpressions =
    '{encoded}';

/// The average head's parts other than its outer skin, whole, one base64
/// string for each in the order of GnmHeadPart, the first empty. Little-endian:
/// uint16 points P and triangles T, int16 x, y, z per point in hundredths
/// of a centimeter, uint16 three points per triangle, uint16 u, v times
/// 65535 per triangle corner, then for each of the 68 expressions a float32
/// step in centimeters, a uint16 count and, for each point that moves, its
/// uint16 index and an int8 shift in x, y and z, in steps.
const List<String> averageHeadParts = <String>[
  {", ".join(repr(part) for part in part_data)},
];

/// Takes a point of GNM's head space, in meters, into canonical face space,
/// in centimeters: `scale * rotation * p + shift`, the rotation row-major.
const double gnmToCanonicalScale = {scale!r};

/// The rotation of [gnmToCanonicalScale]'s transform.
const List<double> gnmToCanonicalRotation = <double>[
  {", ".join(repr(float(v)) for v in rotation.reshape(-1))},
];

/// The shift of [gnmToCanonicalScale]'s transform.
const List<double> gnmToCanonicalShift = <double>[
  {", ".join(repr(float(v)) for v in shift)},
];
"""
    target = ROOT / "lib/src/gnm/average_head_data.dart"
    target.write_text(out, encoding="utf-8", newline="\n")
    print(f"{target}: {target.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
