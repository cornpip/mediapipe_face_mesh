"""Writes the GNM fit data that lib/gnm_head.dart downloads, and
lib/src/gnm/expression_map.dart.

The data is the parts of Google's GNM v4 head model (Apache 2.0) that
fitting a head, drawing it, texturing it and moving its face need, in one
file of about 22 MB. It is not in git: it is hosted apart from the package, and
lib/src/gnm/gnm_files.dart pins its size and hash.

    python tool/make_gnm_head_data.py <gnm_head.npz> <gnm_openxr_head.npz>
        <landmark metadata.json> <blendshape mapping.json> <output .bin>

The two .npz files and the metadata are GNM's own, from
https://huggingface.co/google/gnm-v4. The mapping says which of the 52
blendshapes drive each of GNM's 68 OpenXR expressions: "targets" maps an
expression's name to its blendshapes (ARKit spelling, _L and _R for the
sides) and their weights.

Little-endian layout:

    "GNMF", version 5                        4 bytes, int32
    N, I, E, V, J, T                         int32 each
    landmark[N]         int32   which of the 729 landmarks the fit uses
    landmarkVertex[N]   int32   its head vertex
    template[N][3]      float32 the average head at those vertices
    identity[I][N][3]   float32 how each identity number moves them
    expression[E][N][3] float32 how each expression number moves them
    vertices[V][3]      float32 the whole average head
    joints[J][3]        float32 neck, head, left eye, right eye
    jointIdentity[I][J][3] float32
    identityScale[I]    float32
    identityAll[I][V][3] int8   times identityScale, the whole head
    triangles[T][3]     uint16  the head's surface, to draw it
    X                   int32   the OpenXR expressions, 68
    openXrScale[X]      float32
    openXrAll[X][V][3]  int8    times openXrScale, the whole head
    triangleUvs[T][3][2] uint16 u, v of each triangle's corners, times 65535
    vertexPart[V]       uint8   which part of the head each vertex is

The fit treats the head as rigid, so it keeps only landmarks bound to the
head joint: not the neck's, and not the eyes', which turn with the gaze.
"""

import json
import pathlib
import struct
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
# ARKit blendshapes that MediaPipe's model does not give.
NOT_IN_MEDIAPIPE = {"tongueOut"}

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
    head_path, openxr_path, metadata_path, mapping_path, output = sys.argv[1:6]
    head = np.load(head_path, allow_pickle=False)
    openxr = np.load(openxr_path, allow_pickle=False)
    metadata = json.loads(pathlib.Path(metadata_path).read_text("utf-8"))
    mapping = json.loads(pathlib.Path(mapping_path).read_text("utf-8"))

    vertices = np.asarray(
        metadata["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"],
        dtype=np.int32,
    )
    joint_names = [str(name) for name in head["joint_names"]]
    assert joint_names == ["neck", "head", "left_eye", "right_eye"]
    weights = head["skinning_weights"][joint_names.index("head")]
    landmark = np.flatnonzero(weights[vertices] > 0.99).astype(np.int32)
    at = vertices[landmark]

    identity = head["vertex_identity_basis"].astype(np.float32)
    expression = head["expression_basis"].astype(np.float32)
    template = head["template_vertex_positions"].astype(np.float32)
    joints = head["template_joint_positions"].astype(np.float32)
    joint_identity = head["joint_identity_basis"].astype(np.float32)
    triangles = head["triangles"].astype(np.uint16)
    assert len(template) <= 65535
    assert np.array_equal(
        template, openxr["template_vertex_positions"].astype(np.float32)
    )

    def packed(basis: np.ndarray):
        scale = np.abs(basis).reshape(len(basis), -1).max(axis=1) / 127
        return scale.astype(np.float32), np.round(
            basis / scale[:, None, None]
        ).astype(np.int8)

    scale, identity_all = packed(identity)
    openxr_basis = openxr["expression_basis"].astype(np.float32)
    openxr_scale, openxr_all = packed(openxr_basis)
    uvs = head["triangle_uvs"].astype(np.float64)
    assert uvs.shape == (len(triangles), 3, 2) and 0 <= uvs.min() <= uvs.max() <= 1
    uvs = np.round(uvs * 65535).astype(np.uint16)

    with open(output, "wb") as out:
        out.write(b"GNMF")
        out.write(
            struct.pack(
                "<7i",
                5,
                len(landmark),
                len(identity),
                len(expression),
                len(template),
                len(joints),
                len(triangles),
            )
        )
        for array in (
            landmark,
            at.astype(np.int32),
            template[at],
            identity[:, at],
            expression[:, at],
            template,
            joints,
            joint_identity,
            scale,
            identity_all,
            triangles,
            np.array([len(openxr_basis)], dtype=np.int32),
            openxr_scale,
            openxr_all,
            uvs,
            vertex_parts(openxr),
        ):
            out.write(
                np.ascontiguousarray(array)
                .astype(array.dtype.newbyteorder("<"), copy=False)
                .tobytes()
            )
    size = pathlib.Path(output).stat().st_size
    print(f"{output}: {size} bytes")

    # Which blendshapes drive each expression, in the file's order.
    names = [str(name) for name in openxr["expression_names"]]
    quoted = ", ".join(f"'{name}'" for name in names)
    targets = mapping["targets"]
    unknown = set(targets) - set(names)
    assert not unknown, unknown

    def dart_name(source: str) -> str:
        return source.replace("_L", "Left").replace("_R", "Right")

    rows = []
    for name in names:
        sources = ", ".join(
            f"(FaceBlendshape.{dart_name(source)}, {float(weight)!r})"
            for source, weight in targets.get(name, {}).items()
            if source not in NOT_IN_MEDIAPIPE
        )
        rows.append(f"  // {name}\n  <(FaceBlendshape, double)>[{sources}],")
    dart = f"""// GENERATED by tool/make_gnm_head_data.py. Do not edit.

import 'package:meta/meta.dart';

import '../../mediapipe_face_mesh.dart';

/// The names of GNM's {len(names)} OpenXR expressions, in the order of the
/// fit data.
@experimental
const List<String> gnmExpressionNames = <String>[{quoted}];

/// The vertex of the head that each of GNM's {len(vertices)} landmarks is, in the
/// order `GnmLandmarker` gives them.
@experimental
const List<int> gnmLandmarkVertices = <int>[{', '.join(str(int(v)) for v in vertices)}];

/// The blendshapes that drive each of GNM's {len(names)} OpenXR expressions,
/// with their weights, in the order of the fit data. An expression is the
/// sum of its blendshapes times their weights, kept within 0 to 1.
@experimental
const List<List<(FaceBlendshape, double)>> gnmExpressionSources =
    <List<(FaceBlendshape, double)>>[
{chr(10).join(rows)}
];
"""
    path = ROOT / "lib/src/gnm/expression_map.dart"
    path.write_text(dart, encoding="utf-8", newline="\n")
    print(path)


if __name__ == "__main__":
    main()
