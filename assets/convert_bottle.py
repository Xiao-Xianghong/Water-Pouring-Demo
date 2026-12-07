"""Convert the open bottle from RoboTwin 114_bottle/visual/base2.glb to metre-scale USD."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

PARTS = {1: "Body", 2: "Label", 4: "Lip"}
SCALE = 0.112


def vector_values(points):
    return ", ".join("(" + ", ".join(f"{v:.7g}" for v in row) + ")" for row in points)


def convert(source, output):
    scene = trimesh.load(source, force="scene")
    with output.open("w") as usd:
        usd.write('#usda 1.0\n(\n    defaultPrim = "BottleVisual"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n')
        usd.write('def Xform "BottleVisual"\n{\n')
        for node in scene.graph.nodes_geometry:
            transform, key = scene.graph[node]
            suffix = key.rsplit("_", 1)[-1]
            if not suffix.isdigit() or int(suffix) not in PARTS:
                continue  # Omit the cap, tamper ring and sealing disk.
            name = PARTS[int(suffix)]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(transform)
            points = mesh.vertices[:, [0, 2, 1]] * [SCALE, -SCALE, SCALE]
            normals = mesh.vertex_normals[:, [0, 2, 1]] * [1, -1, 1]
            faces = mesh.faces
            if name == "Lip":
                # The lower section overlaps the neck already included in Body.
                faces = faces[points[faces, 2].mean(axis=1) >= 1.750 * SCALE]
            counts = ", ".join(["3"] * len(faces))
            indices = ", ".join(map(str, faces.ravel()))
            extent = np.asarray([points.min(axis=0), points.max(axis=0)])
            usd.write(f'    def Mesh "{name}"\n    {{\n')
            usd.write(f"        point3f[] points = [{vector_values(points)}]\n")
            usd.write(f"        int[] faceVertexCounts = [{counts}]\n")
            usd.write(f"        int[] faceVertexIndices = [{indices}]\n")
            usd.write(f'        normal3f[] normals = [{vector_values(normals)}] (\n'
                      '            interpolation = "vertex"\n        )\n')
            usd.write(f"        float3[] extent = [{vector_values(extent)}]\n")
            usd.write('        uniform token subdivisionScheme = "none"\n'
                      '        uniform bool doubleSided = 1\n    }\n')
        usd.write("}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
