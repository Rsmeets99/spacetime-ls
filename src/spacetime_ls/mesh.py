"""Deterministic fitted affine tetrahedra, P1 constraints and topology audits."""

from itertools import combinations, permutations, product
import hashlib
from math import ceil

import ngsolve as ng
import numpy as np
from netgen.meshing import Mesh, MeshPoint, Pnt, Element3D, Element2D, FaceDescriptor


def planes(problem):
    return {"x0": (0, 0), "x1": (0, 1), "y0": (1, 0), "y1": (1, 1),
            "initial": (2, 0), "terminal": (2, problem.final_time)}


def material_axes(problem):
    xs = problem.x_interfaces
    return (0., *xs, 1.), (0., *problem.y_interfaces, 1.)


def spatial_grid(problem, maxh):
    if not problem.x_interfaces and not problem.y_interfaces:
        return np.linspace(0, 1, 2*ceil(1/(2*maxh))+1), np.linspace(0, 1, ceil(1/maxh)+1)
    return tuple(np.concatenate(([0.], *(np.linspace(a, b, ceil((b-a)/maxh)+1)[1:]
                   for a, b in zip(bounds, bounds[1:])))) for bounds in material_axes(problem))


def material_names(problem):
    xb, yb = material_axes(problem)
    if problem.x_interfaces or problem.y_interfaces:
        return tuple(f"x{i}_y{j}" for i in range(len(xb)-1) for j in range(len(yb)-1))
    return ("domain",)


def grid_shape(problem, maxh):
    return (*[len(axis)-1 for axis in spatial_grid(problem,maxh)], ceil(problem.final_time/maxh))


def interface_planes(problem):
    if not problem.x_interfaces and not problem.y_interfaces:
        return {}
    return {**{f"interface_x{i}": (0, x) for i, x in enumerate(problem.x_interfaces)},
            **{f"interface_y{i}": (1, y) for i, y in enumerate(problem.y_interfaces)}}


def make_mesh(problem, maxh=0.25):
    """Conforming Kuhn tetrahedra; material planes are fitted exactly."""
    nx,ny,nt=grid_shape(problem,maxh)
    times=np.linspace(0,problem.final_time,nt+1)
    axes=(*spatial_grid(problem,maxh),times)
    xb, yb = material_axes(problem)
    mesh = Mesh(dim=3)
    coords = np.array(list(product(*axes)))
    ids = [mesh.Add(MeshPoint(Pnt(*p))) for p in coords]
    grid = np.arange(len(ids)).reshape(nx+1, ny+1, len(times))
    faces = {}
    for origin in product(range(nx), range(ny), range(nt)):
        center = [(axes[d][origin[d]]+axes[d][origin[d]+1])/2 for d in range(2)]
        material = 1+np.searchsorted(xb[1:-1], center[0])*(len(yb)-1)+np.searchsorted(yb[1:-1], center[1])
        material = int(material)
        for order in permutations(range(3)):
            node = np.array(origin)
            tet = [int(grid[tuple(node)])]
            for axis in order:
                node[axis] += 1
                tet.append(int(grid[tuple(node)]))
            # Netgen's tetrahedron orientation is negative in Cartesian coordinates.
            if np.linalg.det(coords[tet[1:]] - coords[tet[0]]) > 0:
                tet[1], tet[2] = tet[2], tet[1]
            mesh.Add(Element3D(material, [ids[i] for i in tet]))
            for face in combinations(tet, 3):
                faces.setdefault(tuple(sorted(face)), []).append((material, coords[tet].mean(axis=0)))
    for i, name in enumerate(material_names(problem), 1):
        mesh.SetMaterial(i, name)
    descriptors = {}
    for face, owners in faces.items():
        xyz = coords[list(face)]
        if len(owners) == 2:
            if owners[0][0] == owners[1][0]:
                continue
            name = next(name for name, (axis, side) in interface_planes(problem).items()
                        if np.allclose(xyz[:, axis], side, rtol=0, atol=1e-12))
            inside, outside = sorted(owner[0] for owner in owners)
        else:
            name = next(name for name, (axis, side) in planes(problem).items()
                        if np.allclose(xyz[:, axis], side, rtol=0, atol=1e-12))
            inside, outside = owners[0][0], 0
        key = name, inside, outside
        if key not in descriptors:
            index = len(descriptors)+1
            descriptor = FaceDescriptor(surfnr=index, domin=inside, domout=outside, bc=index)
            descriptor.bcname = name
            descriptors[key] = mesh.Add(descriptor)
            mesh.SetBCName(index-1, name)
        oriented = list(face)
        center = next(center for mat, center in owners if mat == inside)
        if np.dot(np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0]), xyz.mean(axis=0)-center) < 0:
            oriented[1], oriented[2] = oriented[2], oriented[1]
        mesh.Add(Element2D(descriptors[key], [ids[i] for i in oriented]))
    mesh.Compress()
    return ng.Mesh(mesh)


def spaces(mesh):
    # One vector proxy makes symbolic assembly cheaper; component ordering is unchanged.
    return ng.VectorH1(mesh, order=1, dirichletx="x0", dirichletz="y0|y1")


def geometry(mesh):
    points = mesh.ngmesh.Coordinates().copy()
    cells = mesh.ngmesh.Elements3D().NumPy()["nodes"].astype(np.int64) - 1
    if points.shape != (mesh.nv, 3) or cells.shape != (mesh.ne, 4):
        raise ValueError("Expected affine tetrahedra only")
    return points, cells


def fingerprint(mesh):
    """Geometry, connectivity and labels, independent of saved filenames."""
    digest = hashlib.sha256()
    digest.update(mesh.ngmesh.Coordinates().tobytes())
    for elements in (mesh.ngmesh.Elements3D(), mesh.ngmesh.Elements2D()):
        for key in ("nodes", "index"):
            digest.update(elements.NumPy()[key].tobytes())
    return digest.hexdigest()


def audit(mesh, problem):
    """Check geometry/topology; return surface owners (-1 for internal surfaces).

    Surface integration arrays use stored surface-element indices, including
    the internal interface. Only exterior entries may localize boundary data.
    """
    points, cells = geometry(mesh)
    tol = 1e-11*max(1, problem.final_time)
    if np.any(points < -tol) or np.any(points > np.array([1, 1, problem.final_time])+tol):
        raise ValueError("Vertex outside the space-time cylinder")
    if len(np.unique(np.round(points/tol).astype(np.int64), axis=0)) != mesh.nv:
        raise ValueError("Duplicate vertices: disconnected traces or mesh crack")
    xyz = points[cells]
    edges = xyz[:, 1:]-xyz[:, :1]
    determinant = np.einsum("ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))
    if np.any(determinant >= 0):
        raise ValueError("Invalid Netgen tetrahedron orientation")
    volume = -determinant/6
    if np.any(volume <= 0) or not np.isclose(volume.sum(), problem.final_time, rtol=1e-10):
        raise ValueError("Incorrect domain volume or degenerate tetrahedron")
    regions = mesh.ngmesh.Elements3D().NumPy()["index"]
    xb, yb = material_axes(problem)
    centers = xyz.mean(axis=1)
    for axis, bounds in enumerate((xb, yb)):
        for cut in bounds[1:-1]:
            values = xyz[:, :, axis]
            if np.any((values.min(axis=1) < cut-tol) & (values.max(axis=1) > cut+tol)):
                raise ValueError("Tetrahedron crosses a material interface")
    expected = 1+np.searchsorted(xb[1:-1], centers[:, 0])*(len(yb)-1)+np.searchsorted(yb[1:-1], centers[:, 1])
    if not np.array_equal(regions, expected) or mesh.GetMaterials() != material_names(problem):
        raise ValueError("Material labels disagree with geometry")
    expected_volumes = [dx*dy*problem.final_time for dx in np.diff(xb) for dy in np.diff(yb)]
    if not all(np.isclose(volume[regions == i].sum(), target, rtol=1e-10)
               for i, target in enumerate(expected_volumes, 1)):
        raise ValueError("Incorrect material volumes")
    faces = mesh.ngmesh.Elements2D().NumPy()
    # Use complete volume-face topology. Netgen's surface-neighbour helper can
    # omit the second internal owner after multithreaded topology construction.
    adjacent = np.zeros((len(faces), 2), dtype=np.int64)
    for i, surface in enumerate(mesh.Elements(ng.BND)):
        neighbours = mesh[surface.faces[0]].elements
        if surface.nr != i or len(neighbours) not in (1, 2):
            raise ValueError("Invalid surface topology or indexing")
        adjacent[i, :len(neighbours)] = [element.nr+1 for element in neighbours]
    xyz = points[faces["nodes"]-1]
    areas = np.linalg.norm(np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0]), axis=1)/2
    names = np.array([mesh.ngmesh.FaceDescriptors()[i-1].bcname for i in faces["index"]])
    expected_planes = planes(problem)
    expected_planes.update(interface_planes(problem))
    if set(names) != set(expected_planes):
        raise ValueError("Missing or unknown surface labels")
    internal = np.isin(names, list(interface_planes(problem)))
    if np.any((adjacent > 0).sum(axis=1) != np.where(internal, 2, 1)):
        raise ValueError("Incorrect exterior/interface volume ownership")
    for name, (axis, side) in expected_planes.items():
        selected = names == name
        if not np.allclose(xyz[selected, :, axis], side, rtol=0, atol=tol):
            raise ValueError(f"Surface {name} is on the wrong plane")
        area = 1 if axis == 2 else problem.final_time
        if not np.isclose(areas[selected].sum(), area, rtol=1e-10):
            raise ValueError(f"Incorrect {name} area")
    # Check both native index conventions and complete volume-face connectivity.
    counts = np.fromiter((len(f.elements) for f in mesh.faces), dtype=np.int8, count=mesh.nface)
    seen = set()
    for i, face in enumerate(mesh.Elements(ng.BND)):
        if face.nr != i or sorted(v.nr for v in face.vertices) != sorted(faces["nodes"][i]-1):
            raise ValueError("Surface-element indexing mismatch")
        number = face.faces[0].nr
        if number in seen or counts[number] != (2 if internal[i] else 1):
            raise ValueError("Duplicate or nonconforming surface face")
        seen.add(number)
        if not internal[i]:
            counts[number] -= 1
    if np.any((counts != 0) & (counts != 2)):
        raise ValueError("Crack or spurious exterior face")
    return np.where(internal, -1, adjacent.max(axis=1)-1)


def absorbing_face_indices(mesh):
    faces = mesh.ngmesh.Elements2D().NumPy()
    indices = [i+1 for i, descriptor in enumerate(mesh.ngmesh.FaceDescriptors())
               if descriptor.bcname == "x1"]
    return np.flatnonzero(np.isin(faces["index"], indices))


def absorbing_faces(mesh):
    return mesh.ngmesh.Elements2D().NumPy()["nodes"][absorbing_face_indices(mesh)].copy()


def _row_keys(nodes):
    ordered = np.ascontiguousarray(np.sort(nodes, axis=1))
    return ordered.view(np.dtype((np.void, ordered.dtype.itemsize*ordered.shape[1]))).ravel()


def refine(mesh, marked, *, uniform=False, report=False):
    """Conforming Netgen refinement, with regular refinement for uniform studies."""
    marked = np.asarray(marked)
    if (marked.ndim != 1 or marked.dtype.kind not in "iu" or
            np.any(marked < 0) or np.any(marked >= mesh.ne) or len(np.unique(marked)) != len(marked)):
        raise ValueError("Invalid saved refinement indices")
    if uniform and len(marked) != mesh.ne:
        raise ValueError("Uniform refinement must mark every tetrahedron")
    selected = np.zeros(mesh.ne, dtype=bool)
    selected[marked] = True
    if report:
        old_cells = _row_keys(mesh.ngmesh.Elements3D().NumPy()["nodes"])
        old_faces = _row_keys(absorbing_faces(mesh))
        old_vertices = mesh.nv
    mesh.SetRefinementFlags(selected)
    mesh.Refine(onlyonce=not uniform)
    if report:
        surviving = np.isin(old_cells, _row_keys(mesh.ngmesh.Elements3D().NumPy()["nodes"]))
        if surviving[marked].any():
            raise ValueError("A marked tetrahedron survived refinement unchanged")
        refined = int((~surviving).sum())
        new_faces = _row_keys(absorbing_faces(mesh))
        return dict(refined_parent_elements=refined, closure_refined_elements=refined-len(marked),
                    added_total_dofs=3*(mesh.nv-old_vertices),
                    added_tetrahedra=mesh.ne-len(old_cells),
                    added_absorbing_faces=len(new_faces)-len(old_faces),
                    subdivided_absorbing_faces=int((~np.isin(old_faces, new_faces)).sum()))
