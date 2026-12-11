import inspect
import warnings

from mpi4py import MPI

import basix
import basix.ufl
import dolfinx
import dolfinx.fem
import dolfinx.graph
import dolfinx.mesh
import numpy as np
import pytest
import ufl

from fenicsx_compat.mesh import (
    cell_permutation_info,
    cmap,
    create_cell_partitioner,
    create_facet_orientations,
    create_mesh,
    dofmap,
    entities_to_geometry,
    facet_permutations,
    form_map,
    meshtags_topology,
    reconstruct_mesh,
    submesh_to_parent,
    transfer_meshtags_to_submesh,
)


def test_cmap_returns_the_coordinate_element(comm):
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    with warnings.catch_warnings():
        # From 0.11, `geometry.cmap` is deprecated in favour of `cmaps[0]`.
        warnings.simplefilter("error")
        result = cmap(msh)
    assert result.degree == 1
    assert result.dim == 3


def test_dofmap_returns_an_array_of_node_indices(comm):
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = dofmap(msh)
    assert result.ndim == 2
    assert (
        result.shape[0]
        == msh.topology.index_map(msh.topology.dim).size_local
        + msh.topology.index_map(msh.topology.dim).num_ghosts
    )


def test_form_map_returns_index_map_and_block_size(comm):
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    V = dolfinx.fem.functionspace(msh, ("Lagrange", 1))
    v = ufl.TestFunction(V)
    L = dolfinx.fem.form(ufl.conj(v) * ufl.dx)
    index_map, bs = form_map(L)
    assert index_map.size_local == V.dofmap.index_map.size_local
    assert bs == V.dofmap.index_map_bs


def _two_square_input(comm):
    """Rank-0-only mesh input.

    `create_mesh` treats each rank's arrays as that rank's share of the
    input, so passing the full arrays on every rank concatenates them and
    builds a doubled mesh (8 cells instead of 4 at 2 ranks). dolfinx
    nightly tolerates that silently; v0.10.0 aborts in C++. Supplying the
    description on rank 0 and empty arrays elsewhere is the standard
    idiom and yields the intended 4-cell mesh at any rank count.
    """
    if comm.rank == 0:
        x = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [2, 1]], dtype=np.float64)
        cells = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3]], dtype=np.int64)
    else:
        x = np.empty((0, 2), dtype=np.float64)
        cells = np.empty((0, 3), dtype=np.int64)
    return cells, x


def test_create_mesh_default_ghost_mode_none_has_no_ghosts(comm):
    el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    cells, x = _two_square_input(comm)
    msh = create_mesh(comm, cells, el, x, ghost_mode=dolfinx.mesh.GhostMode.none)
    assert msh.topology.index_map(2).size_global == 4
    assert msh.topology.index_map(2).num_ghosts == 0


def test_create_mesh_shared_facet_ghost_mode_has_ghosts_under_two_ranks(comm):
    if comm.size < 2:
        pytest.skip("requires at least 2 ranks")
    el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    cells, x = _two_square_input(comm)
    msh = create_mesh(comm, cells, el, x, ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
    assert msh.topology.index_map(2).size_global == 4
    assert msh.topology.index_map(2).num_ghosts > 0


def test_create_mesh_respects_explicit_partitioner(comm):
    el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    cells, x = _two_square_input(comm)
    calls = []
    # Build the base partitioner the version-appropriate way: dolfinx 0.10/0.11
    # expect create_mesh's `partitioner` to be a *cell* partitioner (what
    # create_cell_partitioner builds), not the raw graph partitioner nightly
    # accepts directly - passing the wrong shape raises TypeError inside
    # dolfinx's C++ layer when it invokes the spy.
    if hasattr(dolfinx.mesh, "create_cell_partitioner"):
        base = create_cell_partitioner(dolfinx.mesh.GhostMode.none)
    else:
        base = dolfinx.graph.partitioner()

    def spy_partitioner(*args, **kwargs):
        calls.append(1)
        return base(*args, **kwargs)

    msh = create_mesh(comm, cells, el, x, partitioner=spy_partitioner)
    assert msh.topology.index_map(2).size_global == 4
    if comm.size > 1:
        assert calls, "explicit partitioner must be used, not silently replaced"


def test_create_cell_partitioner_matches_the_installed_dolfinx_api():
    # Which branch runs is decided by the installed dolfinx, not by a mock:
    # the v0.10.0 and stable CI legs build a real partitioner here, the
    # nightly leg (where dolfinx removed create_cell_partitioner) raises.
    if hasattr(dolfinx.mesh, "create_cell_partitioner"):
        partitioner = create_cell_partitioner(dolfinx.mesh.GhostMode.shared_facet)
        assert partitioner is not None
    else:
        with pytest.raises(NotImplementedError, match="removed"):
            create_cell_partitioner(dolfinx.mesh.GhostMode.shared_facet)


def test_meshtags_topology_is_the_python_wrapper_of_the_mesh_topology(comm):
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    tdim = msh.topology.dim
    num_cells = msh.topology.index_map(tdim).size_local
    tags = dolfinx.mesh.meshtags(
        msh, tdim, np.arange(num_cells, dtype=np.int32), np.ones(num_cells, dtype=np.int32)
    )
    topology = meshtags_topology(tags)
    assert isinstance(topology, dolfinx.mesh.Topology)
    assert topology._cpp_object is msh.topology._cpp_object


def test_reconstruct_mesh_changes_coordinate_element_degree(comm):
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    new_msh = reconstruct_mesh(msh, coordinate_element_degree=2)
    assert new_msh.geometry.x.shape[0] > msh.geometry.x.shape[0]
    assert cmap(new_msh).degree == 2
    assert cmap(new_msh).variant == cmap(msh).variant


def test_reconstruct_mesh_with_a_lagrange_variant(comm):
    """Degree 3 needs a named variant, which places the nodes on an edge at the GLL
    points instead of equispaced."""
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    variant = basix.LagrangeVariant.gll_isaac
    new_msh = reconstruct_mesh(msh, 3, variant=variant)
    assert cmap(new_msh).degree == 3
    assert cmap(new_msh).variant == int(variant)

    area = dolfinx.fem.assemble_scalar(dolfinx.fem.form(1 * ufl.dx(domain=new_msh)))
    assert np.isclose(comm.allreduce(area, op=MPI.SUM), 1)

    # Nodes on the edge y = 0 of the first cell, [0, 1/4]: GLL points of degree 3
    x = np.vstack(comm.allgather(new_msh.geometry.x))
    on_edge = x[np.isclose(x[:, 1], 0) & (x[:, 0] > 1e-12) & (x[:, 0] < 0.25 - 1e-12), 0]
    gll = 0.25 * (0.5 + np.array([-1, 1]) * np.sqrt(5) / 10)
    np.testing.assert_allclose(np.unique(on_edge.round(12)), gll)


def test_reconstruct_mesh_discontinuous(comm):
    """A discontinuous coordinate element (dolfinx PR #4544) has its own nodes in every
    cell; dolfinx versions without it raise."""
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    if "discontinuous" not in inspect.signature(dolfinx.fem.coordinate_element).parameters:
        with pytest.raises(NotImplementedError, match="PR #4544"):
            reconstruct_mesh(msh, 2, discontinuous=True)
        return
    new_msh = reconstruct_mesh(msh, 2, discontinuous=True)
    assert cmap(new_msh).degree == 2
    assert cmap(new_msh).is_discontinuous
    num_cells = msh.topology.index_map(2).size_global
    assert new_msh.geometry.index_map().size_global == 6 * num_cells


def test_submesh_to_parent_maps_cells_and_vertices_to_the_same_points(comm):
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    tdim = msh.topology.dim
    cells = dolfinx.mesh.locate_entities(msh, tdim, lambda x: x[0] <= 0.5)
    submesh, cell_map, vertex_map, _ = dolfinx.mesh.create_submesh(msh, tdim, cells)

    num_sub_cells = submesh.topology.index_map(tdim).size_local
    num_sub_cells += submesh.topology.index_map(tdim).num_ghosts
    sub_cells = np.arange(num_sub_cells, dtype=np.int32)
    parent_cells = submesh_to_parent(cell_map)
    assert parent_cells.dtype == np.int32
    assert len(parent_cells) == num_sub_cells
    np.testing.assert_array_equal(submesh_to_parent(cell_map, sub_cells[::2]), parent_cells[::2])
    np.testing.assert_allclose(
        dolfinx.mesh.compute_midpoints(submesh, tdim, sub_cells),
        dolfinx.mesh.compute_midpoints(msh, tdim, parent_cells),
    )

    num_sub_vertices = submesh.topology.index_map(0).size_local
    num_sub_vertices += submesh.topology.index_map(0).num_ghosts
    sub_vertices = np.arange(num_sub_vertices, dtype=np.int32)
    parent_vertices = submesh_to_parent(vertex_map)
    assert len(parent_vertices) == num_sub_vertices
    submesh.topology.create_connectivity(0, tdim)
    msh.topology.create_connectivity(0, tdim)
    np.testing.assert_allclose(
        dolfinx.mesh.compute_midpoints(submesh, 0, sub_vertices),
        dolfinx.mesh.compute_midpoints(msh, 0, parent_vertices),
    )


def test_transfer_meshtags_to_submesh_matches_the_installed_dolfinx(comm):
    msh = dolfinx.mesh.create_unit_square(comm, 4, 4)
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    facet_indices = dolfinx.mesh.locate_entities(msh, tdim - 1, lambda x: np.isclose(x[0], 0.0))
    values = np.full(len(facet_indices), 7, dtype=np.int32)
    entity_tag = dolfinx.mesh.meshtags(msh, tdim - 1, facet_indices, values)

    num_cells = msh.topology.index_map(tdim).size_local
    submesh, cell_map, vertex_map, _ = dolfinx.mesh.create_submesh(
        msh, tdim, np.arange(num_cells, dtype=np.int32)
    )

    # dolfinx 0.11 made this native; on the v0.10.0 CI leg the compat
    # function has no pure-Python fallback and says so. Which branch runs
    # is decided by the installed dolfinx, not by a mock.
    if hasattr(dolfinx.mesh, "transfer_meshtags_to_submesh"):
        result = transfer_meshtags_to_submesh(entity_tag, submesh, cell_map, vertex_map)
        assert isinstance(result, dolfinx.mesh.MeshTags)
        # A merely-truthy isinstance check would still pass if the cell/vertex
        # maps were swapped internally (wrong entities tagged, or none at
        # all) -- that is exactly the failure this wrapper's keyword
        # forwarding was written to prevent. Check the transferred tags are
        # meaningful: correct dimension, and the tag value 7 actually made
        # it onto the submesh somewhere across all ranks collectively (a
        # single rank's local submesh may legitimately receive none of the
        # tagged facets, so this must be reduced across ranks -- a per-rank
        # skip/assert before a collective call would deadlock instead).
        assert result.dim == tdim - 1
        # The x==0 boundary of a 4x4 unit-square mesh always has exactly 4
        # facets, regardless of how many ranks the mesh is distributed
        # across -- verified empirically at 1, 2 and 3 ranks (LAND across a
        # per-rank "has tag 7" check is NOT safe here: at 3 ranks one rank's
        # local submesh legitimately holds none of the tagged facets, so
        # LAND would false-fail; SUM of local occurrences is the invariant
        # that actually holds at every rank count tried).
        local_tag_7_count = int(np.sum(result.values == 7))
        total_tag_7_count = comm.allreduce(local_tag_7_count, op=MPI.SUM)
        assert total_tag_7_count == 4
    else:
        with pytest.raises(NotImplementedError, match="0.11"):
            transfer_meshtags_to_submesh(entity_tag, submesh, cell_map, vertex_map)


def _expected_edge_reflections(topology):
    """Reflection of each edge of each triangle, derived independently.

    dolfinx orients an entity by its vertices' global indices, low to
    high; an edge is reflected when the cell's reference ordering of its
    two vertices runs high to low.
    """
    tdim = topology.dim
    num_cells = topology.index_map(tdim).size_local + topology.index_map(tdim).num_ghosts
    c_to_v = topology.connectivity(tdim, 0)
    vertex_map = topology.index_map(0)
    ref_edges = basix.topology(basix.CellType.triangle)[1]
    expected = np.zeros((num_cells, len(ref_edges)), dtype=np.uint8)
    for c in range(num_cells):
        gv = vertex_map.local_to_global(c_to_v.links(c).astype(np.int32))
        for e, (a, b) in enumerate(ref_edges):
            expected[c, e] = gv[a] > gv[b]
    return expected


def test_facet_permutations_match_global_vertex_ordering(comm):
    msh = dolfinx.mesh.create_unit_square(comm, 5, 5)
    result = facet_permutations(msh.topology)
    expected = _expected_edge_reflections(msh.topology)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)
    # Guard against a vacuous pass: the mesh has edges in both orientations.
    assert comm.allreduce(int(result.sum()), op=MPI.SUM) > 0
    assert comm.allreduce(int((result == 0).sum()), op=MPI.SUM) > 0


def test_cell_permutation_info_encodes_edge_reflections(comm):
    # For a 2D cell, bit `e` of the packed info is the reflection of edge `e`.
    msh = dolfinx.mesh.create_unit_square(comm, 5, 5)
    info = cell_permutation_info(msh.topology)
    expected = _expected_edge_reflections(msh.topology)
    assert info.shape == (expected.shape[0],)
    bits = (info[:, None] >> np.arange(3, dtype=info.dtype)) & 1
    np.testing.assert_array_equal(bits, expected)


def _wall_of_unit_cube(comm):
    """The facets on x = 0 of a unit cube: a manifold, tdim 2 in gdim 3."""
    msh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    facets = dolfinx.mesh.locate_entities_boundary(msh, 2, lambda x: np.isclose(x[0], 0.0))
    return dolfinx.mesh.create_submesh(msh, 2, facets)[0]


def test_create_facet_orientations_lets_raviart_thomas_be_built_on_a_manifold(comm):
    submesh = _wall_of_unit_cube(comm)
    assert submesh.topology.dim == 2 and submesh.geometry.dim == 3
    create_facet_orientations(submesh.topology)
    # Without the orientations, dolfinx with `create_facet_orientations` refuses this.
    V = dolfinx.fem.functionspace(submesh, ("RT", 1))
    submesh.topology.create_entities(1)
    # One RT1 dof per edge of the 3 x 3 wall: 2 * 3 * 4 axis-aligned edges plus 9 diagonals.
    assert V.dofmap.index_map.size_global == submesh.topology.index_map(1).size_global == 33
    if hasattr(submesh.topology, "has_facet_orientations"):
        assert submesh.topology.has_facet_orientations()


def test_create_facet_orientations_matches_the_installed_dolfinx_on_a_volume_mesh(comm):
    msh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    if hasattr(msh.topology, "create_facet_orientations"):
        # Native behaviour, passed through: only defined for tdim 2.
        with pytest.raises(ValueError):
            create_facet_orientations(msh.topology)
    else:
        create_facet_orientations(msh.topology)


@pytest.mark.parametrize("permute", [False, True])
def test_entities_to_geometry_gives_the_nodes_of_each_facet(comm, permute):
    msh = dolfinx.mesh.create_unit_square(comm, 3, 3)
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    if permute:
        msh.topology.create_entity_permutations()
    num_facets = msh.topology.index_map(tdim - 1).size_local
    facets = np.arange(num_facets, dtype=np.int32)
    nodes = entities_to_geometry(msh, tdim - 1, facets, permute)
    assert nodes.dtype == np.int32
    assert nodes.shape == (num_facets, 2)
    # Each facet of a P1 mesh is the segment between its two geometry nodes.
    x = msh.geometry.x[:, :2]
    midpoints = dolfinx.mesh.compute_midpoints(msh, tdim - 1, facets)[:, :2]
    np.testing.assert_allclose(x[nodes].mean(axis=1), midpoints)


def test_entities_to_geometry_of_cells_matches_the_dofmap(comm):
    msh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    num_cells = msh.topology.index_map(msh.topology.dim).size_local
    cells = np.arange(num_cells, dtype=np.int64)  # converted to int32
    nodes = entities_to_geometry(msh, msh.topology.dim, cells)
    np.testing.assert_array_equal(np.sort(nodes, axis=1), np.sort(dofmap(msh)[:num_cells], axis=1))


def test_entities_to_geometry_passes_num_threads_to_a_binding_that_requires_it(comm, monkeypatch):
    msh = dolfinx.mesh.create_unit_square(comm, 2, 2)
    calls = []

    def binding(mesh, dim, entities, permute, num_threads):
        calls.append(num_threads)
        return np.zeros((len(entities), 2), dtype=np.int32)

    monkeypatch.setattr(dolfinx.cpp.mesh, "entities_to_geometry", binding)
    entities_to_geometry(msh, 1, np.arange(3, dtype=np.int32), num_threads=4)
    assert calls == [4]
