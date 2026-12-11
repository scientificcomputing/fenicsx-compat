from importlib.metadata import version as _version

from ._dolfinx_version import at_least, before
from .fem import (
    dirichletbc_init_kwargs,
    expression_eval,
    finite_element_ctor_kwargs,
    interpolate,
    interpolate_to_submesh_entity_maps,
    permute_facet_quadrature,
    permute_interpolation_data,
    real_functionspace,
)
from .io import model_to_mesh, pyvista_allow_snake_case, resolve_adios_scope, vtk_cell_type
from .la import (
    create_index_map,
    create_sub_index_map,
    index_to_dest_ranks,
    local_range,
    unwrap_index_map,
    vector,
)
from .mesh import (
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
from .optional import require_module
from .petsc import (
    apply_lifting_and_set_bc,
    bcs_by_block,
    ghost_update,
    set_bc,
    zero_petsc_vector,
)
from .ufl import apply_pullback_inverse, domain_of

__version__ = _version("fenicsx-compat")

__all__ = [
    "__version__",
    "at_least",
    "before",
    "require_module",
    "cmap",
    "dofmap",
    "form_map",
    "cell_permutation_info",
    "facet_permutations",
    "create_cell_partitioner",
    "create_facet_orientations",
    "create_mesh",
    "reconstruct_mesh",
    "transfer_meshtags_to_submesh",
    "submesh_to_parent",
    "entities_to_geometry",
    "meshtags_topology",
    "create_index_map",
    "create_sub_index_map",
    "local_range",
    "unwrap_index_map",
    "index_to_dest_ranks",
    "vector",
    "real_functionspace",
    "finite_element_ctor_kwargs",
    "dirichletbc_init_kwargs",
    "interpolate",
    "expression_eval",
    "permute_facet_quadrature",
    "permute_interpolation_data",
    "interpolate_to_submesh_entity_maps",
    "bcs_by_block",
    "zero_petsc_vector",
    "ghost_update",
    "set_bc",
    "apply_lifting_and_set_bc",
    "domain_of",
    "apply_pullback_inverse",
    "resolve_adios_scope",
    "model_to_mesh",
    "vtk_cell_type",
    "pyvista_allow_snake_case",
]
