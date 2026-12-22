"""Core 0-Bulk-Parameter Physics Engines (Wave, Diffusion/Cable, Semi-Lagrangian Advection, and Randers-Finsler HJ)."""

from zerobulk.core.advection_2d import (
    AdvectJEPAWorldModel,
    ZeroBulkAdvectJEPAPredictor,
    ZeroBulkRigidSE2JEPAPredictor,
    bfecc_advect_clamped,
    lucas_kanade_flow_0param,
    sample_along_ray,
    se2_rigid_body_project_0param,
    spatial_grad_2d,
)
from zerobulk.core.clifford_1d import (
    ZeroBulk1DCliffordBulk,
    ZeroBulk1DClassifier,
    ZeroBulk1DNumPyKernel,
    ZeroBulk1DRegressor,
)
from zerobulk.core.clifford_2d import (
    ZeroBulk2DCliffordBulk,
    ZeroBulk2DClassifier,
    ZeroBulk2DNumPyKernel,
    ZeroBulk2DRegressor,
    impedance_gated_mask_and_inpaint,
)
from zerobulk.core.hj_solver import (
    RandersFinslerHJLayer,
    SensoryInvariantBank0Param,
    randers_finsler_edge_costs,
    solve_randers_finsler_hj,
    solve_spacetime_hj,
    solve_two_sheet_hj,
)
from zerobulk.core.neuromorphic import (
    EventDrivenCliffordSpikingCore,
    Int16FixedPointCliffordKernel,
    ZeroBulkCableNumPyKernel,
    ZeroBulkCableSurrogate,
)

__all__ = [
    "ZeroBulk2DCliffordBulk",
    "ZeroBulk2DClassifier",
    "ZeroBulk2DRegressor",
    "ZeroBulk2DNumPyKernel",
    "impedance_gated_mask_and_inpaint",
    "ZeroBulk1DCliffordBulk",
    "ZeroBulk1DClassifier",
    "ZeroBulk1DRegressor",
    "ZeroBulk1DNumPyKernel",
    "Int16FixedPointCliffordKernel",
    "EventDrivenCliffordSpikingCore",
    "ZeroBulkCableNumPyKernel",
    "ZeroBulkCableSurrogate",
    "bfecc_advect_clamped",
    "lucas_kanade_flow_0param",
    "sample_along_ray",
    "spatial_grad_2d",
    "se2_rigid_body_project_0param",
    "ZeroBulkAdvectJEPAPredictor",
    "ZeroBulkRigidSE2JEPAPredictor",
    "AdvectJEPAWorldModel",
    "SensoryInvariantBank0Param",
    "RandersFinslerHJLayer",
    "solve_randers_finsler_hj",
    "solve_two_sheet_hj",
    "solve_spacetime_hj",
    "randers_finsler_edge_costs",
]
