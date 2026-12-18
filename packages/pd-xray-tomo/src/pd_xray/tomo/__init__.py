"""Tomography for pd_xray: raw scans in HDF5 (layouts, tomograms from projections spread over files, angles), dark/flat
references, flat/dark correction, sinograms, every preprocessing stage (to show them) and reconstruction (CIL;
installed with conda, imported when used).

Kept apart from radiography (`pd_xray.processing`): the two workflows evolve separately.
"""

from pd_xray.tomo.correction import MIN_TRANSMISSION, OUTPUTS, Output, flat_field_correct
from pd_xray.tomo.preprocessing import (
    Corrections,
    fill_defects,
    find_defects,
    find_projection_defects,
    normalise_flux,
    paganin_filter,
    prepare_block,
    remove_outliers,
    row_margin,
)
from pd_xray.tomo.reconstruction import (
    CENTRE_METHODS,
    AngleUnit,
    CentreMethod,
    acquisition_geometry,
    find_centre,
    reconstruct_rows,
    reconstruct_slice,
    reconstruct_tomogram,
    remove_rings,
)
from pd_xray.tomo.references import average_references, mean_frames, sum_frames
from pd_xray.tomo.scans import (
    CUSTOM,
    DATA_EXCHANGE,
    NXTOMO,
    TomogramPart,
    TomoLayout,
    TomoLayoutError,
    TomoScan,
    TomoSeries,
    count_projections,
    detect_tomo_layout,
    open_tomo_scan,
    open_tomo_series,
    read_angles,
)
from pd_xray.tomo.sinograms import sinogram
from pd_xray.tomo.stages import STAGES, correction_stages, projection_stages, sinogram_stages

__all__ = [
    "CENTRE_METHODS",
    "CUSTOM",
    "DATA_EXCHANGE",
    "MIN_TRANSMISSION",
    "NXTOMO",
    "OUTPUTS",
    "STAGES",
    "AngleUnit",
    "CentreMethod",
    "Corrections",
    "Output",
    "TomoLayout",
    "TomoLayoutError",
    "TomoScan",
    "TomoSeries",
    "TomogramPart",
    "acquisition_geometry",
    "average_references",
    "correction_stages",
    "count_projections",
    "detect_tomo_layout",
    "fill_defects",
    "find_centre",
    "find_defects",
    "find_projection_defects",
    "flat_field_correct",
    "mean_frames",
    "normalise_flux",
    "open_tomo_scan",
    "open_tomo_series",
    "paganin_filter",
    "prepare_block",
    "projection_stages",
    "read_angles",
    "reconstruct_rows",
    "reconstruct_slice",
    "reconstruct_tomogram",
    "remove_outliers",
    "remove_rings",
    "row_margin",
    "sinogram",
    "sinogram_stages",
    "sum_frames",
]
