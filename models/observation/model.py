from marling.config import ORDINAL_PREDICTORS
from marling.ordinal_core import OrdinalModel
from marling.preprocessing import design_matrix, interval_bounds, resolve_level_prior


def build(frame, coding="base", level_prior="neutral", predictors=ORDINAL_PREDICTORS, imputed=None, **options):
    low, high = interval_bounds(frame, coding) if imputed is None else imputed
    return OrdinalModel(
        design_matrix(frame, predictors), low, high, resolve_level_prior(level_prior),
        selection=True, documented=frame["documented"].to_numpy(float),
        prominence=frame["prominence"].to_numpy(float), **options
    )
