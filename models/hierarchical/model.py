from marling.config import HIERARCHICAL_PREDICTORS
from marling.ordinal_core import OrdinalModel
from marling.preprocessing import (
    category_index,
    design_matrix,
    interval_bounds,
    resolve_level_prior,
)


def build(frame, coding="base", level_prior="neutral", predictors=HIERARCHICAL_PREDICTORS, imputed=None, **options):
    low, high = interval_bounds(frame, coding) if imputed is None else imputed
    region, region_labels = category_index(frame["region"])
    occupation, occupation_labels = category_index(frame["occupation_group"])
    model = OrdinalModel(
        design_matrix(frame, predictors), low, high, resolve_level_prior(level_prior),
        groups=[(region, len(region_labels)), (occupation, len(occupation_labels))], **options
    )
    model.region_labels = region_labels
    model.occupation_labels = occupation_labels
    return model
