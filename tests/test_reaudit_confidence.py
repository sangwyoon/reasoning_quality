"""The common-question control fixes the family grid before missing-value removal."""
import numpy as np
import pandas as pd
import pytest

from analysis.inference import confidence_fit
from test_inference import fixture_data


def test_missing_outcome_at_entire_checkpoint_does_not_shrink_required_grid():
    # The 27B checkpoint has no outcome for any benchmark. The required grid is fixed
    # before dropna, so no item is complete; a grid computed after dropna would shrink
    # to {1, 3, 9} and silently fit every item.
    complete = fixture_data()
    other = fixture_data().assign(benchmark='other')
    frame = pd.concat([complete, other], ignore_index=True)
    frame.loc[frame.scale_b == 27., 'necessity'] = np.nan
    with pytest.raises(ValueError, match='no common items'):
        confidence_fit(frame, 'necessity', 4)
    kept = confidence_fit(frame, 'necessity', 4, required_scales={1., 3., 9.})
    assert kept['n_items'] == 60 and kept['n_rows'] == 180


def test_benchmark_subset_must_honor_explicit_family_checkpoint_grid():
    data = fixture_data()
    with pytest.raises(ValueError, match='no common items'):
        confidence_fit(data[data.scale_b != 27.], 'necessity', 4,
                       required_scales=set(data.scale_b))
