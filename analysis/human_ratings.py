"""Human semantic-edit ratings: summaries and explicitly selected crossed ICC.

Input CSV/JSONL columns: step_id, rater_id, rater_role, edit, score. The same
three raters (two research_assistant, one author) must rate every supplied step
under meaning_preserving and meaning_breaking edits. Scores are integers 1..5.
The manuscript reports 100 steps: this is checked, never sampled by this code.

ICC types follow Shrout & Fleiss (1979), doi:10.1037/0033-2909.86.2.420.
With n targets, k raters and two-way ANOVA mean squares B (targets), J (raters),
E (residual), ICC(2,1)=(B-E)/(B+(k-1)E+k(J-E)/n) is random-rater absolute
agreement; ICC(3,1)=(B-E)/(B+(k-1)E) is fixed-rater consistency. Average-rating
forms use k*rho/(1+(k-1)*rho). Consistency CIs invert F(n-1,(n-1)(k-1));
absolute-agreement CIs use the paper's approximate Satterthwaite degrees of
freedom (eq. 7). All intervals are two-sided with alpha/2 in each tail.

The manuscript does not specify ICC type, SD aggregation/denominator, or
interval construction. They are explicit options. No participant recruitment,
record sampling, or resampling is performed. Negative ICC estimates are retained rather than truncated to zero.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f
from analysis.jsonutil import dumps_strict, read_jsonl_counted

ICC_TYPES = ('ICC2_1', 'ICC2_k', 'ICC3_1', 'ICC3_k')
EDITS = ('meaning_preserving', 'meaning_breaking')
SD_UNITS = ('individual_ratings', 'step_means')
REFERENCE = 'https://doi.org/10.1037/0033-2909.86.2.420'


def crossed_anova(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) < 2 or not np.isfinite(matrix).all():
        raise ValueError('ICC requires a finite complete matrix with at least two steps and two raters')
    n, k = matrix.shape
    overall = matrix.mean()
    row_mean, col_mean = matrix.mean(axis=1), matrix.mean(axis=0)
    residual = matrix-row_mean[:, None]-col_mean[None, :]+overall
    b = float(k*np.square(row_mean-overall).sum()/(n-1))
    j = float(n*np.square(col_mean-overall).sum()/(k-1))
    e = float(np.square(residual).sum()/((n-1)*(k-1)))
    # Residual roundoff at exactly additive matrices is not measurement noise.
    if e <= np.finfo(float).eps**2*max(1., float(np.square(matrix).sum()))*16:
        e = 0.
    return dict(n_steps=n, n_raters=k, ms_steps=b, ms_raters=j, ms_error=e,
                df_steps=n-1, df_raters=k-1, df_error=(n-1)*(k-1))


def icc(matrix, *, icc_type, ci_level):
    """Point estimate and analytic CI; CI method depends on explicit ICC type."""
    if icc_type not in ICC_TYPES:
        raise ValueError(f'icc_type must be one of {ICC_TYPES}')
    if not math.isfinite(ci_level) or not 0 < ci_level < 1:
        raise ValueError('ci_level must lie strictly between zero and one')
    anova = crossed_anova(matrix)
    n, k = anova['n_steps'], anova['n_raters']
    b, j, e = anova['ms_steps'], anova['ms_raters'], anova['ms_error']
    absolute = icc_type.startswith('ICC2')
    average = icc_type.endswith('_k')
    method = 'approximate_Satterthwaite_F' if absolute else 'two_way_consistency_F'
    out = dict(type=icc_type, value=None, ci=None, ci_level=ci_level,
        ci_method=method, anova=anova, status='undefined',
        interpretation=('random-rater absolute agreement' if absolute else 'fixed-rater consistency')
            + ('; mean of k ratings' if average else '; single rating'), reference=REFERENCE)
    denominator = b+(k-1)*e+(k*(j-e)/n if absolute else 0.)
    if denominator <= 0:
        return dict(out, status='undefined_nonpositive_single_rating_denominator')
    rho = (b-e)/denominator
    avg_denominator = b+(j-e)/n if absolute else b
    if average and avg_denominator <= 0:
        return dict(out, status='undefined_nonpositive_average_rating_denominator')
    estimate = (b-e)/avg_denominator if average else rho
    out.update(value=estimate, status='ok')
    quantile = (1+ci_level)/2
    if absolute:
        # Eq. 7 multiplied by E^2, avoiding J/E overflow when residual E=0.
        a = k*rho*j
        c = (n*(1+(k-1)*rho)-k*rho)*e
        v_denominator = (n-1)*a*a+c*c
        if v_denominator == 0:
            if b > 0 and e == 0 and j == 0:
                return dict(out, ci=[1., 1.], ci_status='perfect_agreement_limit')
            return dict(out, ci_status='undefined_satterthwaite_degrees_of_freedom')
        v = (k-1)*(n-1)*(a+c)**2/v_denominator
        if not math.isfinite(v) or v <= 0:
            return dict(out, ci_status='undefined_satterthwaite_degrees_of_freedom')
        out['approximate_denominator_df'] = v
        f_lower = float(f.ppf(quantile, n-1, v))
        f_upper = float(f.ppf(quantile, v, n-1))
        nuisance = k*j+(k*n-k-n)*e
        lo_den, hi_den = f_lower*nuisance+n*b, nuisance+n*f_upper*b
        if lo_den <= 0 or hi_den <= 0:
            return dict(out, ci_status='undefined_nonpositive_interval_denominator')
        lower = n*(b-f_lower*e)/lo_den
        upper = n*(f_upper*b-e)/hi_den
    else:
        lower_f = float(f.ppf(quantile, n-1, (n-1)*(k-1)))
        upper_f = float(f.ppf(quantile, (n-1)*(k-1), n-1))
        lower = (b-lower_f*e)/(b+(k-1)*lower_f*e)
        upper = (upper_f*b-e)/(upper_f*b+(k-1)*e)
    if average:
        lower_den, upper_den = 1+(k-1)*lower, 1+(k-1)*upper
        if lower_den <= 0 or upper_den <= 0:
            return dict(out, ci_status='undefined_average_interval_transform')
        lower, upper = k*lower/lower_den, k*upper/upper_den
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
        return dict(out, ci_status='undefined_interval')
    return dict(out, ci=[lower, upper], ci_status='ok')


def validate_ratings(frame, *, expected_steps):
    required = ['step_id', 'rater_id', 'rater_role', 'edit', 'score']
    if any(column not in frame for column in required):
        raise ValueError(f'ratings require columns {required}')
    data = frame[required].copy()
    if data.isna().any().any():
        raise ValueError('missing ratings or identifiers; no complete-case deletion is performed')
    for column in required[:-1]:
        data[column] = data[column].astype(str)
        if data[column].str.strip().eq('').any():
            raise ValueError('rating identifiers and labels must be nonempty')
    if data.duplicated(['step_id', 'rater_id', 'edit']).any():
        raise ValueError('duplicate step/rater/edit rating')
    scores = pd.to_numeric(data['score'], errors='raise').to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 1) | (scores > 5) | (scores != np.floor(scores))).any():
        raise ValueError('scores must be integers on the 1--5 scale')
    data['score'] = scores
    if set(data['edit']) != set(EDITS):
        raise ValueError(f'exactly the two edit categories {EDITS} are required')
    role_counts = data.groupby('rater_id')['rater_role'].nunique()
    if (role_counts != 1).any():
        raise ValueError('each rater must have one consistent role')
    roster = data[['rater_id', 'rater_role']].drop_duplicates().sort_values('rater_id')
    if len(roster) != 3 or roster['rater_role'].value_counts().to_dict() != {'research_assistant': 2, 'author': 1}:
        raise ValueError('the paper design requires two research assistants and one author')
    steps, raters = sorted(data.step_id.unique()), roster.rater_id.tolist()
    if not isinstance(expected_steps, int) or expected_steps < 2 or len(steps) != expected_steps:
        raise ValueError(f'expected exactly {expected_steps} supplied steps; observed {len(steps)}')
    matrices = {}
    for edit in EDITS:
        matrix = data[data.edit == edit].pivot(index='step_id', columns='rater_id', values='score')
        matrix = matrix.reindex(index=steps, columns=raters)
        if matrix.isna().any().any():
            raise ValueError('each step must be rated by every rater for both edits')
        matrices[edit] = matrix.to_numpy()
    return data, roster.to_dict('records'), steps, raters, matrices


def build_report(frame, *, icc_type, ci_level, sd_unit, sd_ddof, expected_steps=100):
    if sd_unit not in SD_UNITS or sd_ddof not in (0, 1):
        raise ValueError('explicit sd_unit and sd_ddof (0 or 1) required')
    data, roster, steps, raters, matrices = validate_ratings(frame, expected_steps=expected_steps)
    results = []
    for edit, matrix in matrices.items():
        flat, step_means = matrix.ravel(), matrix.mean(axis=1)
        results.append(dict(edit=edit, n_steps=len(steps), n_raters=len(raters), n_ratings=matrix.size,
            mean=float(flat.mean()), sd=float(np.std(flat if sd_unit == 'individual_ratings' else step_means, ddof=sd_ddof)),
            sd_individual_ratings=float(np.std(flat, ddof=sd_ddof)),
            sd_step_means=float(np.std(step_means, ddof=sd_ddof)),
            per_rater=[dict(rater_id=rater, mean=float(matrix[:, i].mean()),
                            sd=float(matrix[:, i].std(ddof=sd_ddof))) for i, rater in enumerate(raters)],
            icc=icc(matrix, icc_type=icc_type, ci_level=ci_level)))
    return dict(config=dict(icc_type=icc_type, ci_level=ci_level, sd_unit=sd_unit,
                           sd_ddof=sd_ddof, expected_steps=expected_steps),
        choice_note='ICC type, CI construction, SD unit and SD denominator are explicit choices.',
        design='Complete balanced crossed ratings; supplied steps are used in full, with no sampling or imputation.',
        n_rows=len(data), participants=roster, step_ids=steps, summaries=results,
        reference=REFERENCE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='ratings CSV or JSONL')
    parser.add_argument('--out', required=True, help='JSON output path')
    parser.add_argument('--icc-type', required=True, choices=ICC_TYPES)
    parser.add_argument('--ci-level', required=True, type=float, help='interval coverage as a fraction, e.g. 0.95')
    parser.add_argument('--sd-unit', required=True, choices=SD_UNITS)
    parser.add_argument('--sd-ddof', required=True, type=int, choices=(0, 1))
    parser.add_argument('--expected-steps', type=int, default=100,
                        help='validation count; manuscript reports 100; this never samples input rows')
    args = parser.parse_args(argv)
    path = Path(args.input)
    skipped = 0
    if path.suffix == '.csv':
        frame = pd.read_csv(path, dtype={'step_id': str, 'rater_id': str})
    elif path.suffix == '.jsonl':
        records, skipped = read_jsonl_counted(path)
        frame = pd.DataFrame(records)
    else:
        raise ValueError('input must be CSV or JSONL')
    report = build_report(frame, icc_type=args.icc_type, ci_level=args.ci_level,
        sd_unit=args.sd_unit, sd_ddof=args.sd_ddof, expected_steps=args.expected_steps)
    report['skipped_lines'] = skipped
    report['input_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dumps_strict(report)+'\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
