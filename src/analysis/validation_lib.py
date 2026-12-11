"""
Validation library: builds synthetic RNA structures whose
correct alignment is KNOWN, runs the normalized algorithm on them,
and measures how well the reported alignment recovers that truth.

Unlike the real-data validation in `tune_validate_normalized.py` (which can only compare
families that *should* be related against ones that shouldn't), the truth
here is planted on purpose: the SAME small motif is buried inside two
different random backgrounds, so the exact arcs that ought to be matched are
known in both structural sequences.
"""

import math, random, json
import pandas as pd

from collections.abc import Callable
from typing import Any

from src.paths import ANALYSIS_DATA_DIR
from src.main.algorithms.normalized_algorithm import NormalizedLocalAlignment, local_align
from src.main.algorithms.windowed_algorithms import mobile_window_transform
from src.main.serna_porting.structural_sequence import WeakBond, build_structural_sequence


# Types
Arc = tuple[int, int]               # (left, right) endpoints
Helix = tuple[int, int, int]        # (outer left endpoint, outer right endpoint, length)
Interval = tuple[int, int] | None   # inclusive (start, end) range of indices
IndexPair = tuple[int, int]         # (index in structural sequence A, index in B)


# Baseline scoring parameters
BASE: dict[str, float] = dict(
    match_score=3.0,
    mismatch_penalty=1.0,
    gap_penalty=1.5,
    diff_threshold=0.10
)

# Baseline thresholds
MIN_LEN: int = 15
MIN_AGR: float = 0.81


def _bounds(indices):
    return (min(indices), max(indices)) if indices else None


# Basic Utilities

def mean(values: list[float] | bool) -> float:
    """Return the arithmetic mean of a nonempty collection."""

    return sum(values) / len(values)


def load_sequences(path: str) -> dict[str, list[int]]:
    """Load a JSON mapping of structure IDs to structural sequences."""
    return json.load(open(ANALYSIS_DATA_DIR / f"{path}.json"))


def crosses(x: Arc, y: Arc) -> bool:
    """
    True if arcs x and y cross (pseudoknot), false if they are nested or disjoint.

    Same geometric rule as `WeakBond.crosses_with()`, but on plain (left, right)
    tuples so the generators below don't need WeakBond objects just to test for
    crossings. The comparisons are strict, so arcs sharing an endpoint are
    never reported as crossing.
    """
    return (x[0] < y[0] < x[1] < y[1]) or (y[0] < x[0] < y[1] < x[1])


def _non_cross(h1: Helix, h2: Helix) -> bool:
    """
    Return True when two whole helices are separate or properly nested.

    Each helix is represented by its outer endpoints and stacked-pair count.
    Unlike a pair-level crossing check, this compares complete helices.
    """
    a, b, k = h1
    c, d, m = h2

    return (
        d < a
        or b < c
        or (a + k - 1 < c and d < b - k + 1)
        or (c + m - 1 < a and b < d - m + 1)
    )


def qualifies(res: NormalizedLocalAlignment) -> bool:
    """
    Pass/fail rule for one alignment: at least `MIN_LEN` matched arcs AND at least
    `MIN_AGR` of them structurally identical after rebasing.
    """

    return len(res.matched_pairs) >= MIN_LEN and res.structural_agreement >= MIN_AGR


def to_seq(bonds: list[Arc]) -> tuple[list[int], list[Arc]]:
    """
    Convert a bond list into its structural sequence.

    Args:
        bonds: (left, right) arcs with 1-BASED positions.

    Returns:
        (seq, ordered): the structural sequence and the same bonds sorted by
        right endpoint.
    """

    wb: list[WeakBond] = [WeakBond(l, r) for l, r in bonds]
    seq: list[int] = build_structural_sequence(wb)
    ordered: list[Arc] = sorted(bonds, key=lambda b: b[1])
    return seq, ordered


def score_pattern(pattern: list[int], target: list[int]) -> tuple[list[float], float | None, NormalizedLocalAlignment]:
    """
    Score one query against one target with both alignment methods.

    Return the ordered window similarities, their maximum and the
    normalized alignment computed with the baseline parameters.
    """

    scores: list[float] = (
        [window["similarity"] for window in mobile_window_transform(target, pattern, 1)]
        if target and pattern else []
    )

    old: NormalizedLocalAlignment = local_align(pattern, target, **BASE)
    return scores, max(scores) if scores else None, old


def alignment_row(
        label: str,
        a: str,
        b: str,
        x: list[int],
        y: list[int],
        *,
        reference: tuple[int, int] | None = None,
        include_localization: bool = False
) -> dict[str, str | int | float | None]:
    """Align two structures and collect validation metrics."""

    result: NormalizedLocalAlignment = local_align(x, y, **BASE)

    return {
        'label': label,
        'a': a,
        'b': b,
        'len_a': len(x),
        'len_b': len(y),
        'score': result.score,
        'length': len(result.matched_pairs),
        'agreement': result.structural_agreement,
        'qualifies': int(qualifies(result)),
        **span_metrics(
            result,
            len(x),
            len(y),
            reference,
            include_localization=include_localization
        )
    }





# Random structure generation

def _nested_arcs(
    n_arcs: int,
    rng: random.Random,
    k_range: tuple[int, int] = (3, 8),
    min_loop: int = 3,
    density: float = 0.2
) -> tuple[list[Arc], int, set[int]]:
    """
    Purely nested (pseudoknot-free) random structure with `n_arcs` arcs.

    Built helix by helix: each helix is a run of k stacked arcs
    (a, b), (a+1, b-1), ..., (a+k-1, b-k+1) with k drawn from `k_range`. Helices
    are dropped at random places on a grid of `M` positions and rejected if they
    reuse an occupied position or cross any existing arc.

    Args:
        n_arcs:   number of arcs to produce.
        rng:      seeded Random.random.
        k_range:  (min, max) arcs per helix, inclusive.
        min_loop: minimum unpaired positions inside a helix's innermost loop.
        density:  target arcs per grid position; the grid starts at about
                  n_arcs / density positions (plus padding).

    Returns:
        (arcs, M, used): the arcs as 0-based (left, right) pairs, the grid
        size M and the set of occupied positions.
    """

    M: int = int(math.ceil(n_arcs / density)) + 10  # initial grid size
    arcs: list[Arc] = []
    used: set[int] = set()   # positions already taken by an arc endpoint

    for _ in range(30):
        used = set()
        arcs = []
        tries: int = 0

        while len(arcs) < n_arcs and tries < 6000:
            tries += 1

            # Helix size: random, but never more arcs than are still needed
            k: int = min(rng.randint(*k_range), n_arcs - len(arcs))
            # Shortest span that fits k stacked arcs
            span_min: int = 2 * k + min_loop

            if span_min > M:
                continue

            span: int = rng.randint(span_min, min(M, span_min + int(M * 0.6)))
            a: int = rng.randint(0, M - span)
            b: int = a + span - 1

            new: list[Arc] = [(a + i, b - i) for i in range(k)]
            pos: list[int] = [p for arc in new for p in arc]

            if any(p in used for p in pos):     # endpoint collision with an existing arc
                continue

            if any(crosses(n_, e) for n_ in new for e in arcs):
                continue

            arcs.extend(new)
            used.update(pos)

        if len(arcs) >= n_arcs:
            return arcs[:n_arcs], M, used

        M = int(M * 1.3)   # ran out of room: grow the grid and start over

    return arcs, M, used


def gen_arcs_index_space(
    n_arcs: int,
    rng: random.Random,
    pk_prob: float = 0.3,
    **kw: Any
) -> tuple[list[Arc], int]:
    """
    Random structure with `n_arcs` arcs: a nested background plus, with
    probability `pk_prob`, ONE short pseudoknot helix.

    Arcs are expressed purely as 0-based position indices in [0, M).

    The pseudoknot is only attempted when `n_arcs` >= 12. It is a helix of 3-5
    stacked arcs spanning a short window. If no valid placement turns up in
    8 backgrounds x 3000 tries, it falls back to a purely nested structure.

    Args:
        n_arcs:  total arcs.
        rng:     seeded random.Random.
        pk_prob: probability of attempting a pseudoknot.
        **kw:    forwarded to `_nested_arcs` (k_range, min_loop, density).

    Returns:
        (arcs, M): 0-based (left, right) arcs and the grid size M.
    """

    base: list[Arc]
    M: int
    used: set[int]

    if n_arcs >= 12 and rng.random() < pk_prob:
        kp: int = rng.randint(3, 5)   # arcs in the pseudoknot helix

        for _ in range(8):
            base, M, used = _nested_arcs(n_arcs - kp, rng, **kw)

            for _ in range(3000):     # try random placements of the helix
                span: int = rng.randint(2 * kp + 3, 2 * kp + 25)

                if span > M:
                    continue

                a: int = rng.randint(0, M - span)
                b: int = a + span - 1

                new: list[Arc] = [(a + i, b - i) for i in range(kp)]
                pos: list[int] = [p for arc in new for p in arc]

                if any(p in used for p in pos):
                    continue

                # Number of pairs that cross
                c: int = sum(1 for n_ in new for e in base if crosses(n_, e))

                if 1 <= c <= 10:
                    return base + new, M

    # Fallback: purely nested structure
    base, M, _ = _nested_arcs(n_arcs, rng, **kw)
    return base, M


def gen_decoy(
    n_arcs: int,
    rng: random.Random,
    emp: list[int],
    n_pk: int = 3,
    density: float = 0.2,
    min_loop: int = 3
) -> list[Arc]:
    """
    Generate a decoy from nested helices and a few crossing helices.

    Args:
        n_arcs: Requested base-pair count.
        rng: Seeded random generator.
        emp: Empirical helix lengths to sample with replacement.
        n_pk: Number of short pseudoknot helices to attempt.
        density: Controls the initial coordinate span.
        min_loop: Minimum extra span used for nested helices.

    Returns:
        Up to `n_arcs` arcs, using one-based endpoints. Bounded retries mean
        the requested number is not strictly guaranteed.
    """

    # Reserve 3–5 arcs for each short crossing helix
    pk_sizes: list[int] = [rng.randint(3, 5) for _ in range(n_pk)]
    n_nest: int = n_arcs - sum(pk_sizes)
    span_size: int = int(n_arcs / density) + 10
    helices: list[Helix] = []

    # Expand the coordinate range if nested-helix placement fails
    for _ in range(10):
        used: set[int] = set()
        helices = []
        total: int = 0
        tries: int = 0

        while total < n_nest and tries < 200000:
            tries += 1
            length: int = min(rng.choice(emp), n_nest - total)
            span: int = rng.randint(
                2 * length + min_loop,
                min(span_size, 2 * length + min_loop + int(span_size * 0.5)),
            )

            left: int = rng.randint(0, span_size - span)
            right: int = left + span - 1
            positions: list[int] = (
                list(range(left, left + length))
                + list(range(right - length + 1, right + 1))
            )

            # Neither reuse endpoints nor cross already placed nested helices
            if any(p in used for p in positions) or any(
                    not _non_cross((left, right, length), h) for h in helices
            ):
                continue

            helices.append((left, right, length))
            used.update(positions)
            total += length

        if total < n_nest:
            span_size = int(span_size * 1.3)
            continue

        # Each pseudoknot helix must cross 1–3 previously placed helices
        all_placed: bool = True
        for pk_length in pk_sizes:
            placed: bool = False

            for _ in range(20000):
                span = rng.randint(2 * pk_length + 3, 2 * pk_length + 40)
                left = rng.randint(0, span_size - span)
                right = left + span - 1

                positions = (
                    list(range(left, left + pk_length))
                    + list(range(right - pk_length + 1, right + 1))
                )

                if any(p in used for p in positions):
                    continue

                crossings: int = sum(
                    1 for h in helices if not _non_cross((left, right, pk_length), h)
                )

                if 1 <= crossings <= 3:
                    helices.append((left, right, pk_length))
                    used.update(positions)
                    placed = True
                    break

            all_placed &= placed

        if all_placed:
            break

    # Expand stacks into individual arcs and shift to one-based coordinates
    arcs: list[Arc] = [
        (left + i + 1, right - i + 1)
        for left, right, length in helices
        for i in range(length)
    ]

    return arcs[:n_arcs]





# Planting Motifs

def make_motif(kind: str, size: int) -> tuple[list[Arc], int]:
    """
    Build a small fixed motif to plant into backgrounds.

    Args:
        kind: 'hairpin' -- one helix of `size` stacked arcs closing a loop of
                           4 unpaired positions.
              'hpk'     -- an H-type pseudoknot: two helices of `size` // 2 arcs
                           each, where EVERY arc of helix 1 crosses EVERY arc of
                           helix 2. An odd `size` is rounded down, so the motif
                           has 2 * (size // 2) arcs.
        size: number of arcs in the motif.

    Returns:
        (arcs, L): the motif's arcs at 0-based positions in [0, L) and the
        number of positions the motif occupies.

    Raises:
        ValueError: for an unknown `kind`.
    """

    if kind == 'hairpin':
        k: int = size
        return [(i, 2 * k + 3 - i) for i in range(k)], 2 * k + 4

    if kind == 'hpk':
        k = size // 2
        s1: list[Arc] = [(i, 3 * k + 4 - i) for i in range(k)]
        s2: list[Arc] = [(k + 4 + j, 4 * k + 7 - j) for j in range(k)]
        return s1 + s2, 4 * k + 8

    raise ValueError(kind)


def plant(
    n_bg: int,
    motif_rel: list[Arc],
    L: int,
    rng: random.Random,
    pk_prob: float = 0.3,
    context: int = -1
) -> tuple[list[int], list[int]]:
    """
    Bury a motif inside a random background and return the result as a
    structural sequence together with where the motif ended up in it.

    Args:
        n_bg:      number of background arcs.
        motif_rel: motif arcs at 0-based relative positions.
        L:         number of positions the motif occupies.
        rng:       seeded random.Random.
        pk_prob:   probability that the background contains a pseudoknot helix.
        context:   if -1, insert the motif at a random point;
                   otherwise, insert it at exactly `context` background arcs closed to its left.
    Returns:
        (seq, motif_idx): the structural sequence and the index in `seq` of
        each motif arc, in right-endpoint order.
    """

    bg: list[Arc]
    M: int
    bg, M = gen_arcs_index_space(n_bg, rng, pk_prob)

    # Insertion point
    t: int = rng.randint(0, M) if context == -1 \
        else next(t for t in range(M + 1) if sum(1 for a, b in bg if b < t) == context)

    # Map every background position to its new absolute position after the motif is inserted
    mp: Callable[[int], int] = lambda x: (x if x < t else x + L) + 1
    bonds: list[Arc] = [(mp(a), mp(b)) for a, b in bg]

    # The motif fills the gap: relative position l becomes absolute 1-based t + l + 1
    motif: list[Arc] = [(t + l + 1, t + r + 1) for l, r in motif_rel]

    seq: list[int]
    ordered: list[Arc]
    seq, ordered = to_seq(bonds + motif)

    # Map each motif arc to its index in the final structural sequence, in right-endpoint order
    idx: dict[Arc, int] = {b: i for i, b in enumerate(ordered)}
    motif_sorted: list[Arc] = sorted(motif, key=lambda b: b[1])

    return seq, [idx[b] for b in motif_sorted]





# Scoring

def interval_iou(a: Interval, b: Interval, inclusive: bool = True) -> float:
    """
    Intersection-over-union of two integer intervals (start, end):
    1.0 means identical, 0.0 means disjoint.
    """

    if a is None:
        return None

    if b is None:
        return 0.0

    lo: int = max(a[0], b[0])   # start of the overlap
    hi: int = min(a[1], b[1])   # end of the overlap

    inter: int = max(0, hi - lo + 1) if inclusive else max(0, hi - lo)
    union: int = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter if inclusive else (a[1] - a[0]) + (b[1] - b[0]) - inter

    return inter / union if union else 0.0


def score_vs_truth(res: NormalizedLocalAlignment, truth_pairs: list[IndexPair]) -> dict[str, float]:
    """
    Compare a normalized local alignment result against the planted ground truth.

    Args:
        res:         the NormalizedLocalAlignment.
        truth_pairs: the true (index in A, index in B) arc pairs.

    Returns:
        dict of six metrics, all in [0, 1]

        precision, recall, region_recall_A, region_recall_B, iou_A, iou_B
    """

    mp: set[IndexPair] = set(res.matched_pairs)   # pairs the alignment reported
    tp: set[IndexPair] = set(truth_pairs)         # pairs that are actually right

    hit: int = len(mp & tp)

    ta: set[int] = {p[0] for p in tp}
    tb: set[int] = {p[1] for p in tp}

    ma: set[int] = {p[0] for p in mp}
    mb: set[int] = {p[1] for p in mp}

    return dict(
        precision=hit / len(mp) if mp else 0.0, # fraction of the reported matched pairs that are exactly correct
        recall=hit / len(tp) if tp else 0.0,    # fraction of the true matched pairs that were recovered by the alignment
        region_recall_A=len(ta & ma) / len(ta) if ta else 0.0,  # fraction of the true motif arcs in A that were matched to anything in B
        region_recall_B=len(tb & mb) / len(tb) if tb else 0.0,
        iou_A=interval_iou(res.a_range, (min(ta), max(ta))),
        iou_B=interval_iou(res.b_range, (min(tb), max(tb)))
    )


def auc(pos: list[float], neg: list[float]) -> float:
    """
    Mann-Whitney AUC: the probability that a randomly chosen positive scores
    higher than a randomly chosen negative, with ties counting 0.5.

    0.5 = no discrimination, 1.0 = every positive outscores every negative.
    Returns NaN if either list is empty.
    """

    if not pos or not neg:
        return float('nan')

    # Pool all values, tagged 1 = positive / 0 = negative, sorted ascending
    all_values: list[tuple[float, int]] = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    i: int = 0

    vals: list[float] = [v for v, _ in all_values]
    out: list[float] = [0.0] * len(vals)

    while i < len(vals):
        j: int = i

        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1

        for k in range(i, j + 1):
            out[k] = (i + j) / 2 + 1

        i = j + 1

    rank_pos: float = sum(r for r, (v, lab) in zip(out, all_values) if lab == 1)

    n1: int = len(pos)
    n0: int = len(neg)

    # AUC = U / (n1 * n0)
    return (rank_pos - n1 * (n1 + 1) / 2) / (n1 * n0)


def binary_auc(positive, negative):
    """Rank AUC (larger = more positive), with half credit for ties."""

    p, n = pd.Series(positive, dtype=float).dropna(), pd.Series(negative, dtype=float).dropna()

    if p.empty or n.empty:
        return None

    ranks = pd.concat([p, n], ignore_index=True).rank(method='average')
    return (ranks.iloc[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))





# Validation Support / Summary

def helix_lengths(bonds: list[Arc]) -> list[int]:
    """
    Return lengths of maximal stacks of consecutive nested base pairs.
    """

    bond_set: set[Arc] = set(bonds)
    lengths: list[int] = []

    for left, right in bonds:
        if (left - 1, right + 1) in bond_set:
            continue

        length: int = 0

        while (left + length, right - length) in bond_set:
            length += 1

        lengths.append(length)

    return lengths



def arc_metrics(result, truth, *, qualified: bool) -> dict[str, float]:
    """
    Exact correspondence and interval localization against an explicit reference.

    Empty prediction: precision undefined, recall/F1 zero for nonempty truth.
    Empty reference: recall/F1 and localization undefined; not a recovery trial.
    None reference: no annotated truth (null controls); truth counts also undefined.
    Region bounds span the returned diagonal arc indices (internal gaps included).
    """

    returned = {tuple(map(int, p)) for p in result.matched_pairs}
    reference = {tuple(map(int, p)) for p in truth} if truth is not None else set()
    n_r, n_g = len(returned), len(reference)
    correct = len(returned & reference)

    a = _bounds([i for i, _ in returned])
    b = _bounds([j for _, j in returned])

    ga = _bounds([i for i, _ in reference])
    gb = _bounds([j for _, j in reference])

    ia, ib = interval_iou(a, ga), interval_iou(b, gb)

    paired = min(ia, ib) if n_g else None
    localized = int(paired >= 0.5) if n_g else None
    exact = int(correct == n_g and n_r == n_g) if n_g else None

    return {
        'n_returned_pairs': n_r,
        'n_reference_pairs': n_g if truth is not None else None,
        'n_correct_pairs': correct if truth is not None else None,
        'arc_precision': correct / n_r if n_r and n_g else None,
        'arc_recall': correct / n_g if n_g else None,
        'arc_f1': 2 * correct / (n_r + n_g) if n_g else None,
        'traceback_iou_A': ia,
        'traceback_iou_B': ib,
        'paired_region_iou': paired,
        'mean_region_iou': (ia + ib) / 2 if n_g else None,
        'localized_iou_ge_0_5': localized,
        'qualified_motif_recovery': int(qualified and localized) if n_g else None,
        'exact_arc_recovery': exact,
        'qualified_exact_arc_recovery': int(qualified and exact) if n_g else None,
        'matched_pairs_json': json.dumps(sorted(returned)),
        'reference_pairs_json': json.dumps(sorted(reference)) if truth is not None else None
    }


def span_metrics(
        result: NormalizedLocalAlignment,
        n_a: int,
        n_b: int,
        reference: tuple[int, int] | None = None,
        *,
        include_localization: bool = False,
        iou_threshold: float = 0.5
) -> dict[str, int | float | None]:
    """
    Compute alignment span coverage and optionally target localization.
    Alignment ranges are inclusive.
    Reference intervals are half-open [start, end).
    """

    pairs = result.matched_pairs

    a = result.a_range if pairs else None
    b = result.b_range if pairs else None

    metrics = {
        'a_start': a[0] if a else None, 'a_end': a[1] if a else None,
        'b_start': b[0] if b else None, 'b_end': b[1] if b else None,
        'coverage_a': ((a[1] - a[0] + 1 if a else 0) / n_a if n_a else None),
        'coverage_b': ((b[1] - b[0] + 1 if b else 0) / n_b if n_b else None),
        'matched_coverage_a': (len({i for i, _ in pairs}) / n_a if n_a else None),
        'matched_coverage_b': (len({j for _, j in pairs}) / n_b if n_b else None),
    }

    if include_localization or reference is not None:
        ref = ((reference[0], reference[1] - 1) if reference is not None else None)

        iou = interval_iou(b, ref)
        accepted = int(bool(pairs) and qualifies(result))
        recovered = (int(iou >= iou_threshold) if iou is not None else None)

        metrics.update({
            'old_score': result.score,
            'old_len': len(pairs),
            'old_agr': result.structural_agreement,
            'old_qual': accepted,

            'normalized_target_start': metrics['b_start'],
            'normalized_target_end': b[1] + 1 if b else None,
            'normalized_query_start': metrics['a_start'],
            'normalized_query_end': a[1] + 1 if a else None,

            'normalized_query_coverage':
                metrics['matched_coverage_a'],

            'normalized_target_iou': iou,
            'normalized_recovery': recovered,
            'normalized_accepted_recovery': (
                accepted * recovered
                if recovered is not None else None
            )
        })

    return metrics