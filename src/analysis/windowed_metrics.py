"""
Shared evaluation helpers. All intervals are zero-based and inclusive.
"""

import json
import random
import numpy as np
import pandas as pd

from src.analysis.validation_lib import Arc, Interval, interval_iou, auc, gen_arcs_index_space, to_seq
from src.main.algorithms.windowed_algorithms import compute, score_table, window_scores
from src.main.serna_porting.structural_rebase import simulate


# Configuration
EPS = 1e-9
ACCEPT = .9
IOU = .5



def nested_sequence(n, rng):
    arcs, _ = gen_arcs_index_space(n, rng, 0.0)
    return to_seq([(a+1,b+1) for a,b in arcs])[0]


def window_candidates(molecule, pattern, width, jump=1, *, query_normalized=False):
    """(start, inclusive end, score) using the original standard scorer."""

    if not molecule or not pattern:
        return []

    return [(i*jump, i*jump+len(w['molecule'])-1,
             float(w['similarity'])* (min(len(w['molecule']),len(pattern))/len(pattern)
                                      if query_normalized else 1.0))
            for i,w in enumerate(compute(width,molecule,pattern,jump))]


def window_evaluation(candidates, reference=None, *, threshold=ACCEPT, query_length=None):
    """Uniform over tied best windows; first = original enumeration order."""

    maximum = max((c[2] for c in candidates), default=None)
    tied = [c for c in candidates if maximum is not None and abs(c[2]-maximum)<=EPS]
    accepted = int(maximum is not None and maximum >= threshold-EPS)

    row = dict(max_sim=maximum,n_windows=len(candidates),n_at_max=len(tied),
               best_windows_json=json.dumps([c[:2] for c in tied]),accepted=accepted,
               acceptance_threshold=threshold,
               first_query_length_capacity=min(tied[0][1]-tied[0][0]+1,query_length)/query_length if tied and query_length else None,
               expected_query_length_capacity=float(np.mean([min(c[1]-c[0]+1,query_length)/query_length for c in tied])) if tied and query_length else None)

    fields = ('candidate_max_iou','candidate_reference_coverage','candidate_contains_reference',
              'expected_iou','first_iou','optimistic_iou','expected_recovery','first_recovery',
              'optimistic_recovery','expected_exact','first_exact','optimistic_exact',
              'accepted_recovery','first_accepted_recovery','optimistic_accepted_recovery')

    row.update(dict.fromkeys(fields))

    if reference is None:
        return row

    ious = [interval_iou(c[:2],reference) for c in candidates]
    best_ious = [interval_iou(c[:2],reference) for c in tied]
    coverage = [max(0,min(c[1],reference[1])-max(c[0],reference[0])+1)/(reference[1]-reference[0]+1) for c in candidates]

    rec = [int(v>=IOU) for v in best_ious]
    exact = [int(c[:2]==reference) for c in tied]
    avg = lambda x: float(np.mean(x)) if x else 0.0

    row.update(candidate_max_iou=max(ious,default=0.0),candidate_reference_coverage=max(coverage,default=0.0),
               candidate_contains_reference=int(any(v==1 for v in coverage)),
               expected_iou=avg(best_ious),first_iou=best_ious[0] if tied else 0.,optimistic_iou=max(best_ious,default=0.),
               expected_recovery=avg(rec),first_recovery=rec[0] if tied else 0,optimistic_recovery=max(rec,default=0),
               expected_exact=avg(exact),first_exact=exact[0] if tied else 0,optimistic_exact=max(exact,default=0),
               accepted_recovery=accepted*avg(rec),first_accepted_recovery=accepted*(rec[0] if tied else 0),
               optimistic_accepted_recovery=accepted*max(rec,default=0))

    return row


def prefixed(prefix, row):
    return {f'{prefix}_{k}': v for k,v in row.items()}


def fast_candidates(index, pattern, sizes, tau):
    """Use the same batched scorer and query normalization as max_similarity."""

    p = np.asarray(pattern)
    candidates = []
    windows = {}

    for w in sizes:

        if w<2 or w>index.n:
            continue

        V = index.windows(w)
        windows[w] = V
        table = score_table(int(max(V.max(),p.max()))+1,tau)
        candidates.extend((i,i+w-1,float(s)/len(p)) for i,s in enumerate(window_scores(V,p,table)))

    return candidates, windows


def first_traceback(window, query, tau):
    """Diagnostic scalar traceback of the batched SW scoring rule; diagonal/up/left ties."""

    S = score_table(int(max(max(window),max(query)))+1,tau)
    H = np.zeros((len(window)+1,len(query)+1)); P = np.zeros(H.shape,dtype=np.int8)
    best = (0.,0,0)

    for i,a in enumerate(window,1):

        for j,b in enumerate(query,1):
            v = (0.,H[i-1,j-1]+S[a,b],H[i-1,j]-1,H[i,j-1]-1)
            k = int(np.argmax(v)); H[i,j]=v[k]; P[i,j]=k

            if v[k]>best[0]: best=(v[k],i,j)

    score,i,j = best; pairs=[]

    while P[i,j]:
        k=P[i,j]

        if k==1: pairs.append((j-1,i-1)); i-=1; j-=1

        elif k==2: i-=1

        else: j-=1

    return score, list(reversed(pairs))


def traceback_diagnostics(candidates, windows, pattern, molecule, truth, tau):
    """Correspondences from first best window only; all diagonal moves count."""

    maximum=max((c[2] for c in candidates),default=0.)
    winner=next((c for c in candidates if abs(c[2]-maximum)<=EPS),None)
    pairs=[]

    if winner is not None and maximum>0:
        a,b,_=winner
        score,local=first_traceback(windows[b-a+1][a],pattern,tau)

        if not np.isclose(score/len(pattern),maximum,rtol=0,atol=EPS):
            raise ValueError('Traceback score differs from batched score')

        pairs=[(i,j+a) for i,j in local]

    R=set(pairs); G=set(truth); correct=len(R&G)
    arcs_a=simulate(pattern); arcs_b=simulate(molecule)

    def relation(x,y):
        l,r=sorted((x,y))
        return 'disjoint' if l[1]<r[0] else ('nested' if l[1]>r[1] else 'crossing')

    rel=[relation(arcs_a[i],arcs_a[k])==relation(arcs_b[j],arcs_b[l])
         for a,(i,j) in enumerate(pairs) for k,l in pairs[a+1:]]

    return dict(first_arc_precision=correct/len(R) if R else None,
                first_surviving_arc_recall=correct/len(G) if G else None,
                first_arc_f1=2*correct/(len(R)+len(G)) if G else None,
                first_query_coverage=len({i for i,j in R})/len(pattern),
                first_relation_agreement=float(np.mean(rel)) if rel else None,
                first_matched_pairs_json=json.dumps(pairs),n_reference_arcs=len(G))


def discrimination(positive, control, *, threshold=ACCEPT):
    """Descriptive discrimination; no localization claim."""

    p_all=pd.Series(positive,dtype=float); n_all=pd.Series(control,dtype=float)
    p=p_all.dropna(); n=n_all.dropna()

    return dict(n_positive=len(p_all),n_control=len(n_all),n_positive_with_score=len(p),n_control_with_score=len(n),
                discrimination_auc=auc(p.tolist(),n.tolist()) if len(p) and len(n) else None,
                mean_positive_similarity=p.mean(),mean_control_similarity=n.mean(),
                positive_hit_rate=(p_all>=threshold-EPS).mean(),background_hit_rate=(n_all>=threshold-EPS).mean(),threshold=threshold)


def merge_hits(hits,w):
    """Original component rule: start displacement and diagonal drift <= 2."""

    hits=set(hits); seen=set(); out=[]

    for h in sorted(hits):

        if h in seen: continue
        stack=[h]; seen.add(h); comp=[]

        while stack:
            i,j=stack.pop(); comp.append((i,j))

            for di in range(-2,3):

                for dd in range(-2,3):
                    nb=(i+di,j+di+dd)

                    if nb in hits and nb not in seen: seen.add(nb); stack.append(nb)

        out.append((min(i for i,j in comp),max(i for i,j in comp)+w-1,
                    min(j for i,j in comp),max(j for i,j in comp)+w-1,comp))

    return out


def union_length(intervals):
    end=-1; n=0

    for a,b in sorted(intervals):
        n+=max(0,b-max(a,end+1)+1); end=max(end,b)

    return n


def reference_matching(regions, ta, tb):
    """
    Maximum-cardinality bipartite matching; prefer larger IoU locally, deterministic.
    Not a maximum-total-IoU assignment; cardinality is the primary objective.
    """

    if len(ta)!=len(tb): raise ValueError('Unpaired references')

    edges=[]; ious={}

    for m,(a,b) in enumerate(zip(ta,tb)):
        options=[]

        for r,reg in enumerate(regions):
            ia=interval_iou(reg[:2],a); ib=interval_iou(reg[2:4],b)

            if min(ia,ib)>=IOU: options.append(r); ious[m,r]=(ia,ib)

        edges.append(sorted(options,key=lambda r:(-sum(ious[m,r]),r)))

    owners={}

    def augment(o, seen):

        for e in edges[o]:

            if e in seen: continue
            seen.add(e)

            if e not in owners or augment(owners[e],seen): owners[e]=o; return True

        return False

    for m in range(len(ta)): augment(m,set())

    return [(m,r,*ious[m,r]) for r,m in sorted(owners.items(),key=lambda x:x[1])]


def region_metrics(regions,ta,tb,n_a,n_b):
    matches=reference_matching(regions,ta,tb); k=len(matches)

    return dict(n_regions=len(regions),motifs=len(ta),recovered=k,unmatched_regions=len(regions)-k if ta else None,
                reference_precision=k/len(regions) if ta and regions else None,
                reference_recall=k/len(ta) if ta else None,
                reference_f1=2*k/(len(regions)+len(ta)) if ta else None,
                mean_iou=float(np.mean([(a+b)/2 for _,_,a,b in matches])) if matches else None,
                coverage_a=union_length([r[:2] for r in regions])/n_a,
                coverage_b=union_length([r[2:4] for r in regions])/n_b,
                mean_length_ratio_a=float(np.mean([(regions[r][1]-regions[r][0]+1)/(ta[m][1]-ta[m][0]+1) for m,r,*_ in matches])) if matches else None,
                mean_length_ratio_b=float(np.mean([(regions[r][3]-regions[r][2]+1)/(tb[m][1]-tb[m][0]+1) for m,r,*_ in matches])) if matches else None,
                background_report=int(bool(regions)),matches_json=json.dumps(matches),
                regions_json=json.dumps([list(r[:4]) for r in regions]),references_json=json.dumps(list(zip(ta,tb))))


def stage_support(hits,w,ta,tb):
    """
    Compatible hits overlap >= half the smaller interval on both sides.
    Support = union of their intersections covers >= half each reference.
    This permits subwindows of longer motifs; it is not final region recovery.
    """

    rows=[]

    for a,b in zip(ta,tb):
        aa=[]; bb=[]; counts=[]

        for h in hits:
            i,j=h[:2]; x=(max(i,a[0]),min(i+w-1,a[1])); y=(max(j,b[0]),min(j+w-1,b[1]))

            if x[1]-x[0]+1>=.5*min(w,a[1]-a[0]+1) and y[1]-y[0]+1>=.5*min(w,b[1]-b[0]+1):
                aa.append(x); bb.append(y)

                if len(h)>2: counts.append(h[2])

        ca=union_length(aa)/(a[1]-a[0]+1); cb=union_length(bb)/(b[1]-b[0]+1)

        rows.append(dict(coverage_a=ca,coverage_b=cb,supported=int(min(ca,cb)>=.5),background_counts=counts))

    return dict(n_hits=len(hits),supported=sum(r['supported'] for r in rows) if ta else None,
                mean_reference_coverage_a=float(np.mean([r['coverage_a'] for r in rows])) if ta else None,
                mean_reference_coverage_b=float(np.mean([r['coverage_b'] for r in rows])) if ta else None,
                support_json=json.dumps(rows))


def recovered_background_count(hits,w,ta,tb,recovered):
    """Mean occurrence count over compatible retained hits of recovered references."""

    if not recovered: return None

    support=stage_support(hits,w,[ta[m] for m in recovered],[tb[m] for m in recovered])
    counts=[c for r in json.loads(support['support_json']) for c in r['background_counts']]

    return float(np.mean(counts)) if counts else None


def summarize_regions(df, keys):
    rows=[]

    for key,g in df.groupby(keys):
        row=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
        row['n_pairs']=len(g); row['n_references']=g.motifs.sum(); row['n_recovered']=g.recovered.sum()
        row['pair_reporting_rate']=g.background_report.mean()
        row['background_reporting_rate']=g.background_report.mean() if not row['n_references'] else None

        for col in ('n_regions','unmatched_regions','reference_precision','reference_recall','reference_f1','mean_iou',
                    'coverage_a','coverage_b','mean_length_ratio_a','mean_length_ratio_b',
                    'pre_filter_n_hits','post_filter_n_hits','pre_filter_supported','post_filter_supported',
                    'pre_filter_mean_reference_coverage_a','pre_filter_mean_reference_coverage_b',
                    'post_filter_mean_reference_coverage_a','post_filter_mean_reference_coverage_b',
                    'mean_background_count_retained_hits','mean_background_count_recovered_support'):

            if col in g: row['macro_mean_'+col]=g[col].mean()

        if row['n_references']:
            k=row['n_recovered']; n=g.n_regions.sum(); m=row['n_references']

            row.update(micro_reference_precision=k/n if n else None,micro_reference_recall=k/m,micro_reference_f1=2*k/(n+m),
                       pre_filter_reference_support_rate=g.pre_filter_supported.sum()/m,
                       post_filter_reference_support_rate=g.post_filter_supported.sum()/m)

        rows.append(row)

    return pd.DataFrame(rows)


def plant_perturbed(n_bg,rel,motif_length,rng,mode,m):
    """Original perturbation RNG/order plus explicit query-to-target mapping."""

    background, background_length = gen_arcs_index_space(n_bg,rng,0.0)
    motif=list(rel); original=list(rel); planted_length=motif_length
    surviving=list(range(len(rel)))

    if mode=='del':
        dropped=set(rng.sample(range(len(rel)),m))
        surviving=[i for i in surviving if i not in dropped]
        motif=[rel[i] for i in surviving]

    elif mode=='ins' and m>0:
        position=rng.randint(1,motif_length-1); width=2*m+2

        def shift(p): return p if p<position else p+width

        motif=[(shift(l),shift(r)) for l,r in rel]
        motif += [(position+i,position+2*m+1-i) for i in range(m)]
        planted_length += width

    insertion=rng.randint(0,background_length)

    def map_endpoint(x): return (x if x<insertion else x+planted_length)+1

    bonds=[(map_endpoint(a),map_endpoint(b)) for a,b in background]
    planted=[(insertion+l+1,insertion+r+1) for l,r in motif]
    sequence, ordered=to_seq(bonds+planted)

    _, query_ordered=to_seq([(l+1,r+1) for l,r in original])
    qi={a:i for i,a in enumerate(query_ordered)}; ti={a:i for i,a in enumerate(ordered)}
    truth=[(qi[(original[k][0]+1,original[k][1]+1)],ti[planted[j]]) for j,k in enumerate(surviving)]
    ix=[ti[a] for a in planted]

    return sequence,(min(ix),max(ix)),truth


def summarize_paired(df,keys,variants):
    """Paired synthetic results; variants map to prefixes in the row schema."""

    rows=[]

    for key,g in df.groupby(keys):

        for variant in variants:
            p='planted_'+variant; n='null_'+variant
            row=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
            row.update(variant=variant,**discrimination(g[p],g[n]))

            for col in g:

                if col.startswith(p+'_') and pd.api.types.is_numeric_dtype(g[col]):
                    row['mean_'+col[len(p)+1:]]=g[col].mean()

            rows.append(row)

    return pd.DataFrame(rows)


def plant_multi(
    background_count: int,
    rng: random.Random,
    motifs: list[tuple[list[Arc], int]],
    drop: int = 0
) -> tuple[list[int], list[Interval]]:
    """
    Plant three motifs into a random structure and track their arc ranges.

    Motifs are assigned random insertion slots and randomly permuted. For
    each motif, sample the deleted arc indices once so exactly drop arcs
    are removed.
    """

    background, span = gen_arcs_index_space(background_count, rng, 0.0)
    count: int = len(motifs)
    positions: list[int] = sorted(rng.sample(range(0, span + 1), count))

    permutation: list[int] = list(range(count))
    rng.shuffle(permutation)

    inserted_spans: list[int] = [motifs[permutation[k]][1] for k in range(count)]

    def map_position(position: int) -> int:
        return position + sum(
            inserted_spans[k] for k in range(count) if positions[k] <= position
        )

    bonds: list[Arc] = [
        (map_position(left) + 1, map_position(right) + 1)
        for left, right in background
    ]

    planted_bonds: dict[int, list[Arc]] = {}

    for k in range(count):
        motif_index: int = permutation[k]
        relative: list[Arc] = list(motifs[motif_index][0])
        base: int = positions[k] + sum(inserted_spans[:k])

        if drop:
            removed_indices: set[int] = set(
                rng.sample(range(len(relative)), drop)
            )
            relative = [
                arc for index, arc in enumerate(relative)
                if index not in removed_indices
            ]

        planted_bonds[motif_index] = [
            (base + left + 1, base + right + 1)
            for left, right in relative
        ]

        bonds.extend(planted_bonds[motif_index])

    sequence, ordered = to_seq(bonds)
    index_by_arc: dict[Arc, int] = {arc: index for index, arc in enumerate(ordered)}

    ranges: list[Interval] = [
        (
            min(index_by_arc[arc] for arc in planted_bonds[m]),
            max(index_by_arc[arc] for arc in planted_bonds[m]),
        )
        for m in range(count)
    ]

    return sequence, ranges


def classify_23s(name: str) -> str:
    """
    Classify 23S structures into bacterial or eukaryotic size groups.

    Eukaryotic mitochondrial sequences and two plastid-sized exceptions have
    their own groups; all remaining eukaryotes are treated as large.
    """

    fields: list[str] = name.split("_")

    if fields[2] == "B":
        return "B"

    if fields[3] == "M":
        return "Emito"

    if name in ("CRW_23S_E_A_4.ct", "CRW_23S_E_G_2.ct"):
        return "Eplastid"

    return "Elarge"


def join_sequences(first: list[int], second: list[int]) -> list[int]:
    """
    Concatenate two independent 16S arc structures into one negative.

    Arc endpoints in the second molecule are shifted by twice the number of
    arcs in the first, preserving the latter's internal pairing topology.
    """

    first_arcs: list[Arc] = simulate(first)
    offset: int = 2 * len(first)

    second_arcs: list[Arc] = [
        (left + offset, right + offset) for left, right in simulate(second)
    ]

    joined: list[int] = to_seq(first_arcs + second_arcs)[0]

    return joined