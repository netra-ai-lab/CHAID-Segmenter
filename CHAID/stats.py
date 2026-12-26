import collections as cl
from .column import ContinuousColumn
from .split import Split
import numpy as np
from scipy import stats
from .invalid_split_reason import InvalidSplitReason

def chisquare(n_ij, weighted):
    """
    Calculates the chisquare for a matrix of ind_v x dep_v
    for the unweighted and SPSS weighted case
    """
    if weighted:
        m_ij = n_ij / n_ij

        nan_mask = np.isnan(m_ij)
        m_ij[nan_mask] = 0.000001  # otherwise it breaks the chi-squared test

        w_ij = m_ij
        n_ij_col_sum = n_ij.sum(axis=1)
        n_ij_row_sum = n_ij.sum(axis=0)
        alpha, beta, eps = (1, 1, 1)
        while eps > 10e-6:
            alpha = alpha * np.vstack(n_ij_col_sum / m_ij.sum(axis=1))
            beta = n_ij_row_sum / (alpha * w_ij).sum(axis=0)
            eps = np.max(np.absolute(w_ij * alpha * beta - m_ij))
            m_ij = w_ij * alpha * beta

    else:
        m_ij = (np.vstack(n_ij.sum(axis=1)) * n_ij.sum(axis=0)) / n_ij.sum().astype(float)

    dof = (n_ij.shape[0] - 1) * (n_ij.shape[1] - 1)
    chi, p_val = stats.chisquare(n_ij, f_exp=m_ij, ddof=n_ij.size - 1 - dof, axis=None)

    return (chi, p_val, dof)


class Stats(object):
    """
    Stats class that determines the correct statistical method to apply
    """
    def __init__(self, alpha_merge, min_child_node_size, max_splits, split_threshold, dep_population, is_exhaustive=False):
        self.split_threshold = 1 - split_threshold
        self.alpha_merge = alpha_merge
        self.min_child_node_size = min_child_node_size
        self.max_splits = max_splits
        # kept on the constructor for API compatibility; the continuous path
        # used it to pick between Bartlett and Levene, and no longer needs to
        self.dep_population = dep_population
        self.is_exhaustive = is_exhaustive

    def best_split(self, ind, dep):
        """ determine which splitting function to apply """
        if isinstance(dep, ContinuousColumn):
            return self.best_con_split(ind, dep)
        else:
            return self.best_cat_heuristic_split(ind, dep)

    @staticmethod
    def group_sizes(freq):
        """
        The size of every group currently in ``freq``, keyed the same way.

        A weighted run stores weight sums in the frequency cells rather than
        row counts, so summing the cells gives the weighted size without
        needing a separate branch.
        """
        return dict((key, sum(cell.values())) for key, cell in freq.items())

    def pair_stat(self, freq, comb, weighted):
        """
        The (chi, p) of merging the two groups named in ``comb``.

        A pair whose joint table has only one dependent column holds nothing
        that distinguishes the two groups, so it is reported as a perfect
        match (p = 1) and therefore always wins the merge comparisons below --
        this is how [[20], [10, 11]] still collapses even though 10 and 11 are
        exact.
        """
        col1_freq = freq[comb[0]]
        col2_freq = freq[comb[1]]

        keys = set(col1_freq.keys()).union(col2_freq.keys())
        n_ij = np.array([
            [col1_freq.get(k, 0) for k in keys],
            [col2_freq.get(k, 0) for k in keys]
        ])

        if n_ij.shape[1] == 1:
            return -np.inf, 1.0

        chi, p_split, dof = chisquare(n_ij, weighted)
        return chi, p_split

    def best_cat_heuristic_split(self, ind, dep):
        """ determine best categorical variable split using heuristic methods """
        split = Split(None, None, None, None, 0)
        min_child_node_size = self.min_child_node_size
        weighted = dep.weights is not None

        all_dep = np.unique(dep.arr)
        if len(all_dep) == 1:
            split.invalid_reason = InvalidSplitReason.PURE_NODE
            return split
        elif not weighted and len(dep.arr) < min_child_node_size:
            # if not weights and too small, skip
            split.invalid_reason = InvalidSplitReason.MIN_CHILD_NODE_SIZE
            return split
        elif weighted and dep.weights.sum() < min_child_node_size:
            # if weighted count is too small, skip. min_child_node_size counts
            # weight, not rows, everywhere else in here, so it must here too --
            # len(dep.weights) would compare a row count against a weighted one.
            split.invalid_reason = InvalidSplitReason.MIN_CHILD_NODE_SIZE
            return split

        for i, ind_var in enumerate(ind):
            split.invalid_reason = None # must reset because using invalid reason to break
            ind_var = ind_var.deep_copy()
            unique = np.unique(ind_var.arr)

            freq = {}
            if not weighted:
                for col in unique:
                    counts = np.unique(np.compress(ind_var.arr == col, dep.arr), return_counts=True)
                    freq[col] = cl.defaultdict(int)
                    freq[col].update(np.transpose(counts))
            else:
                for col in unique:
                    freq[col] = cl.defaultdict(int)
                    for dep_v in all_dep:
                        freq[col][dep_v] = dep.weights[(ind_var.arr == col) * (dep.arr == dep_v)].sum()

            # Merge the current grouping down until it satisfies, in this
            # order: every group at or above min_child_node_size, no two
            # groups statistically indistinguishable (alpha_merge), and no
            # more groups than max_splits. Each rule merges one pair and
            # re-evaluates, so a merge made for one of them is re-checked
            # against all three.
            while True:
                combinations = list(ind_var.possible_groupings())
                if not combinations:
                    # nothing left to merge, and no grouping was ever accepted
                    if split.invalid_reason is None:
                        split.invalid_reason = InvalidSplitReason.PURE_NODE
                    break

                scored = [(comb,) + self.pair_stat(freq, comb, weighted) for comb in combinations]
                # most similar pair first: highest p, chi breaking the tie
                closest_pair = max(scored, key=lambda scr: (scr[2], scr[1]))
                choice, split_chi, highest_p_join = closest_pair

                # 1. size. Every group is checked, not just the pair the loop
                # above happened to look at last -- that is what actually holds
                # children to the requested minimum. An undersized group is
                # absorbed by its own most similar neighbour rather than
                # letting the generic merge below collapse unrelated groups
                # until the sizes happen to work out.
                sizes = self.group_sizes(freq)
                undersized = sorted(
                    (key for key, size in sizes.items() if size < min_child_node_size),
                    key=lambda key: sizes[key]
                )
                if undersized:
                    smallest = undersized[0]
                    neighbours = [scr for scr in scored if smallest in scr[0]]
                    if not neighbours:
                        # an ordinal group can be left with no legal neighbour
                        # to merge into, at which point the variable can't
                        # produce a valid split at all
                        split.invalid_reason = InvalidSplitReason.MIN_CHILD_NODE_SIZE
                        break
                    split.invalid_reason = InvalidSplitReason.MIN_CHILD_NODE_SIZE
                    choice = max(neighbours, key=lambda scr: (scr[2], scr[1]))[0]
                # 2. alpha_merge
                elif not highest_p_join < self.alpha_merge:
                    split.invalid_reason = InvalidSplitReason.ALPHA_MERGE
                # 3. max_splits
                elif self.max_splits and len(ind_var.groups()) > self.max_splits:
                    split.invalid_reason = InvalidSplitReason.MAX_SPLITS
                elif self.is_exhaustive and len(freq.values()) > 2:
                    split.invalid_reason = InvalidSplitReason.NODE_NOT_EXHAUSTIVE
                else:
                    n_ij = np.array([
                        [f[dep_val] for dep_val in all_dep] for f in freq.values()
                    ])

                    chi, p_split, dof = chisquare(n_ij, weighted)

                    temp_split = Split(i, ind_var.groups(), chi, p_split, dof, split_name=ind_var.name)
                    better_split = not split.valid() or p_split < split.p or (p_split == split.p and chi > split.score)

                    if better_split:
                        split, temp_split = temp_split, split

                    chi_threshold = self.split_threshold * split.score

                    if temp_split.valid() and temp_split.score >= chi_threshold:
                        for sur in temp_split.surrogates:
                            if sur.column_id != i and sur.score >= chi_threshold:
                                split.surrogates.append(sur)

                        temp_split.surrogates = []
                        split.surrogates.append(temp_split)

                    break

                ind_var.group(choice[0], choice[1])
                for val, count in freq[choice[1]].items():
                    freq[choice[0]][val] += count
                del freq[choice[1]]
        if split.valid():
            split.sub_split_values(ind[split.column_id].metadata)
        return split

    def best_con_split(self, ind, dep):
        """ determine best continuous variable split """
        split = Split(None, None, None, None, 0)
        # A one-way ANOVA F-test, i.e. "do these groups have the same MEAN".
        # Bartlett/Levene were used here previously, but both test equality of
        # VARIANCE: two bins with identical means and different spreads were
        # kept apart, and bins with plainly different means were merged
        # whenever their spreads matched. SPSS CHAID splits a continuous
        # dependent on the means, which is also the only thing the resulting
        # segments are read for.
        sig_test = stats.f_oneway
        response_set = dep.arr
        if dep.weights is not None:
            response_set = dep.arr * dep.weights

        for i, ind_var in enumerate(ind):
            ind_var = ind_var.deep_copy()
            unique = np.unique(ind_var.arr)
            keyed_set = {}

            for col in unique:
                matched_elements = np.compress(ind_var.arr == col, response_set)
                keyed_set[col] = matched_elements

            # Same three ordered rules as best_cat_heuristic_split -- size
            # first, then alpha_merge, then max_splits -- so the two paths
            # can't drift apart again.
            while True:
                combinations = list(ind_var.possible_groupings())
                if not combinations:
                    if split.invalid_reason is None:
                        split.invalid_reason = InvalidSplitReason.PURE_NODE
                    break

                scored = []
                for comb in combinations:
                    score, p_split = sig_test(keyed_set[comb[0]], keyed_set[comb[1]])
                    scored.append((comb, score, p_split))

                choice, split_score, highest_p_join = max(
                    scored, key=lambda scr: (scr[2], scr[1])
                )

                undersized = sorted(
                    (key for key, values in keyed_set.items()
                     if len(values) < self.min_child_node_size),
                    key=lambda key: len(keyed_set[key])
                )
                if undersized:
                    smallest = undersized[0]
                    neighbours = [scr for scr in scored if smallest in scr[0]]
                    if not neighbours:
                        split.invalid_reason = InvalidSplitReason.MIN_CHILD_NODE_SIZE
                        break
                    split.invalid_reason = InvalidSplitReason.MIN_CHILD_NODE_SIZE
                    choice = max(neighbours, key=lambda scr: (scr[2], scr[1]))[0]
                elif not highest_p_join < self.alpha_merge:
                    split.invalid_reason = InvalidSplitReason.ALPHA_MERGE
                elif self.max_splits is not None and len(ind_var.groups()) > self.max_splits:
                    split.invalid_reason = InvalidSplitReason.MAX_SPLITS
                elif self.is_exhaustive and len(combinations) != 1:
                    split.invalid_reason = InvalidSplitReason.NODE_NOT_EXHAUSTIVE
                elif len(keyed_set) > 1:
                    groups = list(keyed_set.values())
                    # denominator degrees of freedom of the F-test across all
                    # k groups, not the two-group N - 2 the pairwise variance
                    # test used to report
                    dof = len(np.concatenate(groups)) - len(groups)
                    score, p_split = sig_test(*groups)

                    temp_split = Split(i, ind_var.groups(), score, p_split, dof, split_name=ind_var.name)

                    better_split = not split.valid() or p_split < split.p or (p_split == split.p and score > split.score)

                    if better_split:
                        split, temp_split = temp_split, split

                    score_threshold = self.split_threshold * split.score

                    if temp_split.valid() and temp_split.score >= score_threshold:
                        for sur in temp_split.surrogates:
                            if sur.column_id != i and sur.score >= score_threshold:
                                split.surrogates.append(sur)

                        temp_split.surrogates = []
                        split.surrogates.append(temp_split)

                    break
                else:
                    split.invalid_reason = InvalidSplitReason.PURE_NODE
                    break

                ind_var.group(choice[0], choice[1])

                keyed_set[choice[0]] = np.concatenate((keyed_set[choice[1]], keyed_set[choice[0]]))
                del keyed_set[choice[1]]

        if split.valid():
            split.sub_split_values(ind[split.column_id].metadata)
        return split
