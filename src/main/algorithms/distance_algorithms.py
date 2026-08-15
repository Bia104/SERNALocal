"""
Implementation of different distance algorithms for sequence alignment based on definitions
from Fabrizio Luccio's reference paper.
"""

from typing import NamedTuple, TypeAlias


AlignmentSymbol: TypeAlias = int | str

EditTuple = NamedTuple("EditTuple", [("s1_char", AlignmentSymbol), ("s2_char", AlignmentSymbol)])

AlignmentResult = NamedTuple('AlignmentResult', [('distance', float), ('alignment', list[EditTuple])])



def serna_edit_distance(s1: list[int], s2: list[int]) -> AlignmentResult:
    """
    Compute the classic edit distance between s1 and s2.

    Builds a matrix M where M[i][j] is the minimum number of substitutions,
    insertions, and deletions needed to turn s1[:i] into s2[:j] (cost 0 for a
    match, cost 1 for a mismatch/insert/delete), then backtracks through the
    matrix to recover one optimal alignment.
    """

    M: list[list[int]] = initialize_matrix(len(s1) + 1, len(s2) + 1, 1)

    for i in range(1, len(M)):
        for j in range(1, len(M[0])):
            edit: int = M[i-1][j-1] + (0 if s1[i - 1] == s2[j - 1] else 1)
            delete: int = M[i-1][j] + 1
            insert: int = M[i][j-1] + 1
            M[i][j] = min(edit, delete, insert)


    # Backtrack from the bottom-right corner to reconstruct the alignment
    # that produced the optimal distance.
    i: int = len(s1)
    j: int = len(s2)
    alignment: list[EditTuple] = []

    while i > 0 and j > 0:
        # Diagonal move: came from a match (no cost) or a substitution (cost 1).
        if ((i > 0 and j > 0)
                and (M[i][j] == M[i - 1][j - 1] and s1[i - 1] == s2[j - 1])
                or (M[i][j] == M[i-1][j - 1] + 1 and s1[i - 1] != s2[j - 1])
        ):
            alignment.append((s1[i - 1], s2[j - 1]))
            i -= 1
            j -= 1

        # Horizontal move: an insertion, s2 has an extra char aligned to a gap.
        elif j > 0 and M[i][j] == M[i][j - 1] + 1:
            alignment.append(('-', s2[j - 1]))
            j -= 1

        # Vertical move: a deletion, s1 has an extra char aligned to a gap.
        elif i > 0 and M[i][j] == M[i - 1][j] + 1:
            alignment.append((s1[i - 1], '-'))
            i -= 1

    alignment.reverse()
    return AlignmentResult(distance=M[-1][-1], alignment=alignment)



def serna_local_similarity(s1: list[int], s2: list[int]) -> AlignmentResult:
    """
    Compute local sequence similarity between s1 and s2.

    Builds a matrix M where each cell is the best similarity score of an
    alignment ending at that position, rewarding matches (+1), penalizing
    mismatches/gaps (-1), and clamping to 0 so alignments can restart anywhere.
    """

    M: list[list[int]] = initialize_matrix(len(s1) + 1, len(s2) + 1, 0)

    # Each cell take the best of extending a match/mismatch diagonally,
    # a gap in either sequence, or resetting to 0.
    for i in range(1, len(M)):
        for j in range(1, len(M[0])):
            match: int = M[i-1][j-1] + (1 if s1[i - 1] == s2[j - 1] else -1)
            delete: int = M[i-1][j] - 1
            insert: int = M[i][j-1] - 1
            M[i][j] = max(match, delete, insert, 0)

    max_score: int = 0
    max_i: int = 0
    max_j: int = 0

    for i in range(1, len(M)):
        for j in range(1, len(M[0])):
            if M[i][j] > max_score:
                max_score = M[i][j]
                max_i = i
                max_j = j

    # Backtrack from the best-scoring cell until we hit a 0 (start of the
    # local alignment) or run off either sequence.
    i: int = max_i
    j: int = max_j
    alignment: list[EditTuple] = []

    while i > 0 and j > 0 and M[i][j] > 0:
        # Diagonal move: this cell was reached via a match or mismatch.
        if M[i][j] == M[i - 1][j - 1] + (1 if s1[i - 1] == s2[j - 1] else -1):
            alignment.append((s1[i - 1], s2[j - 1]))
            i -= 1
            j -= 1

        # Vertical move: a gap in s2 (s1 char deleted).
        elif M[i][j] == M[i-1][j] - 1:
            alignment.append((s1[i - 1], '-'))
            i -= 1

        # Horizontal move: a gap in s1 (s2 char inserted).
        elif M[i][j] == M[i][j-1] - 1:
            alignment.append(('-', s2[j - 1]))
            j -= 1

    alignment.reverse()
    return AlignmentResult(distance=max_score, alignment=alignment)



def serna_global_similarity(s1: list[int], s2: list[int]) -> AlignmentResult:
    """
    Compute global sequence similarity between s1 and s2.

    Builds a matrix M where M[i][j] is the best similarity score for
    aligning the full prefixes s1[:i] and s2[:j] end-to-end, rewarding matches
    (+1) and penalizing mismatches/gaps (-1), with no reset to 0, so the whole
     of both sequences must be aligned.
    """

    M: list[list[int]] = initialize_matrix(len(s1) + 1, len(s2) + 1, -1)

    for i in range(1, len(M)):
        for j in range(1, len(M[0])):
            match: int = M[i-1][j-1] + (1 if s1[i - 1] == s2[j - 1] else -1)
            delete: int = M[i-1][j] - 1
            insert: int = M[i][j-1] - 1
            M[i][j] = max(match, delete, insert)

    i: int = len(s1)
    j: int = len(s2)
    alignment: list[EditTuple] = []

    while i > 0 and j > 0:
        # Diagonal move: this cell was reached via a match or mismatch.
        if ((i > 0 and j > 0)
                and (M[i][j] == M[i - 1][j - 1] + (1 if s1[i - 1] == s2[j - 1] else -1))
        ):
            alignment.append((s1[i - 1], s2[j - 1]))
            i -= 1
            j -= 1

        # Horizontal move: a gap in s1 (s2 char inserted).
        elif j > 0 and M[i][j] == M[i][j - 1] - 1:
            alignment.append(('-', s2[j - 1]))
            j -= 1

        # Vertical move: a gap in s2 (s1 char deleted).
        elif i > 0 and M[i][j] == M[i - 1][j] - 1:
            alignment.append((s1[i - 1], '-'))
            i -= 1

    alignment.reverse()
    return AlignmentResult(distance=M[-1][-1], alignment=alignment)



### SUPPORTING METHODS

def print_alignment(alignment: AlignmentResult) -> None:
    """
    Pretty-print an AlignmentResult: the distance/score, followed by the two
    aligned sequences printed on top of each other.
    """
    line1: str = ""
    line2: str = ""
    for a, b in alignment.alignment:
        line1 += str(a) + " "
        line2 += str(b) + " "
    print("distance: " + str(alignment.distance))
    print(line1)
    print(line2)


def initialize_matrix(rows: int, cols: int, gap_penalty: int) -> list[list[int]]:
    """
    Create a rows x cols matrix of zeros, then seed the first row and
    first column with i * gap_penalty / j * gap_penalty so that the base
    cases are pre-filled before the main DP loop runs.
    """
    M: list[list[int]] = [[0] * cols for _ in range(rows)]

    # First column: cost/score of aligning s1[:i] against an empty s2.
    for i in range(0, rows):
        M[i][0] = gap_penalty * i

    # First row: cost/score of aligning an empty s1 against s2[:j].
    for j in range(0, cols):
        M[0][j] = gap_penalty * j

    return M