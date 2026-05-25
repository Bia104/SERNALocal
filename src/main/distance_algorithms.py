from typing import NamedTuple


EditTuple = NamedTuple('EditTuple', [('s1_char', str), ('s2_char', str)])
AlignmentResult = NamedTuple('AlignmentResult', [('distance', float), ('alignment', list[EditTuple])])


### EDIT
def serna_edit_distance(s1: list[int], s2: list[int]) -> AlignmentResult:

    M = initialize_matrix(len(s1) + 1, len(s2) + 1, 1)

    for i in range(1, len(M)):
        for j in range(1, len(M[0])):
            edit = M[i-1][j-1] + (0 if s1[i - 1] == s2[j - 1] else 1)
            delete = M[i-1][j] + 1
            insert = M[i][j-1] + 1
            M[i][j] = min(edit, delete, insert)


    i = len(s1)
    j = len(s2)
    alignment: list[EditTuple] = []

    while i > 0 and j > 0:
        if ((i > 0 and j > 0)
                and (M[i][j] == M[i - 1][j - 1] and s1[i - 1] == s2[j - 1])
                or (M[i][j] == M[i-1][j - 1] + 1 and s1[i - 1] != s2[j - 1])
        ):
            alignment.append((s1[i - 1], s2[j - 1]))
            i -= 1
            j -= 1

        elif j > 0 and M[i][j] == M[i][j - 1] + 1:
            alignment.append(('-', s2[j - 1]))
            j -= 1

        elif i > 0 and M[i][j] == M[i - 1][j] + 1:
            alignment.append((s1[i - 1], '-'))
            i -= 1

    alignment.reverse()
    return AlignmentResult(distance=M[-1][-1], alignment=alignment)


### LOCAL
def serna_local_similarity(s1: list[int], s2: list[int]) -> AlignmentResult:

    M = initialize_matrix(len(s1) + 1, len(s2) + 1, 0)

    for i in range(1, len(M)):
        for j in range(1, len(M[0])):
            match = M[i-1][j-1] + (1 if s1[i - 1] == s2[j - 1] else -1)
            delete = M[i-1][j] - 1
            insert = M[i][j-1] - 1
            M[i][j] = max(match, delete, insert, 0)


    max_score = 0
    max_i = 0
    max_j = 0

    for i in range(1, len(M)):
        for j in range(1, len(M[0])):
            if M[i][j] > max_score:
                max_score = M[i][j]
                max_i = i
                max_j = j

    i = max_i
    j = max_j
    alignment: list[EditTuple] = []

    while i > 0 and j > 0 and M[i][j] > 0:
        if M[i][j] == M[i - 1][j - 1] + (1 if s1[i - 1] == s2[j - 1] else -1):
            alignment.append((s1[i - 1], s2[j - 1]))
            i -= 1
            j -= 1

        elif M[i][j] == M[i-1][j] - 1:
            alignment.append((s1[i - 1], '-'))
            i -= 1

        elif M[i][j] == M[i][j-1] - 1:
            alignment.append(('-', s2[j - 1]))
            j -= 1

    alignment.reverse()
    return AlignmentResult(distance=max_score, alignment=alignment)


### GLOBAL
def serna_global_similarity(s1: list[int], s2: list[int]) -> AlignmentResult:

    M = initialize_matrix(len(s1) + 1, len(s2) + 1, -1)

    for i in range(1, len(M)):
        for j in range(1, len(M[0])):
            match = M[i-1][j-1] + (1 if s1[i - 1] == s2[j - 1] else -1)
            delete = M[i-1][j] - 1
            insert = M[i][j-1] - 1
            M[i][j] = max(match, delete, insert)

    i = len(s1)
    j = len(s2)
    alignment: list[EditTuple] = []

    while i > 0 and j > 0:
        if ((i > 0 and j > 0)
                and (M[i][j] == M[i - 1][j - 1] + (1 if s1[i - 1] == s2[j - 1] else -1))
        ):
            alignment.append((s1[i - 1], s2[j - 1]))
            i -= 1
            j -= 1

        elif j > 0 and M[i][j] == M[i][j - 1] - 1:
            alignment.append(('-', s2[j - 1]))
            j -= 1

        elif i > 0 and M[i][j] == M[i - 1][j] - 1:
            alignment.append((s1[i - 1], '-'))
            i -= 1

    alignment.reverse()
    return AlignmentResult(distance=M[-1][-1], alignment=alignment)


### SUPPORT METHODS

def print_alignment(alignment: AlignmentResult):
    line1 = ""
    line2 = ""
    for a, b in alignment:
        line1 += str(a) + " "
        line2 += str(b) + " "
    print("distance: " + str(alignment.distance))
    print(line1)
    print(line2)


def initialize_matrix(rows: int, cols: int, gap_penalty: int) -> list[list[int]]:
    M: list[list[int]] = [[0] * cols for _ in range(rows)]

    for i in range(0, rows):
        M[i][0] = gap_penalty * i

    for j in range(0, cols):
        M[0][j] = gap_penalty * j

    return M
