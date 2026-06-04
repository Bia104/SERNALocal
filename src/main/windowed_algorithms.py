from src.main import distance_algorithms, transformer


### FIXED WINDOW
def fixed_window_transform(sequence: list[int], molecule: list[int], padding: int) -> list[dict[str, str | list[int] | int]]:
    window: int = len(sequence) + padding
    return compute(window, molecule, sequence)


### MOBILE WINDOW
def mobile_window_transform(sequence: list[int], molecule: list[int], jump: int) -> list[dict[str, str | list[int] | int]]:
    window: int = len(sequence)
    return compute(window, molecule, sequence, jump)


### SUPPORTING METHODS

def compute(window: int, mol: list[int], seq: list[int], jump: int = 0) -> list[dict[str, str | list[int] | int]]:
    res: list[dict[str, str | list[int] | int]] = []
    k: int = 0
    i: int = 0

    while k < len(mol) - window:
        x = k + window
        new_mol = transformer.divide(mol[k:x], k)

        for j in range(len(new_mol)):
            res.append({
                "reference_sequence": new_mol[j],
                "test_sequence": seq,
                "local_sim_percentage": distance_algorithms.serna_local_similarity(new_mol[j], seq).distance /
                                        min(len(new_mol[j]), len(seq))
            })

        i += 1
        k += window + 1 if jump == 0 else jump

    if not k == len(mol) - window - 1:
        x = len(mol) - 1
        mol = transformer.divide(mol[(x - window):x], (x - window))

        for j in range(len(mol)):
            res.append({
                "reference_sequence": mol[j],
                "test_sequence": seq,
                "local_sim_percentage": distance_algorithms.serna_local_similarity(mol[j],seq).distance /
                                        min(len(mol[j]), len(seq))
            })

    res.append({})
    return res