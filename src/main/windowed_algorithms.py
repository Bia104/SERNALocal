from src.main import distance_algorithms, transformer


### FIXED WINDOW
def fixed_window_transform(molecule: list[int], test: list[int], padding: int) -> list[dict[str, str | list[int] | int]]:
    window: int = len(test) + padding
    return compute(window, molecule, test)


### MOBILE WINDOW
def mobile_window_transform(molecule: list[int], test: list[int], jump: int) -> list[dict[str, str | list[int] | int]]:
    window: int = len(test)
    return compute(window, molecule, test, jump)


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
                "molecule": new_mol[j],
                "test": seq,
                "similarity_percentage": distance_algorithms.serna_local_similarity(new_mol[j], seq).distance /
                                        min(len(new_mol[j]), len(seq))
            })

        i += 1
        k += window + 1 if jump == 0 else jump

    if not k == len(mol) - window - 1:
        x = len(mol) - 1
        mol = transformer.divide(mol[(x - window):x], (x - window))

        for j in range(len(mol)):
            res.append({
                "molecule": mol[j],
                "test": seq,
                "similarity_percentage": distance_algorithms.serna_local_similarity(mol[j],seq).distance /
                                        min(len(mol[j]), len(seq))
            })

    res.append({})
    return res