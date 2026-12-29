"""Deterministic partial-label metrics without storing private OCR strings."""


def score_masked(pattern, prediction):
    visible_count = sum(character != "*" for character in pattern)
    if not visible_count:
        raise ValueError("Pattern must contain at least one visible character")
    length_matches = len(pattern) == len(prediction)
    correct = (
        sum(
            expected == actual
            for expected, actual in zip(pattern, prediction)
            if expected != "*"
        )
        if length_matches
        else 0
    )
    return {
        "visible_count": visible_count,
        "visible_correct": correct,
        "length_matches": length_matches,
        "all_visible_correct": length_matches and correct == visible_count,
    }


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        next_row = [i]
        for j, cb in enumerate(b, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (ca != cb)))
        row = next_row
    return row[-1]


def masked_edit_lower_bound(pattern, prediction):
    """Minimum edit errors with each '*' allowed to consume zero or one symbol.

    Masked ground truth is unknown, so this optimistic bound is not full-string CER.
    """
    if not any(char != "*" for char in pattern):
        raise ValueError("Pattern must contain a visible character")
    row = list(range(len(prediction) + 1))
    for expected in pattern:
        mask = expected == "*"
        current = [row[0] + (0 if mask else 1)]
        for j, actual in enumerate(prediction, 1):
            deletion = row[j] + (0 if mask else 1)
            insertion = current[j - 1] + 1
            substitution = row[j - 1] + (0 if mask or expected == actual else 1)
            current.append(min(deletion, insertion, substitution))
        row = current
    return row[-1]


def ctc_greedy_decode(indices, alphabet):
    """Decode CTC IDs with blank=0 and collapse repeats before removing blanks."""
    output = []
    previous = None
    for index in indices:
        index = int(index)
        if index < 0 or index > len(alphabet):
            raise ValueError("CTC index outside vocabulary")
        if index != 0 and index != previous:
            output.append(alphabet[index - 1])
        previous = index
    return "".join(output)
