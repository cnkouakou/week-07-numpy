# Week 7: NumPy

This week is about thinking in arrays: no loops where a vectorized operation will do.

## What to write where

Write all your code in `numpy_exercises.py`. The function signatures and docstrings are already there — fill in the bodies, don't rename anything.

- `sum_of_squares(arr)` — warm-up: vectorized operations
- `normalize_scores(matrix)` — the student-scores task below
- `simulate_dice(n_rolls, seed)` — the dice simulation below
- `flip_horizontal(image)` and `grayscale(image)` — the image-as-array tasks below

## The tasks

1. **Loop vs NumPy speed (explore, then use it).** Time a Python loop that squares and sums 1,000,000 numbers against the vectorized version in `sum_of_squares`. Note the difference — this is why we use NumPy. `sum_of_squares` itself must be vectorized (no explicit loop).
2. **Dice simulation.** `simulate_dice` rolls a fair die `n_rolls` times (default 10,000) and returns the count for each face, 1–6. Use `np.random.default_rng(seed)` so your results are reproducible.
3. **Normalize student scores.** `normalize_scores` takes a 2D matrix (rows = students, columns = subjects) and returns z-scores per column: subtract the column mean, divide by the column standard deviation (population std, `ddof=0`). If a column's std is 0, return zeros for that column.
4. **Image as an array.** An image is just numbers. `flip_horizontal` mirrors an image left-to-right (works for both 2D grayscale and 3D colour arrays). `grayscale` converts an `(H, W, 3)` colour array to `(H, W)` by averaging the three channels.

## Deliverable

A notebook with statistics of a simulated dataset using only NumPy — for example, generate a dataset with `np.random.default_rng`, and report its mean, standard deviation, minimum, maximum, and a few percentiles. Commit the notebook to your repository alongside `numpy_exercises.py`.

## Run the self-check tests

```bash
pip install -r requirements.txt
python -m pytest
```

All tests should pass before you submit. If a test fails, the message tells you which function and which case — start there.

## Submission

Push your repository to GitHub, check the Actions tab shows a green run, and paste your repository link as your submission in Google Classroom.
