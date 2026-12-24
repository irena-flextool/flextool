# Vectorized emit rules (`flextool/engine/preprocess/emit/`)

Each derive here has one implementation (vectorized polars, per roll).  Drift is caught by `tools/lp_snapshot.py`
(byte-identical LP for a refactor, every diff explained otherwise), the scenario goldens (`tests/expected/`) and the
hand-derived tests of the family (`tests/engine/test_emit_<family>.py`, expected values written in the test); add a
hand-derived case when you change a cascade branch.

- Render value columns with `_render_value_column` (`_vectorize.py`, the `repr()` loop), never `.cast(pl.Utf8)`: a
  cast diverges on sci-notation padding and `NaN` (a static guard checks `col("value").cast(...)`).
- A lookup frame has one row per key: lift it from the de-duplicated dict (`lift_dict_to_lookup`) or de-duplicate in
  polars (`_entity_period._value_lookup`: last value per key), never join the raw frame: duplicate keys explode the
  join.
- Keep domain and period order: don't `.unique()` the source lists; keep the `__eo` / `__to` sort keys.
