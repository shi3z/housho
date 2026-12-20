# Runs of the load test that did not give a measurement (kept with their cause)

* `long28k_batch1024` (first attempt, 2026-12-20 13:55): stopped by hand after 47 minutes without leaving the
  warm-up. 17 contexts of 20,000 tokens need 340,000 positions; the positional pool was at its default budget of
  8 GiB (`HOUSHO_NATIVE_KV_GIB`), about 303,000 positions, so contexts waited for memory that no running context
  could give back. Not a result. Rerun with a larger pool.
