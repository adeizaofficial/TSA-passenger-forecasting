# Data provenance

| File | What it is |
|---|---|
| `tsa_checkpoint_numbers_raw.csv` | The file exactly as the group assembled it and uploaded (nothing edited): columns `Date` (m/d/yyyy) and `Numbers` (passenger count with thousands separators). 2,866 rows. Rows for 2026 run newest-first, earlier years oldest-first; `tsa_forecast.load_data` sorts them and checks for gaps and duplicates (no value is changed). |

**Source.** U.S. Transportation Security Administration (TSA), *TSA checkpoint travel numbers*, https://www.tsa.gov/travel/passenger-volumes.
TSA publishes one table per year of national passengers screened at checkpoints each day. The group copied the yearly tables for
2019 to 2026 into one csv. Coverage: 1 January 2019 to 5 November 2026, 2,866 consecutive days.

**Quality checks (run in the notebook, section 1).** Sorted ascending; no missing days, no duplicate dates; minimum 113,147 (14 April 2020),
maximum 3,134,613 (30 November 2025). TSA may revise published figures, so a later download can differ slightly from this snapshot.

**What the series is.** A national total of people screened at TSA checkpoints. It is a demand indicator for air travel, not the
passenger count of any single airport or airline.

**Terms.** The counts are published by a U.S. federal agency. Check TSA's website for its terms of use; this repository redistributes
the snapshot only so that the analysis can be reproduced.
