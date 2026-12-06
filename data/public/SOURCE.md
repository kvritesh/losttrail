# Public data snapshot

**Dataset:** Wildland Search and Rescue Missions by NYS Forest Rangers: Beginning 2012
**Publisher:** New York State Department of Environmental Conservation (Division of Forest Protection), via Open NY
**URL:** https://data.ny.gov/d/u6hu-h7p5 (Socrata id `u6hu-h7p5`; data last updated 16 Oct 2026)
**Retrieved:** 6 December 2026, public API, no credentials:
`https://data.ny.gov/resource/u6hu-h7p5.csv?$select=start_date,incident_closed_date_time,activity,situation,found_in_search_area,subject_age,incident_region&$limit=20000&$order=start_date`
**File:** `nys_dec_wildland_sar_2012_2025.csv` — 6,779 incidents, 2 Jan 2012 – 28 Dec 2025.

## How LostTrail uses it

Only for the *Past incidents* view (context for search planners). The Bayesian agent does **not** use these
records: LostTrail's terrain is synthetic and the dataset records the last known point only as a place name, so
distance travelled cannot be computed.

## Limitations

* New York State Forest Preserve missions only — not representative of other regions or countries.
* Dates are recorded at day resolution in this extract, so durations are "same day / next day / later"; 34 spans
  that are negative or longer than 60 days are treated as data-entry errors and excluded from durations.
* There is no outcome field (found alive / deceased / not found) in the extracted columns, so no outcome statistics
  are shown.
* `found_in_search_area` is the ranger's own record of whether the subject was found inside the planned search area.
