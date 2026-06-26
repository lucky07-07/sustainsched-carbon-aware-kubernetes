"""UK Carbon Intensity API region catalogue.

Static metadata for the 17 regions exposed by the National Grid ESO API plus
a coarse "latency tier" used by the region ranker: regions closer to most UK
end-users (London, South East, South England) are tier 0, the rest 1 / 2.

These values are intentionally hand-curated so the ranking heuristic can
trade off carbon-cleanness against latency without making a separate network
call. They are NOT meant to be a precise network-topology model.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    region_id: int
    short_name: str       # API "shortname"
    display_name: str     # human-friendly
    dno_region: str       # API "dnoregion"
    latency_tier: int     # 0 = lowest-latency for most UK users, 2 = highest
    grid_tier: str        # "renewables-heavy" / "mixed" / "gas-heavy" — qualitative


REGIONS: tuple[Region, ...] = (
    Region(1,  "North Scotland",       "North Scotland",
           "Scottish Hydro Electric Power Distribution", 2, "renewables-heavy"),
    Region(2,  "South Scotland",       "South Scotland",
           "SP Distribution", 2, "renewables-heavy"),
    Region(3,  "North West England",   "North West England",
           "Electricity North West", 1, "mixed"),
    Region(4,  "North East England",   "North East England",
           "Northern Powergrid (North East)", 1, "mixed"),
    Region(5,  "South Yorkshire",      "Yorkshire",
           "Northern Powergrid (Yorkshire)", 1, "mixed"),
    Region(6,  "N Wales & Mersey",     "North Wales, Merseyside & Cheshire",
           "SP Manweb", 1, "mixed"),
    Region(7,  "South Wales",          "South Wales",
           "Western Power Distribution (South Wales)", 1, "renewables-heavy"),
    Region(8,  "West Midlands",        "West Midlands",
           "Western Power Distribution (West Midlands)", 1, "mixed"),
    Region(9,  "East Midlands",        "East Midlands",
           "Western Power Distribution (East Midlands)", 1, "mixed"),
    Region(10, "East England",         "East England",
           "UK Power Networks (East)", 0, "mixed"),
    Region(11, "South West England",   "South West England",
           "Western Power Distribution (South West)", 1, "renewables-heavy"),
    Region(12, "South England",        "South England",
           "Scottish & Southern Electric Power Distribution", 0, "gas-heavy"),
    Region(13, "London",               "London",
           "UK Power Networks (London)", 0, "gas-heavy"),
    Region(14, "South East England",   "South East England",
           "UK Power Networks (South East)", 0, "gas-heavy"),
    Region(15, "England",              "England",
           "England", 0, "mixed"),
    Region(16, "Scotland",             "Scotland",
           "Scotland", 2, "renewables-heavy"),
    Region(17, "Wales",                "Wales",
           "Wales", 1, "renewables-heavy"),
)


_BY_ID = {r.region_id: r for r in REGIONS}


def by_id(region_id: int) -> Region | None:
    return _BY_ID.get(int(region_id))


# Default subset used by the ranker — the 14 distribution regions, excluding
# the aggregate England / Scotland / Wales rollups which would double-count.
def schedulable() -> tuple[Region, ...]:
    return tuple(r for r in REGIONS if r.region_id <= 14)
