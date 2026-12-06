# Horn of Africa example data

Real, openly licensed extracts used by `examples/horn_of_africa.py`, `examples/gis_outputs.py`
and `cew.datasets.load_horn_of_africa()`. Region: Ethiopia, Somalia, Kenya, Djibouti and
Eritrea. Period: January 2008 to December 2019. Total size about 1.1 MB.

`scripts/fetch_horn_data.py` rebuilds every file from the original sources (it needs network
access). Nothing in this folder is synthetic.

| File | Contents | Source | Licence |
|---|---|---|---|
| `events_ucdp_ged201.csv` | 5,853 events of organised violence, one row per event, with UCDP's own fields (id, dates, type of violence, conflict and sides, coordinates, location precision, PRIO-GRID id, best/low/high fatality estimates) | UCDP Georeferenced Event Dataset (GED) global version 20.1 | CC BY 4.0 |
| `cells.csv` | 860 PRIO-GRID 0.5° cells: id, row, col, country, land share, 2010 population, distance to the nearest international land border and to the nearest national capital (km) | derived here from the sources below | CC BY 4.0 (population); the rest derived from public-domain data |
| `countries_ne10m.geojson` | country outlines, 30° to 54° E, 7° S to 20° N, simplified to 0.01° | Natural Earth 1:10m Admin 0 countries | public domain |
| `lakes_ne50m.geojson` | lakes for the map background | Natural Earth 1:50m lakes | public domain |
| `places_ne50m.csv` | capitals and large towns for map labels | Natural Earth 1:50m populated places (simple) | public domain |

## Sources and attribution

- UCDP GED 20.1. Sundberg, R., & Melander, E. (2013). Introducing the UCDP Georeferenced
  Event Dataset. *Journal of Peace Research*, 50(4), 523–532.
  https://doi.org/10.1177/0022343313484347 ; and Pettersson, T., & Öberg, M. (2020).
  Organized violence, 1989–2019. *Journal of Peace Research*, 57(4), 597–613.
  https://doi.org/10.1177/0022343320934986 (the article that accompanies version 20.1).
  UCDP data are released under the Creative Commons Attribution 4.0 International licence
  (as listed in the FAO data catalogue entry for GED; HDX lists the per-country UCDP files as
  CC BY-IGO). Both allow redistribution with attribution.
  The extract was read from a public ArcGIS Online copy of the full GED 20.1 table
  ("Act of organised violence", item c6987ba0f06d4e59a6d46f8a8ecea65c, which credits UCDP),
  because the UCDP download server cannot be reached from the build environment. The
  extract keeps UCDP's event ids, and the fetch script checks that every event's
  `priogrid_gid` matches its coordinates. If you can reach https://ucdp.uu.se/downloads/,
  compare against the official GED 20.1 file before relying on it for research.
- WorldPop. Global 1 km unconstrained population counts, 2010 (DOI 10.5258/SOTON/WP00647),
  WorldPop (University of Southampton, University of Louisville, Université de Namur) and
  CIESIN, Columbia University (2018). CC BY 4.0. Read through the WorldPop/Esri image service
  `worldpop.arcgis.com/.../WorldPop_Total_Population_1km/ImageServer` and summed to 0.5°
  cells. Only the cell totals are stored here. See also Tatem, A. J. (2017). WorldPop, open
  data for spatial demography. *Scientific Data*, 4, 170004. https://doi.org/10.1038/sdata.2017.4
- Natural Earth (https://www.naturalearthdata.com), public domain, read from
  https://github.com/nvkelso/natural-earth-vector.

## Processing

1. Cells: every 0.5° PRIO-GRID cell in 33° to 51.5° E, 5° S to 18° N. A cell is kept if the
   country covering most of its land is one of the five, and at least 5% of it is land.
   Areas are measured in a Lambert azimuthal equal-area projection centred on 7° N, 42° E.
2. Natural Earth draws Somaliland as a separate unit. UCDP codes events there as Somalia,
   and so does this table (column `country`). The maps draw the Somalia/Somaliland line
   dashed. Borders used for `dist_border_km` are the internationally recognised ones.
3. `dist_border_km`: distance from the cell centre to the nearest land border shared by two
   countries (coastlines excluded), including borders with Sudan, South Sudan, Uganda and
   Tanzania. `dist_capital_km`: to the nearest of Addis Ababa, Mogadishu, Nairobi, Djibouti
   and Asmara.
4. Population: WorldPop 2010, the first year of the panel, so the covariate uses no
   information from the forecast period.
5. Events: GED 20.1 events dated 2008 to 2019 that fall inside the kept cells. Events placed
   only at country level (`where_prec` 6) or in international waters or airspace (7) are
   dropped because their coordinates are a country centroid, not a place: 28 of 5,881
   events (0.5%).
   Events are assigned to the month of `date_start`. Events with a date range
   (`date_prec` > 1) are therefore placed at the start of the range.

## Known limits of the data

- GED records events with at least one death in conflicts, dyads or one-sided campaigns
  that reach 25 deaths in a year. Smaller or non-lethal violence, protests and riots are
  not in it.
- Coverage depends on news and NGO reporting. Remote areas, places with little independent
  media access (Eritrea is an extreme case) and periods of internet shutdowns are likely to
  be under-reported. A quiet cell is not proof that nothing happened.
- Version 20.1 ends in December 2019, so the example does not cover the 2020–2022 war in
  Tigray. Newer GED versions can be used by changing the years in the fetch script and
  pointing it at a newer copy.
