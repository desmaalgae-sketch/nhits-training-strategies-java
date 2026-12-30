# Data

The models use daily retail prices from **PIHPS Nasional** (Pusat Informasi Harga Pangan
Strategis Nasional), Bank Indonesia: https://www.bi.go.id/hargapangan

The data file is **not** included in this repository. To run the notebooks, place
`data_model.parquet` in this folder. It must be in long format with three columns:

| column | type | meaning |
|---|---|---|
| `unique_id` | string | `"<Province>|<Commodity>"`, e.g. `"Jawa Barat|Cabai Rawit Merah"` |
| `ds` | date | business day (Monday to Friday) |
| `y` | float | retail price in IDR per kg |

Scope: 6 provinces of Java (Banten, DKI Jakarta, Jawa Barat, Jawa Tengah, DI Yogyakarta,
Jawa Timur) x 4 commodities (Cabai Rawit Merah, Cabai Merah Keriting, Bawang Merah Ukuran
Sedang, Beras Kualitas Medium I) = 24 series, January 2018 to 21 October 2026, on one shared
business-day calendar. Missing business days (1,738 cells, mostly 2018-2022) were filled by
linear interpolation; the 20 cells of 1 January 2018 were removed.

The prepared file is available from the corresponding author upon reasonable request.
