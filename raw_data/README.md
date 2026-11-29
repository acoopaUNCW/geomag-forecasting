# Raw Data (Frozen Copy)

The exact historical files this project was built on, so the notebooks run offline and reproduce
its numbers. OMNI and GFZ revise past data and the current year's files keep growing, so a fresh
download can move results a little (NASA updated `omni_min2026.asc` on 2026-11-25, after this copy
was made).

Each subfolder is one copy, named by its download date. The files are xz-compressed; `SHA256SUMS`
lists the checksums of the **uncompressed** files. Notebook `00_GetData` unpacks a file into
`data/raw/` when it isn't there yet and checks it against `SHA256SUMS`. To unpack by hand:
`xz -dk <file>.xz` (Linux/macOS) or 7-Zip (Windows).

## 2026-11-21

| File | Contents | Uncompressed |
|---|---|---|
| `omni_min2023.asc.xz` … `omni_min2026.asc.xz` | NASA OMNI high-resolution 1-min data, one file per year (format: `hroformat.txt` on the SPDF server) | ~158 MB each |
| `gfz_Hp30_2023.json.xz` … `gfz_Hp30_2026.json.xz` | GFZ Hp30, one JSON response per year | ~0.5 MB each |

Sources: `https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/omni_minYYYY.asc` and
`https://kp.gfz.de/app/json/?start=YYYY-01-01T00:00:00Z&end=YYYY-12-31T23:59:59Z&index=Hp30`.
The 2026 files cover the year up to the download date.

Credits: OMNI data from NASA/GSFC's Space Physics Data Facility (OMNIWeb). Hp30 from GFZ German
Research Centre for Geosciences, CC BY 4.0 (Yamazaki et al. 2022).
