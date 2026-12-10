# Laporan Eksperimen 6 — e6 (Studi Ablasi Fitur Berbasis `e5 last`)

Notebook: `experiments/experiment6/experiment6.ipynb` · Evaluasi: `val` (`4.247` city-days) & `test` OOD (`4.774` city-days)

---

## 1. Tujuan dan Pertanyaan Penelitian (RQ2)

Eksperimen `e6` bercabang langsung dari baseline **`e5 last`** untuk menguji apakah subset fitur yang lebih ringkas dapat mempertahankan atau memperbaiki performa pada kondisi *in-distribution* (`val`) maupun *out-of-distribution* (`test` karhutla), sekaligus menghilangkan duplikat aljabar eksak dan mengurangi multikolinearitas.

Audit pada matriks `e5 last` sebelumnya menemukan:
- **Duplikat aljabar eksak:** `rel_pm2_5_lag1 = -pm2_5_diff1` dan `rel_pm2_5_lag7 = -pm2_5_diff7` ($r = -1{,}00$).
- **Fitur ber-importance nol/negatif di `val`:** seluruh `7` fitur kalender (`cal_*`) serta beberapa fitur lag/volatilitas jangka sangat pendek.
- **Sinyal lemah di `val` yang berpotensi penting di OOD:** fitur gas pendamping seperti `rel_carbon_monoxide_mean` dan `rel_pm10_mean`.

---

## 2. Desain 11 Arm Ablasi

Seluruh arm menggunakan *anchor* `y(t)`, target residual distandarkan pada `train`, serta hyperparameter beku dari `e4`/`e5` pada empat model (`Ridge`, `Random Forest`, `XGBoost`, `xRFM`) + `Simple Average`. Kolom konstan pada `train` (`rel_pm2_5_mean = 0`) otomatis dibuang dalam loop training (`35 → 34` aktif untuk `full_e5`, `33 → 32` untuk `dedup`, dst.):

| Kategori | Arm | Fitur Definisi | Fitur Aktif | Definisi |
|---|---|---:|---:|---|
| Kontrol | `full_e5` | 35 | 34 | Seluruh fitur `e5 last` |
| Deduplikasi | `dedup` | 33 | 32 | `full_e5` tanpa `pm2_5_diff1`, `pm2_5_diff7` |
| Group ablation | `no_calendar` | 26 | 25 | `dedup` tanpa 7 fitur kalender |
| Group ablation | `no_copollutants` | 27 | 26 | `dedup` tanpa 6 *co-pollutant* |
| Group ablation | `no_lags` | 28 | 27 | `dedup` tanpa 5 fitur *lag* |
| Group ablation | `no_rolling_std` | 30 | 29 | `dedup` tanpa 3 fitur *rolling std* |
| Group ablation | `no_spatial_uv` | 30 | 29 | `dedup` tanpa `uv_index_mean`, `latitude`, `longitude` |
| Group ablation | `no_night` | 30 | 29 | `dedup` tanpa 3 fitur malam (`21:00–23:00`) |
| Pruned (`val`-only) | `pruned_val_pos` | 23 | 22 | `dedup` dengan `e5 val ΔMAE > 0` |
| Pruned (`val`-only) | `pruned_val_005` | 19 | 18 | `dedup` dengan `e5 val ΔMAE ≥ 0,005` |
| Pruned (`val`-only) | `pruned_val_010` | 14 | 13 | `dedup` dengan `e5 val ΔMAE ≥ 0,010` |

Seluruh ambang *pruning* diambil hanya dari ranking `val` pada `experiments/progress_figures/importance/avg_importance.csv` agar bebas kebocoran informasi dari blok `test` OOD.

---

## 3. Hasil Evaluasi

### 3.1 Validation (*In-Distribution*, `n = 4.247`)

MAE per arm dan model (µg/m³; Persistence `4,232`):

| Arm | Aktif | Simple Avg | XGBoost | Random Forest | xRFM | Ridge |
|---|---:|---:|---:|---:|---:|---:|
| `full_e5` | 34 | 3,306 | 3,290 | 3,358 | 3,356 | 3,380 |
| `dedup` | 32 | 3,304 | 3,292 | 3,353 | 3,356 | 3,380 |
| `no_calendar` | 25 | 3,302 | 3,301 | 3,346 | 3,345 | 3,392 |
| `no_copollutants` | 26 | 3,338 | 3,318 | 3,367 | 3,407 | 3,421 |
| `no_lags` | 27 | 3,307 | 3,305 | 3,350 | 3,367 | 3,383 |
| `no_rolling_std` | 29 | 3,303 | 3,293 | 3,340 | 3,349 | 3,400 |
| `no_spatial_uv` | 29 | 3,314 | 3,308 | 3,361 | 3,376 | **3,375** |
| `no_night` | 29 | 3,804 | 3,809 | 3,838 | 3,827 | 3,850 |
| `pruned_val_pos` | 22 | 3,295 | 3,299 | 3,338 | 3,327 | 3,391 |
| `pruned_val_005` | 18 | 3,288 | 3,292 | 3,329 | 3,326 | 3,384 |
| `pruned_val_010` | 13 | **3,274** | **3,269** | **3,325** | **3,316** | 3,381 |

- Menghapus fitur ber-importance rendah pada `val` secara bertahap menurunkan MAE `val` `Simple Average` dari `3,306` (`full_e5`) ke **`3,274`** (`pruned_val_010`, RMSE `5,096`, `R² 0,907`).
- Sebaliknya, `no_night` memperburuk `val` secara tajam (`3,306 → 3,804`, `+0,498` MAE).

### 3.2 OOD Test Karhutla (`n = 4.774`)

MAE keseluruhan, segmen `<100` (`n = 4.530`), dan segmen `≥100` (`n = 244`) (µg/m³; Persistence `9,490` | `<100`: `6,435` | `≥100`: `66,212`):

| Arm | Aktif | Avg (All) | XGB | RF | xRFM | Ridge | Avg (`<100`) | Avg (`≥100`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_e5` | 34 | 8,501 | **8,514** | 8,573 | 8,624 | 9,505 | 5,397 | 66,137 |
| **`dedup`** | 32 | **8,496** | 8,524 | 8,555 | 8,597 | 9,505 | 5,389 | 66,178 |
| `no_calendar` | 25 | 8,504 | 8,545 | 8,578 | 8,591 | 9,502 | 5,391 | 66,301 |
| `no_copollutants` | 26 | 8,523 | 8,563 | 8,579 | 8,638 | 9,427 | 5,422 | 66,086 |
| `no_lags` | 27 | 8,508 | 8,581 | 8,556 | 8,604 | 9,482 | 5,395 | 66,294 |
| `no_rolling_std` | 29 | 8,533 | 8,532 | **8,549** | 8,584 | 9,720 | 5,425 | 66,236 |
| `no_spatial_uv` | 29 | 8,515 | 8,560 | 8,588 | 8,615 | 9,510 | 5,422 | 65,939 |
| `no_night` | 29 | 8,952 | 9,126 | 9,004 | 9,062 | **9,146** | 5,905 | **65,528** |
| `pruned_val_pos` | 22 | 8,517 | 8,547 | 8,570 | 8,604 | 9,518 | 5,389 | 66,581 |
| `pruned_val_005` | 18 | 8,510 | 8,577 | 8,578 | **8,564** | 9,548 | **5,377** | 66,659 |
| `pruned_val_010` | 13 | 8,523 | 8,672 | 8,594 | 8,565 | 9,569 | 5,386 | 66,768 |

### 3.3 Signifikansi Statistik vs. `full_e5` (Paired 14-Day Block Bootstrap, `test` OOD)

Selisih MAE ($\Delta\text{MAE} = \text{MAE}_{\text{arm}} - \text{MAE}_{\text{full\_e5}}$; nilai negatif berarti arm lebih baik dari `full_e5`):

| Arm | `Avg` ΔMAE [95% CI] | `XGB` ΔMAE [95% CI] | `RF` ΔMAE [95% CI] | `xRFM` ΔMAE [95% CI] | `Ridge` ΔMAE [95% CI] |
|---|---|---|---|---|---|
| `dedup` | −0,005 [−0,016; +0,006] | +0,010 [−0,004; +0,027] | **−0,018 [−0,027; −0,009]** | −0,027 [−0,060; +0,008] | 0,000 [0,000; 0,000] |
| `no_calendar` | +0,003 [−0,021; +0,029] | +0,031 [−0,021; +0,083] | +0,006 [−0,029; +0,045] | **−0,033 [−0,059; −0,001]** | −0,003 [−0,007; +0,001] |
| `no_copollutants` | +0,022 [−0,013; +0,054] | **+0,049 [+0,006; +0,088]** | +0,006 [−0,020; +0,031] | +0,014 [−0,038; +0,060] | −0,077 [−0,215; +0,023] |
| `no_lags` | +0,007 [−0,020; +0,033] | **+0,067 [+0,013; +0,120]** | −0,017 [−0,039; +0,005] | −0,020 [−0,075; +0,042] | −0,022 [−0,087; +0,028] |
| `no_rolling_std` | +0,032 [−0,023; +0,099] | +0,018 [−0,024; +0,059] | −0,024 [−0,054; +0,017] | **−0,040 [−0,059; −0,017]** | **+0,215 [+0,019; +0,464]** |
| `no_spatial_uv` | +0,014 [−0,001; +0,027] | +0,046 [−0,006; +0,082] | +0,016 [−0,013; +0,044] | −0,009 [−0,035; +0,019] | +0,006 [−0,003; +0,016] |
| `no_night` | **+0,451 [+0,192; +0,733]** | **+0,612 [+0,278; +0,996]** | **+0,431 [+0,197; +0,705]** | **+0,438 [+0,287; +0,593]** | −0,359 [−1,042; +0,297] |
| `pruned_val_pos` | +0,015 [−0,016; +0,052] | +0,033 [−0,013; +0,084] | −0,002 [−0,042; +0,046] | −0,020 [−0,061; +0,027] | **+0,013 [+0,002; +0,026]** |
| `pruned_val_005` | +0,008 [−0,045; +0,074] | +0,063 [−0,009; +0,143] | +0,005 [−0,062; +0,083] | **−0,059 [−0,118; −0,003]** | +0,043 [−0,020; +0,125] |
| `pruned_val_010` | +0,022 [−0,078; +0,129] | **+0,157 [+0,035; +0,296]** | +0,021 [−0,052; +0,115] | −0,059 [−0,204; +0,091] | +0,065 [−0,012; +0,159] |

---

## 4. Analisis Temuan

1. **Deduplikasi aljabar (`dedup`, 32 fitur) aman dan sedikit menguntungkan:** membuang `pm2_5_diff1` dan `pm2_5_diff7` mempertahankan performa `Ridge` secara eksak (`ΔMAE = 0,000`), memperbaiki tipis `RF` (`−0,018`, signifikan), dan menghasilkan OOD `Simple Average` terendah di antara seluruh 11 arm (`8,496` vs `8,501`, selisih tidak signifikan `[−0,016; +0,006]`).
2. **Sinyal malam (`21:00–23:00`) merupakan blok non-redundan terkuat:** `no_night` menjadi satu-satunya ablasi yang menyebabkan lonjakan error besar di `val` (`3,306 → 3,804`) dan `OOD` (`8,501 → 8,952`; `ΔMAE = +0,451 [+0,192; +0,733]`).
3. **Fitur kalender `t+1` dapat dilepas tanpa biaya pada target perubahan:** `no_calendar` (`25` fitur) identik dengan `full_e5` pada `val` (`3,302` vs `3,306`) maupun `OOD` (`8,504` vs `8,501`, CI `[−0,021; +0,029]`).
4. **Trade-off *val*-pruning vs. ketahanan OOD:**
   - Pada `val`, *pruning* berbasis `val` terus memperbaiki skor hingga `pruned_val_010` (`13` fitur: `3,274` MAE).
   - Pada OOD karhutla, pemangkasan agresif (`pruned_val_010`) mulai merusak `XGBoost` (`+0,157 [+0,035; +0,296]`) dan segmen `≥100 µg/m³` (`66,137 → 66,768`) karena ikut membuang *co-pollutant* (`CO`, `NO₂`, `SO₂`) serta *lag/rolling* menengah.
   - Untuk efisiensi fitur, **`pruned_val_005` (`18` fitur aktif)** memangkas `47%` fitur (`34 → 18`) dengan `val` membaik (`3,288`) dan OOD `Simple Average` setara secara statistik (`8,510`, CI `[−0,045; +0,074]`). Untuk akurasi OOD maksimal, **`dedup` (`32` fitur)** paling aman.

---

## 5. Keterbatasan dan Artefak

- Kontrol `full_e5` di `e6` mencatat OOD `avg 8,501` dibanding `8,490` pada `e5_metrics.csv` karena *re-fit* pada lingkungan eksekusi berbeda.
- Artefak:
  - `experiments/experiment6/experiment6.ipynb`: notebook ablasi `e6`.
  - `experiments/experiment6/metrics/e6_metrics.csv`: metrik lengkap 11 arm × (4 model + `avg`) + `persistence`.
  - `experiments/experiment6/metrics/e6_bootstrap.csv`: hasil *paired 14-day block bootstrap* terhadap `full_e5`.
  - `experiments/experiment6/metrics/e6_predictions.csv`: seluruh prediksi (*gitignored*).
