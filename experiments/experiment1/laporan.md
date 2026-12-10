# Laporan Eksperimen 1 — e1 (Base Features)

Notebook: `experiments/experiment1/experiment1.ipynb` · Evaluasi: `val` (`4.247` city-days) · Backend: **cuML (GPU)**

---

## 1. Ringkasan Hasil e1

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| Ensemble Avg | **3,83** | **5,88** | **0,876** | 4.247 |
| Ensemble Blend | 3,83 | 5,90 | 0,875 | 4.247 |
| Random Forest | 3,84 | 5,97 | 0,872 | 4.247 |
| XGBoost | 3,86 | 5,98 | 0,871 | 4.247 |
| xRFM | 3,92 | 6,05 | 0,868 | 4.247 |
| Ensemble Stack | 3,94 | 6,11 | 0,866 | 4.247 |
| Ridge | 4,02 | 6,08 | 0,867 | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Keempat model pada set fitur dasar `e1` mengalahkan *persistence baseline* (`-5,0%` hingga `-9,2%` MAE); `Ensemble Avg` mencapai penurunan `-9,5%` (`3,83` vs `4,23`).
- Model berbasis pohon keputusan (`Random Forest` `3,84`, `XGBoost` `3,86`) mengungguli `xRFM` (`3,92`) dan `Ridge` (`4,02`) pada set fitur dasar tanpa *lag*.
- Pada blok *test* OOD karhutla (`n = 4.774`, lihat [experiments/perbandingan.md](../perbandingan.md)), hanya `Ridge` (`9,30`) yang mengungguli *persistence* (`9,49`), sedangkan model nonlinear mengalami penurunan performa akibat keterbatasan ekstrapolasi (`13,10–15,33`).

---

## 2. Spesifikasi Fitur dan Hyperparameter e1

Fitur input `e1` terdiri atas **9 fitur polutan & meteorologi harian** (`≤ t`) dan **2 koordinat geografis** (`latitude`, `longitude`), total **11 fitur** tanpa *lag* maupun *rolling statistics*.

```python
FEATURES = [
    "pm2_5_mean",
    "pm2_5_max",
    "pm10_mean",
    "carbon_monoxide_mean",
    "nitrogen_dioxide_mean",
    "sulphur_dioxide_mean",
    "ozone_mean",
    "dust_mean",
    "uv_index_mean",
    "latitude",
    "longitude",
]
```

**Split kronologis (seragam untuk 31 kota, gap 14 hari):**
- **Train:** `2022-08-05` – `2025-12-31` (`38.595` baris valid, karena `e1` tidak memerlukan *warm-up* jendela *lag/rolling*).
- **Validation (*in-distribution*):** `2026-01-15` – `2026-05-31` (`4.247` baris, max `110,27 µg/m³`). Evaluasi *drift* karhutla dilakukan terpisah pada blok *OOD test* (`2026-06-15` – `2026-11-15`).

### Parameter Terbaik Optuna (e1)

| Model | Parameter |
|---|---|
| Ridge | `alpha=58,7131` |
| Random Forest | `n_estimators=400`, `min_samples_leaf=12`, `max_features=0,3325` |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=2`, `max_leaf_size=2310`, `bandwidth=8,762`, `reg=0,000985` |

---

## 3. Perbandingan Model (RQ1)

![Perbandingan model validation e1](figures/model_comparison_val.png)
![Perbandingan model OOD test e1](figures/model_comparison_test.png)

**XGBoost**
![Evaluasi XGBoost](figures/eval_xgb.png)

**Random Forest**
![Evaluasi Random Forest](figures/eval_rf.png)

**xRFM**
![Evaluasi xRFM](figures/eval_xrfm.png)

**Ridge**
![Evaluasi Ridge](figures/eval_ridge.png)

Temuan spesifik pada `e1`:
- **Keunggulan model pohon pada fitur dasar:** `Random Forest` dan `XGBoost` menangkap interaksi nonlinear antara polutan harian (`pm2_5_mean`, `pm2_5_max`, `pm10_mean`, gas pendamping) dan lokasi geografis tanpa memerlukan memori *lag*.
- **Keterbatasan model linear:** `Ridge` mencatat MAE tertinggi di antara keempat model (`4,02`), menunjukkan hubungan fitur dasar terhadap target hari berikutnya bersifat nonlinear sebelum informasi *lag* ditambahkan pada `e2`.

---

## 4. Kontribusi Fitur e1 (RQ2)

![Importance XGBoost](figures/importance_xgb.png)
![Importance Random Forest](figures/importance_rf.png)
![Importance xRFM](figures/importance_xrfm.png)
![Importance Ridge](figures/importance_ridge.png)

- **`pm2_5_mean` dan `pm2_5_max`** menjadi dua fitur paling dominan di seluruh model (`ΔMAE` `5,32`/`1,91` di Ridge, `3,03`/`2,06` di Random Forest, `6,11`/`1,83` di XGBoost, serta `3,33`/`3,23` di xRFM).
- **`pm10_mean`** memberi kontribusi moderat pada Random Forest (`0,41`) dan xRFM (`0,56`).
- **Koordinat geografis (`latitude`, `longitude`)** membantu membedakan profil polusi dasar antar kota, paling terlihat pada `xRFM` (`longitude 0,66`, `latitude 0,51`).

---

## 5. Segmen Ekstrem pada Validation (RQ3)

| Segmen | XGBoost | Random Forest | xRFM | Ridge | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | 3,84 | **3,82** | 3,90 | 4,01 | 4,22 |
| RMSE `<100` (`n=4.241`) | **5,94** | **5,94** | 6,03 | 6,05 | 6,57 |
| MAE `≥100` (`n=6`) | 15,70 | 14,83 | **13,91** | 15,21 | 11,70 |
| RMSE `≥100` (`n=6`) | 18,35 | 18,26 | **15,48** | 16,51 | 14,86 |

Pada `n = 6` baris `≥100 µg/m³` di blok `validation`, keempat model belum mengungguli *persistence* (`11,70` MAE); `xRFM` mencatatkan galat paling mendekati (`13,91`).

---

## 6. Kesimpulan dan Artefak

1. Set fitur dasar `e1` (11 fitur) menurunkan MAE *validation* hingga `3,83` (`Ensemble Avg`, `-9,5%` vs *persistence* `4,23`), dengan `Random Forest` (`3,84`) dan `XGBoost` (`3,86`) sebagai model tunggal terbaik.
2. Absennya informasi historis (*lag*, *rolling*) membatasi performa pada segmen ekstrem `≥100 µg/m³` maupun akurasi `Ridge`, yang menjadi motivasi penambahan fitur historis pada `e2` dan `e3`.
3. Artefak terlatih tersimpan di `experiments/experiment1/model/` (`best_rf_model_e1.pkl` berstatus *gitignored* karena ukuran >100 MB).
