# Laporan Eksperimen 4 — e4 (+Ctx: City Encoding & Calendar)

Notebook: `experiments/experiment4/experiment4.ipynb` · Evaluasi: `val` (`4.247` city-days) & `test` OOD (`4.774` city-days) · Backend: **cuML (GPU)**

*Catatan: metrik utama (§1, §2, §5) berasal dari output notebook cuML (GPU); grafik evaluasi dan importance (§3–§4) berasal dari run artefak tersimpan (`RF 3,24`, `xRFM 3,31`).*

---

## 1. Ringkasan Hasil e4

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| Ensemble Avg | **3,19** | **4,90** | **0,914** | 4.247 |
| Ensemble Blend | 3,20 | 4,91 | 0,913 | 4.247 |
| Ensemble Stack | 3,20 | 4,92 | 0,913 | 4.247 |
| XGBoost | 3,21 | 4,94 | 0,912 | 4.247 |
| Random Forest (cuML) | 3,22 | 5,00 | 0,910 | 4.247 |
| xRFM | 3,29 | 5,00 | 0,910 | 4.247 |
| Ridge | 3,29 | 5,04 | 0,909 | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Penambahan fitur konteks `e4` (*city target encoding* + 7 fitur kalender `t+1`, total **35 fitur**) menurunkan MAE tipis dan konsisten dibanding `e3`: `XGBoost` `3,25 → 3,21`, `Random Forest` `3,26 → 3,22`, `Ridge` `3,32 → 3,29`, serta `Ensemble Avg` `3,21 → 3,19` (`-24,6%` vs *persistence*, `R² 0,914`).
- `XGBoost` (`3,21` MAE, `4,94` RMSE, `0,912` R²) tetap menjadi model tunggal terbaik pada kondisi *in-distribution*, diikuti rapat oleh `Random Forest` (`3,22`).
- Pengaruh tambahan `e4` bertumpu pada `city_target_enc` (*train-only*), sedangkan tujuh fitur kalender memiliki *permutation importance* mendekati nol (`|ΔMAE| ≤ 0,01`).

---

## 2. Spesifikasi Fitur dan Hyperparameter e4

`e4` = **27 fitur `e3`** + **1 fitur `city_target_enc`** (*mean* target per kota dihitung hanya pada `train`, *anti-leakage*) + **7 fitur kalender tanggal target `t+1`** = **35 fitur**. Encoding kota dipetakan dari 31 kota pada blok `train` (global mean `19,087`) ke seluruh split dengan `0` nilai hilang; jumlah baris valid tetap `train = 38.161`, `val = 4.247`, dan `test = 4.774`.

```python
# Calendar features pada tanggal target (t+1) — bukan leakage
_td = df[TARGET_DATE_COL]
df["cal_day_of_week"] = _td.dt.dayofweek
df["cal_month"] = _td.dt.month
df["cal_day_of_year"] = _td.dt.dayofyear
df["cal_dow_sin"] = np.sin(2 * np.pi * df["cal_day_of_week"] / 7)
df["cal_dow_cos"] = np.cos(2 * np.pi * df["cal_day_of_week"] / 7)
df["cal_month_sin"] = np.sin(2 * np.pi * df["cal_month"] / 12)
df["cal_month_cos"] = np.cos(2 * np.pi * df["cal_month"] / 12)

# Target encoding kota — fit hanya pada blok train (setelah split ditetapkan)
city_enc = df.loc[df["split"] == "train"].groupby("city", observed=True)[TARGET_NAME].mean()
global_enc = df.loc[df["split"] == "train", TARGET_NAME].mean()
df["city_target_enc"] = df["city"].map(city_enc).fillna(global_enc)
```

```python
FEATURES = [
    # e1 (11 base) + e2 (7 lag/diff) + e3 (9 rolling/night)
    "pm2_5_mean", "pm2_5_max", "pm10_mean",
    "carbon_monoxide_mean", "nitrogen_dioxide_mean", "sulphur_dioxide_mean",
    "ozone_mean", "dust_mean", "uv_index_mean", "latitude", "longitude",
    "pm2_5_lag1", "pm2_5_lag2", "pm2_5_lag3", "pm2_5_lag7", "pm2_5_lag14",
    "pm2_5_diff1", "pm2_5_diff7",
    "pm2_5_roll3_mean", "pm2_5_roll3_std",
    "pm2_5_roll7_mean", "pm2_5_roll7_std",
    "pm2_5_roll14_mean", "pm2_5_roll14_std",
    "pm2_5_night_mean", "pm2_5_night_max", "pm2_5_h23",
    # e4 (1 city target encoding + 7 calendar t+1)
    "city_target_enc",
    "cal_day_of_week", "cal_month", "cal_day_of_year",
    "cal_dow_sin", "cal_dow_cos", "cal_month_sin", "cal_month_cos",
]
```

### Parameter Terbaik Optuna (e4)

| Model | Parameter |
|---|---|
| Ridge | `alpha=24,6583` |
| Random Forest | `n_estimators=600`, `min_samples_leaf=5`, `max_features=0,4273` |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=2`, `max_leaf_size=2310`, `bandwidth=8,762`, `reg=0,000985` |

---

## 3. Perbandingan Model (RQ1)

![Perbandingan model validation e4](figures/model_comparison_val.png)
![Perbandingan model OOD test e4](figures/model_comparison_test.png)

**XGBoost**
![Evaluasi XGBoost](figures/eval_xgb.png)

**Random Forest**
![Evaluasi Random Forest](figures/eval_rf.png)

**Ridge**
![Evaluasi Ridge](figures/eval_ridge.png)

**xRFM**
![Evaluasi xRFM](figures/eval_xrfm.png)

Temuan spesifik pada `e4` (merujuk pada diagnostik `figures/eval_*.png`):
- Keempat model mengalahkan *persistence* di seluruh 6 *bucket* konsentrasi (`<10` hingga `50–100 µg/m³` pada `n = 1.378` s.d. `n = 297`, serta seluruhnya lebih rendah pada `≥100` dengan `n = 6`).
- Disparitas error antar kota tetap >8× mengikuti skala polusi lokal: tertinggi di `Yogyakarta 9,05–9,55`, `Jakarta 7,87–8,48`, `Serang 6,56–6,80`, `Bandung 5,91–6,10`; terendah di Indonesia timur (`Ambon 0,93–1,06`, `Sorong 1,07–1,13`, `Jayapura 1,07–1,12`, `Ternate 1,12–1,32`, `Kupang 1,18–1,31`).

---

## 4. Kontribusi Fitur e4 (RQ2)

Permutation importance (`ΔMAE`, µg/m³, `5` repetisi; dari run artefak tersimpan `figures/importance_*.png`):

| Fitur | XGBoost | Random Forest | xRFM | Ridge |
|---|---:|---:|---:|---:|
| `pm2_5_h23` | **4,01** | **1,55** | **6,58** | **7,98** |
| `pm2_5_night_mean` | 0,06 | 0,46 | 0,42 | **4,44** |
| `pm2_5_mean` | **2,92** | **1,35** | 0,08 | 0,11 |
| `pm2_5_night_max` | 0,44 | 0,40 | 0,16 | 1,88 |
| `pm2_5_roll14_mean` | 0,28 | 0,12 | 0,49 | 0,78 |
| `pm10_mean` | 0,09 | 0,04 | 0,18 | 0,65 |
| `pm2_5_max` | 0,36 | 0,08 | 0,09 | 0,06 |
| `nitrogen_dioxide_mean` | 0,33 | 0,02 | 0,14 | 0,06 |
| `ozone_mean` | 0,10 | 0,05 | 0,23 | 0,19 |
| `longitude` | 0,22 | 0,04 | 0,03 | −0,00 |
| **`city_target_enc` (e4)** | **0,15** | **0,11** | **0,22** | **0,06** |
| `pm2_5_lag3` | 0,02 | 0,01 | 0,03 | 0,12 |
| `pm2_5_roll7_mean` | 0,10 | 0,04 | 0,04 | 0,03 |
| `pm2_5_lag1` | 0,00 | 0,00 | 0,08 | 0,09 |
| `pm2_5_lag7` | 0,00 | 0,00 | 0,06 | 0,08 |
| `carbon_monoxide_mean` | 0,01 | 0,01 | 0,06 | 0,01 |
| `latitude` | 0,03 | 0,02 | 0,06 | 0,00 |
| `pm2_5_roll14_std` | 0,00 | 0,01 | 0,06 | 0,04 |
| `pm2_5_roll3_mean` | 0,05 | 0,04 | 0,06 | 0,05 |
| `pm2_5_lag14` | 0,04 | 0,02 | 0,06 | 0,02 |
| `sulphur_dioxide_mean` | 0,03 | 0,02 | 0,03 | 0,04 |
| `pm2_5_lag2` | 0,01 | 0,01 | 0,04 | −0,00 |
| `pm2_5_roll3_std` | 0,00 | 0,00 | 0,02 | 0,01 |
| `pm2_5_roll7_std` | 0,01 | 0,00 | −0,01 | −0,00 |
| `cal_month_cos` | −0,00 | −0,00 | 0,01 | −0,01 |
| `uv_index_mean` | −0,00 | 0,00 | 0,01 | −0,00 |
| `pm2_5_diff7` | −0,00 | 0,00 | −0,00 | 0,01 |
| `cal_day_of_year` | −0,00 | −0,00 | −0,01 | 0,01 |
| `dust_mean` | 0,00 | 0,00 | 0,01 | −0,00 |
| `pm2_5_diff1` | −0,00 | −0,00 | −0,00 | 0,00 |
| `cal_dow_sin` | −0,00 | −0,00 | 0,00 | 0,00 |
| `cal_month_sin` | 0,00 | −0,00 | −0,00 | 0,00 |
| `cal_day_of_week` | −0,00 | −0,00 | 0,00 | 0,00 |
| `cal_dow_cos` | −0,00 | −0,00 | −0,01 | −0,00 |
| `cal_month` | −0,00 | −0,00 | −0,01 | −0,01 |

![Importance XGBoost](figures/importance_xgb.png)
![Importance Random Forest](figures/importance_rf.png)
![Importance Ridge](figures/importance_ridge.png)
![Importance xRFM](figures/importance_xrfm.png)

- **`pm2_5_h23`** tetap menjadi prediktor nomor satu di seluruh model (`4,01` XGB · `1,55` RF · `6,58` xRFM · `7,98` Ridge).
- **`city_target_enc`** berkontribusi positif kecil namun konsisten di keempat model (`0,06–0,22`), menyediakan baseline level per kota melampaui koordinat `latitude`/`longitude`.
- **Ketujuh fitur kalender (`cal_*`)** memiliki `|ΔMAE| ≤ 0,01` di keempat model; pola temporal harian/mingguan sudah tertangkap oleh *lag* dan *rolling* dari `e2`–`e3`.

---

## 5. Segmen Ekstrem pada Validation (RQ3)

| Segmen | XGBoost | Random Forest | Ridge | xRFM | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | **3,20** | 3,21 | 3,28 | 3,28 | 4,22 |
| RMSE `<100` (`n=4.241`) | **4,92** | 4,98 | 5,02 | 4,99 | 6,57 |
| MAE `≥100` (`n=6`) | 11,65 | 10,50 | 11,51 | **8,98** | 11,70 |
| RMSE `≥100` (`n=6`) | 13,08 | 12,75 | 13,07 | **10,66** | 14,86 |

---

## 6. OOD Karhutla (`test`, `n = 4.774`)

Evaluasi terpusat pada blok *OOD test* (`2026-06-15`–`2026-11-15`) dari `experiments/OOD/ood_benchmark.ipynb` (MAE, µg/m³):

| Model | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|
| Persistence | 9,49 | 9,49 | 9,49 | 9,49 |
| **Ridge** | **9,30** | **9,17** | **9,24** | **9,26** |
| Random Forest | 13,42 | 12,93 | 12,22 | 12,18 |
| XGBoost | 13,10 | 12,75 | 12,13 | 12,13 |
| xRFM | 15,33 | 14,80 | 14,19 | 14,62 |
| Ensemble Avg | 12,14 | 11,67 | 11,61 | 11,70 |
| Ensemble Blend | 11,91 | 10,71 | 10,75 | 10,88 |
| Ensemble Stack | 11,16 | 9,92 | 10,63 | 10,76 |

- **`Ridge` menjadi satu-satunya model `e1`–`e4` yang mengalahkan *persistence*** pada blok OOD (`9,17–9,30` vs `9,49`), sedangkan seluruh model nonlinear kolaps (`12,13–15,33`) karena prediksi tertahan di bawah maksimum target latih (`278,13 µg/m³`).
- **OOF *ensemble* tidak memperbaiki *drift*** karena bobotnya dipelajari pada data *in-distribution* yang mengandalkan model nonlinear. Temuan inilah yang menjadi landasan perancangan eksperimen representasi residual `e5`.

---

## 7. Kesimpulan dan Artefak

1. `e4` mencapai performa *in-distribution* terbaik sepanjang eksperimen (`Ensemble Avg`: MAE **`3,19`**, RMSE `4,90`, `R² 0,914`, `-24,6%` vs *persistence*; model tunggal terbaik `XGBoost` `3,21`).
2. `city_target_enc` menjadi satu-satunya tambahan `e4` yang berkontribusi positif konsisten, sementara fitur kalender `t+1` tidak memberi nilai tambah terukur.
3. Pada OOD karhutla, seluruh model nonlinear absolut `e1`–`e4` gagal mengekstrapolasi; hanya `Ridge` (`9,26`) yang tipis mengungguli *persistence* (`9,49`).
4. Artefak tersimpan di `experiments/experiment4/model/` (`best_rf_model_e4.pkl` ~321 MB berada di `.gitignore`) dan visualisasi di `experiments/experiment4/figures/`.
