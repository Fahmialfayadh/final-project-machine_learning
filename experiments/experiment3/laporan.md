# Laporan Eksperimen 3 — e3 (+Temp: Rolling & Hourly Malam)

Notebook: `experiments/experiment3/experiment3.ipynb` · Evaluasi: `val` (`4.247` city-days) · Backend: **cuML (GPU)**

*Catatan: metrik utama (§1, §2, §5) berasal dari output notebook cuML (GPU); grafik evaluasi dan importance (§3–§4) berasal dari run artefak tersimpan (`XGB 3,24`, `xRFM 3,35`).*

---

## 1. Ringkasan Hasil e3

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| Ensemble Avg | **3,21** | **4,94** | **0,912** | 4.247 |
| Ensemble Blend | 3,22 | 4,96 | 0,912 | 4.247 |
| Ensemble Stack | 3,22 | 4,97 | 0,911 | 4.247 |
| XGBoost | 3,25 | 5,01 | 0,910 | 4.247 |
| Random Forest (cuML) | 3,26 | 5,07 | 0,908 | 4.247 |
| xRFM | 3,29 | 5,03 | 0,909 | 4.247 |
| Ridge | 3,32 | 5,06 | 0,908 | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Penambahan fitur temporal `e3` (*rolling mean/std* + sinyal *hourly* malam jam `21:00–23:00`) menghasilkan lompatan akurasi terbesar di antara seluruh tahap `e1`–`e4`: MAE model tunggal terbaik turun dari `3,78` (`e2`) menjadi **`3,25`** (`XGBoost`, `-14,0%` relatif terhadap `e2`), dan `Ensemble Avg` mencapai **`3,21`** (`-24,1%` vs *persistence*).
- `R²` seluruh model naik dari `0,876–0,881` (`e2`) menembus **`0,908–0,912`**.
- Pada blok OOD karhutla ([experiments/perbandingan.md](../perbandingan.md)), `Ridge` tetap unggul atas *persistence* (`9,24` vs `9,49`), sedangkan model nonlinear tetap terhambat batas ekstrapolasi level (`12,13–14,19`).

---

## 2. Spesifikasi Fitur dan Hyperparameter e3

Set fitur `e3` terdiri atas **18 fitur `e2`** + **6 fitur *rolling* `pm2_5_mean`** (*mean* dan *std* jendela `3, 7, 14` hari, `≤ t`) + **3 fitur *hourly* malam** (jam `21:00–23:00` waktu lokal dari `dataset/idn_air_quality_hourly.parquet`) = **27 fitur**. Seluruh `48.515` baris harian cocok 1:1 dengan agregasi malam; jumlah baris valid `train` tetap `38.161`, `val` `4.247`, dan `test` `4.774`.

```python
for window in (3, 7, 14):
    rolled = df.groupby("city", observed=True)["pm2_5_mean"].rolling(window)
    df[f"pm2_5_roll{window}_mean"] = rolled.mean().reset_index(level=0, drop=True)
    df[f"pm2_5_roll{window}_std"] = rolled.std().reset_index(level=0, drop=True)

hourly = pd.read_parquet(HOURLY_PATH, columns=["city", "time_local", "pm2_5"])
hourly = hourly[hourly["time_local"].dt.hour.isin([21, 22, 23])].sort_values(["city", "time_local"])
hourly["date"] = hourly["time_local"].dt.normalize()
night_agg = hourly.groupby(["city", "date"], as_index=False)["pm2_5"].agg(
    pm2_5_night_mean="mean",
    pm2_5_night_max="max",
    pm2_5_h23="last",
)
df = df.merge(night_agg, on=["city", "date"], how="left", validate="one_to_one")
```

```python
FEATURES = [
    # e1 (11 base features)
    "pm2_5_mean", "pm2_5_max", "pm10_mean",
    "carbon_monoxide_mean", "nitrogen_dioxide_mean", "sulphur_dioxide_mean",
    "ozone_mean", "dust_mean", "uv_index_mean", "latitude", "longitude",
    # e2 (5 lag + 2 diff features)
    "pm2_5_lag1", "pm2_5_lag2", "pm2_5_lag3", "pm2_5_lag7", "pm2_5_lag14",
    "pm2_5_diff1", "pm2_5_diff7",
    # e3 (6 rolling + 3 hourly night features)
    "pm2_5_roll3_mean", "pm2_5_roll3_std",
    "pm2_5_roll7_mean", "pm2_5_roll7_std",
    "pm2_5_roll14_mean", "pm2_5_roll14_std",
    "pm2_5_night_mean", "pm2_5_night_max", "pm2_5_h23",
]
```

### Parameter Terbaik Optuna (e3 — Notebook Ter-commit)

| Model | Parameter |
|---|---|
| Ridge | `alpha=24,6583` |
| Random Forest | `n_estimators=200`, `min_samples_leaf=7`, `max_features=0,6673` |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=2`, `max_leaf_size=2310`, `bandwidth=8,762`, `reg=0,000985` |

---

## 3. Perbandingan Model (RQ1)

![Perbandingan model validation e3](figures/model_comparison_val.png)
![Perbandingan model OOD test e3](figures/model_comparison_test.png)

**XGBoost**
![Evaluasi XGBoost](figures/eval_xgb.png)

**Random Forest**
![Evaluasi Random Forest](figures/eval_rf.png)

**Ridge**
![Evaluasi Ridge](figures/eval_ridge.png)

**xRFM**
![Evaluasi xRFM](figures/eval_xrfm.png)

Temuan spesifik pada `e3` (merujuk pada diagnostik `figures/eval_*.png`):
- Berbeda dari `e2` yang masih kalah tipis pada *bucket* `<10 µg/m³`, pada `e3` keempat model mengalahkan *persistence* pada rentang `<10` (`n = 1.378`: `1,59–1,79` vs `1,87`) hingga `50–100` (`n = 297`: `7,70–8,34` vs `10,95`).
- Error per kota turun merata di Pulau Jawa, namun disparitas wilayah tetap >8×: tertinggi di `Yogyakarta ±9,07–9,56`, `Jakarta ±8,13–8,63`, `Serang ±6,59–6,86`, `Bandung ±5,95–6,14`; terendah di Indonesia timur (`Ambon ±0,94–1,19`, `Sorong ±1,07–1,19`, `Jayapura ±1,07–1,17`, `Ternate ±1,11–1,37`, `Kupang ±1,23–1,34`).

---

## 4. Kontribusi Fitur e3 (RQ2)

Permutation importance (`ΔMAE`, µg/m³, `5` repetisi; dari run artefak tersimpan `figures/importance_*.png`):

| Fitur | XGBoost | Random Forest | xRFM | Ridge |
|---|---:|---:|---:|---:|
| `pm2_5_h23` | **3,97** | 1,94 | **8,42** | **7,97** |
| `pm2_5_mean` | 2,79 | **2,60** | 0,07 | 0,10 |
| `pm2_5_night_mean` | 0,10 | 0,21 | 0,52 | 4,30 |
| `pm2_5_night_max` | 0,41 | 0,14 | 0,11 | 1,83 |
| `pm2_5_roll14_mean` | 0,31 | 0,22 | 1,06 | 0,93 |
| `pm2_5_roll7_mean` | 0,17 | 0,04 | 0,07 | 0,01 |
| `pm2_5_roll3_mean` | 0,01 | 0,01 | 0,05 | 0,05 |
| `pm2_5_roll3_std` | 0,01 | 0,00 | 0,03 | 0,01 |
| `pm2_5_roll7_std` | 0,02 | 0,00 | 0,02 | −0,01 |
| `pm2_5_roll14_std` | −0,00 | 0,01 | 0,03 | 0,04 |
| `pm2_5_max` | 0,45 | 0,06 | 0,21 | 0,06 |
| `pm10_mean` | 0,10 | 0,04 | 0,16 | 0,74 |
| `nitrogen_dioxide_mean` | 0,49 | 0,04 | 0,15 | 0,08 |
| `ozone_mean` | 0,11 | 0,07 | 0,28 | 0,19 |
| `sulphur_dioxide_mean` | 0,02 | 0,04 | 0,09 | 0,06 |
| `carbon_monoxide_mean` | 0,01 | 0,01 | 0,04 | 0,02 |
| `longitude` | 0,21 | 0,09 | 0,09 | 0,00 |
| `latitude` | 0,04 | 0,03 | 0,12 | 0,01 |
| `pm2_5_lag14` | 0,04 | 0,03 | 0,09 | 0,03 |
| `pm2_5_lag7` | 0,02 | 0,00 | 0,06 | 0,08 |
| `pm2_5_lag3` | 0,03 | 0,01 | 0,03 | 0,13 |
| `pm2_5_lag1` | 0,03 | 0,01 | 0,05 | 0,08 |
| `pm2_5_lag2` | 0,01 | 0,01 | 0,05 | −0,01 |
| `pm2_5_diff1` | −0,00 | −0,00 | −0,01 | 0,00 |
| `pm2_5_diff7` | −0,00 | 0,00 | −0,00 | 0,00 |
| `dust_mean` | 0,00 | 0,00 | 0,01 | −0,00 |
| `uv_index_mean` | −0,01 | 0,00 | 0,02 | −0,00 |

![Importance XGBoost](figures/importance_xgb.png)
![Importance Random Forest](figures/importance_rf.png)
![Importance Ridge](figures/importance_ridge.png)
![Importance xRFM](figures/importance_xrfm.png)

- **Sinyal malam menjadi pembeda terbesar:** `pm2_5_h23` (jam `23:00` sebelum pergantian hari `t+1`) menempati peringkat `#1` pada `xRFM` (`8,42`), `Ridge` (`7,97`), dan `XGBoost` (`3,97`), serta `#2` pada `Random Forest` (`1,94`). Pada `Ridge`, ketiga fitur malam menempati peringkat `#1–#3`.
- **`pm2_5_roll14_mean` menyerap peran *lag*:** berkontribusi konsisten di keempat model (`0,22–1,06`), sementara kontribusi individual `lag1–lag14` menyusut ke `≤ 0,13`.
- **Volatilitas dan fitur pasif:** `roll3/7/14_std` (`≤ 0,04`), `pm2_5_diff1`, `pm2_5_diff7`, `dust_mean`, dan `uv_index_mean` (`≤ 0,02`) menunjukkan kontribusi permutation importance yang kecil.

---

## 5. Segmen Ekstrem pada Validation (RQ3)

| Segmen | XGBoost | Random Forest | Ridge | xRFM | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | **3,23** | 3,25 | 3,31 | 3,28 | 4,22 |
| RMSE `<100` (`n=4.241`) | **4,98** | 5,05 | 5,04 | 5,01 | 6,57 |
| MAE `≥100` (`n=6`) | 12,23 | 10,71 | 11,50 | **9,25** | 11,70 |
| RMSE `≥100` (`n=6`) | 13,78 | 12,82 | 13,07 | **10,87** | 14,86 |

Pada `n = 6` baris `≥100 µg/m³`, `xRFM` (`9,25` MAE), `Random Forest` (`10,71`), dan `Ridge` (`11,50`) mengungguli *persistence* (`11,70`), sementara `XGBoost` (`12,23`) sedikit di atasnya meskipun unggul secara agregat pada `<100`.

---

## 6. Kesimpulan dan Artefak

1. Penambahan fitur temporal `e3` (total `27` fitur) menurunkan MAE *validation* menjadi `3,25–3,32` untuk model tunggal (`Ensemble Avg` **`3,21`**, `-24,1%` vs *persistence*) dengan `R²` mencapai `0,908–0,912`.
2. Sinyal *hourly* malam (`pm2_5_h23`) dan baseline tren 14 hari (`pm2_5_roll14_mean`) menjadi pendorong utama perbaikan akurasi dibanding `e2`.
3. Artefak terlatih tersimpan di `experiments/experiment3/model/` (`best_rf_model_e3.pkl` berstatus *gitignored*).
