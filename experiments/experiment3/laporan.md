# Laporan Eksperimen 3 — e3 (+Temp: Rolling & Hourly Malam)

Notebook: `experiments/experiment3/experiment3.ipynb` · Evaluasi: `val` (`4.247` city-days)

> Catatan backend: notebook memakai `script/model_utils.py`. Jika cuML + GPU tersedia, Random Forest otomatis memakai `cuml.ensemble.RandomForestRegressor`; tanpa GPU otomatis fallback ke scikit-learn. Angka pada ringkasan ini berasal dari run terbaru; backend tidak tercatat pada ringkasan yang diberikan. Tabel segmen dan importance masih berasal dari run sebelumnya.

---

## 1. Ringkasan Hasil e3

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| XGBoost | **3,24** | **5,00** | **0,910** | 4.247 |
| Random Forest | 3,26 | 5,08 | 0,907 | 4.247 |
| Ridge | 3,32 | 5,06 | 0,908 | 4.247 |
| xRFM | 3,35 | 5,08 | 0,907 | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Penambahan fitur temporal `e3` (rolling mean/std + sinyal hourly malam 21–23) menghasilkan lompatan performa sangat besar dibanding `e2`: MAE turun dari `3,79–3,85` menjadi **`3,24–3,35`** (`-12,5%` sampai `-14,5%` dibanding `e2`) dan R² naik dari `0,875–0,877` menjadi **`0,907–0,910`**.
- Keempat model mengalahkan persistence dengan margin **`-20,8%` sampai `-23,4%` MAE** (lebih dari dua kali lipat margin `e2` yang `-9,0%` sampai `-10,4%`).
- **XGBoost** unggul tipis di seluruh metrik keseluruhan (`MAE 3,24` · `RMSE 5,00` · `R² 0,910`), diikuti ketat oleh Random Forest (`3,26`), Ridge (`3,32`), dan xRFM (`3,35`).
- Pada segmen ekstrem `≥100 µg/m³` (`n=6`), **seluruh keempat model** kini mengalahkan persistence (`11,70` MAE), dengan **xRFM** paling tahan (`9,56` MAE · `11,80` RMSE) diikuti Random Forest (`10,03` MAE · `12,14` RMSE).

---

## 2. Feature Engineering & Snapshot Kode (Siap Copas ke e4)

Tambahan fitur di `e3` mencakup **18 fitur `e2`** + **6 fitur rolling `pm2_5_mean`** (`mean` & `std` window `3, 7, 14` hari, `≤ t`) + **3 fitur hourly malam** (jam `21–23` waktu lokal dari `idn_air_quality_hourly.parquet`) = **27 fitur**.

### Snapshot Cell Feature Engineering (Section 2 — sebelum split)

```python
# implementasi experiment 2: lag pm2_5_mean (1, 2, 3, 7, 14) + lag diff (1, 7)
for lag in (1, 2, 3, 7, 14):
    df[f"pm2_5_lag{lag}"] = df.groupby("city", observed=True)["pm2_5_mean"].shift(lag)

df["pm2_5_diff1"] = df["pm2_5_mean"] - df["pm2_5_lag1"]
df["pm2_5_diff7"] = df["pm2_5_mean"] - df["pm2_5_lag7"]

# implementasi experiment 3: rolling mean/std (3, 7, 14) + hourly malam (jam 21-23)
for window in (3, 7, 14):
    rolled = df.groupby("city", observed=True)["pm2_5_mean"].rolling(window)
    df[f"pm2_5_roll{window}_mean"] = rolled.mean().reset_index(level=0, drop=True)
    df[f"pm2_5_roll{window}_std"] = rolled.std().reset_index(level=0, drop=True)

hourly = pd.read_parquet(HOURLY_PATH, columns=["city", "time_local", "pm2_5"])
hourly = hourly[hourly["time_local"].dt.hour.isin([21, 22, 23])].sort_values(["city", "time_local"])
hourly["date"] = hourly["time_local"].dt.normalize()
night_agg = (
    hourly.groupby(["city", "date"], as_index=False)["pm2_5"]
    .agg(
        pm2_5_night_mean="mean",
        pm2_5_night_max="max",
        pm2_5_h23="last",
    )
)
df = df.merge(night_agg, on=["city", "date"], how="left", validate="one_to_one")
```

### Snapshot `FEATURES` (Section 5)

```python
FEATURES = [
    # e1 (11 base features)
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
    # e2 (7 lag & diff features)
    "pm2_5_lag1",
    "pm2_5_lag2",
    "pm2_5_lag3",
    "pm2_5_lag7",
    "pm2_5_lag14",
    "pm2_5_diff1",
    "pm2_5_diff7",
    # e3 (6 rolling + 3 hourly night features)
    "pm2_5_roll3_mean",
    "pm2_5_roll3_std",
    "pm2_5_roll7_mean",
    "pm2_5_roll7_std",
    "pm2_5_roll14_mean",
    "pm2_5_roll14_std",
    "pm2_5_night_mean",
    "pm2_5_night_max",
    "pm2_5_h23",
]
```

*Catatan untuk `e4`: `frame` train valid tetap berisi `38.161` baris setelah `dropna` (`434` baris awal lag/rolling dibuang), sedangkan `val` (`4.247`) dan `test` (`4.774`) punya `0` NaN. Seluruh `48.515` baris harian cocok 1:1 dengan agregasi hourly jam 21–23.*

### Parameter Terbaik Optuna (Khusus e3)

| Model | Parameter |
|---|---|
| Ridge | `alpha=24,6583` |
| Random Forest | `n_estimators=400`, `min_samples_leaf=6`, `max_features=0,7283` *(7 trials selesai dalam batas timeout 1.800 dtk)* |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=1`, `max_leaf_size=2.303`, `bandwidth=21,855`, `reg=0,01102` |

---

## 3. Perbandingan Model (RQ1)

![Perbandingan MAE antar model](figures/comparison_mae.png)

**XGBoost**
![Evaluasi XGBoost](figures/eval_xgb.png)

**Random Forest**
![Evaluasi Random Forest](figures/eval_rf.png)

**Ridge**
![Evaluasi Ridge](figures/eval_ridge.png)

**xRFM**
![Evaluasi xRFM](figures/eval_xrfm.png)

Temuan spesifik pada `e3`:
- Berbeda dengan `e2` (yang masih kalah tipis dari persistence di bucket `<10`), pada `e3` **keempat model mengalahkan persistence di seluruh 6 bucket** — termasuk `<10` (`n=1.378`: `1,59–1,79` vs `1,87`) hingga `50–100` (`n=297`: `7,70–8,34` vs `10,95`) dan `≥100` (`n=6`: `9,56–11,66` vs `11,70`).
- Error per kota turun merata di kota-kota tinggi Jawa, meski disparitas wilayah tetap >8×: tertinggi di `Yogyakarta ±9,07–9,56`, `Jakarta ±8,13–8,63`, `Serang ±6,59–6,86`, `Bandung ±5,95–6,14`; terendah di Indonesia timur (`Ambon ±0,94–1,19`, `Sorong ±1,07–1,19`, `Jayapura ±1,07–1,17`, `Ternate ±1,11–1,37`, `Kupang ±1,23–1,34`).

---

## 4. Kontribusi Fitur e3 (RQ2)

Permutation importance (`ΔMAE`, µg/m³, `5` repeat):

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

- **Sinyal hourly malam (`pm2_5_h23`, `pm2_5_night_mean`, `pm2_5_night_max`) menjadi pembeda terbesar di `e3`**: `pm2_5_h23` (jam 23:00 tepat sebelum hari `t+1`) langsung menjadi fitur `#1` di xRFM (`8,42`), Ridge (`7,97`), dan XGBoost (`3,97`), serta `#2` di Random Forest (`1,94`). Di Ridge, tiga fitur malam menempati posisi `#1–#3` sekaligus.
- **Kontribusi rolling mean 14 hari (`pm2_5_roll14_mean`)**: konsisten terpakai di seluruh model (`1,06` di xRFM, `0,93` di Ridge, `0,31` di XGBoost, `0,22` di RF), sekaligus menyerap sebagian besar sinyal dari fitur lag individual `e2` (`lag1–lag14` yang kini turun ke `≤0,13`).
- **Rolling std (`roll3/7/14_std`)**: kontribusi permutation importance relatif kecil (`≤0,04`) di semua model, kemungkinan karena sebagian besar sinyal volatilitas/puncak sudah terwakili oleh kombinasi `pm2_5_h23`, `pm2_5_night_max`, `pm2_5_max`, dan `pm2_5_mean`.
- **`pm2_5_diff1`, `pm2_5_diff7`, `dust_mean`, `uv_index_mean`**: tetap mendekati nol (`≤0,02`) di keempat model.

---

## 5. Segmen Ekstrem pada Validation (RQ3)

| Segmen | XGBoost | Random Forest | Ridge | xRFM | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | **3,23** | 3,25 | 3,31 | 3,34 | 4,22 |
| RMSE `<100` (`n=4.241`) | **4,98** | 5,06 | 5,04 | 5,06 | 6,57 |
| MAE `≥100` (`n=6`) | 11,66 | 10,03 | 11,50 | **9,56** | 11,70 |
| RMSE `≥100` (`n=6`) | 13,19 | 12,14 | 13,07 | **11,80** | 14,86 |

---

## 6. Kesimpulan e3

1. Penambahan fitur temporal `e3` (rolling `3, 7, 14` hari + hourly malam `21–23`, total `27` fitur) menurunkan MAE secara drastis dari `3,79–3,85` (`e2`) menjadi **`3,24–3,35`** (margin **`-20,8%` sampai `-23,4%`** atas persistence, R² menembus `0,907–0,910`).
2. **Sinyal hourly malam — terutama `pm2_5_h23`** — adalah pendorong utama perbaikan ini, diikuti **`pm2_5_roll14_mean`** sebagai baseline tren 2 mingguan.
3. **XGBoost** menjadi model terbaik secara keseluruhan (`MAE 3,24` · `RMSE 5,00` · `R² 0,910`), sedangkan **xRFM** tetap paling tangguh pada segmen ekstrem `≥100 µg/m³` (`MAE 9,56` · `RMSE 11,80`).
4. Seluruh artefak terlatih tersimpan di `experiments/experiment3/model/` (`best_xgb_model_e3.pkl`, `best_rf_model_e3.pkl`, `best_ridge_model_e3.pkl`, dan `best_xrfm_model_e3.pkl` yang sudah diserialisasi ke CPU). *(Catatan: `best_rf_model_e3.pkl` berukuran ~185 MB; pertimbangkan menambahkan ke `.gitignore` sebelum push ke GitHub seperti `best_rf_model_e2.pkl`.)*
