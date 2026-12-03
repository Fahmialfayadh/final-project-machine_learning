# Laporan Eksperimen 2 — e2 (+Lag)

Notebook: `experiments/experiment2/experiment2.ipynb` · Evaluasi: `val` (`4.247` city-days)

---

## 1. Ringkasan Hasil e2

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| XGBoost | **3,79** | 5,86 | 0,876 | 4.247 |
| Random Forest | 3,80 | 5,88 | 0,876 | 4.247 |
| xRFM | 3,83 | 5,91 | 0,875 | 4.247 |
| Ridge | 3,85 | **5,84** | **0,877** | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Keempat model mengalahkan persistence (`-9,0%` sampai `-10,4%` MAE), dan secara praktis setara (`selisih 0,06 MAE`).
- Penambahan `pm2_5_max` dan gas polutan lengkap (`NO₂`, `SO₂`, `O₃`) mendorong perbaikan besar dibanding uji awal 12 fitur (`3,91–3,97` → `3,79–3,85` MAE).
- Pada segmen ekstrem `≥100 µg/m³` (`n=6`), hanya xRFM (`10,84` MAE) yang mengalahkan persistence (`11,70` MAE).

---

## 2. Feature Engineering & Snapshot Kode (Siap Copas ke e3 / e4)

Tambahan fitur di `e2` mencakup **11 fitur base `e1`** + **5 lag `pm2_5_mean`** (`1, 2, 3, 7, 14` hari) + **2 selisih lag** (`diff1`, `diff7`) = **18 fitur**.

### Snapshot Cell Feature Engineering (Section 2 — sebelum split)

```python
# implementasi experiment 2: lag pm2_5_mean (1, 2, 3, 7, 14) + lag diff (1, 7)
for lag in (1, 2, 3, 7, 14):
    df[f"pm2_5_lag{lag}"] = df.groupby("city", observed=True)["pm2_5_mean"].shift(lag)

df["pm2_5_diff1"] = df["pm2_5_mean"] - df["pm2_5_lag1"]
df["pm2_5_diff7"] = df["pm2_5_mean"] - df["pm2_5_lag7"]
```

### Snapshot `FEATURES` (Section 5)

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
    "pm2_5_lag1",
    "pm2_5_lag2",
    "pm2_5_lag3",
    "pm2_5_lag7",
    "pm2_5_lag14",
    "pm2_5_diff1",
    "pm2_5_diff7",
]
```

*Catatan untuk `e3`/`e4`: `frame` train valid berisi `38.161` baris setelah `dropna` (`434` baris awal lag dibuang), sedangkan `val` (`4.247`) dan `test` (`4.774`) punya `0` NaN.*

### Parameter Terbaik Optuna (Khusus e2)

| Model | Parameter |
|---|---|
| Ridge | `alpha=506,1577` |
| Random Forest | `n_estimators=400`, `min_samples_leaf=4`, `max_features=0,4092` |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=1`, `max_leaf_size=2.303`, `bandwidth=21,855`, `reg=0,01102` |

---

## 3. Perbandingan Model (RQ1)

![Perbandingan MAE antar model](figures/comparison_mae.png)

**XGBoost**
![Evaluasi XGBoost](figures/eval_xgb.png)

**Random Forest**
![Evaluasi Random Forest](figures/eval_rf.png)

**xRFM**
![Evaluasi xRFM](figures/eval_xrfm.png)

**Ridge**
![Evaluasi Ridge](figures/eval_ridge.png)

Temuan spesifik pada `e2`:
- Model kalah tipis dari persistence di bucket `<10` (`n=1.378`: ~`2,0` vs ~`1,85`), lalu unggul konsisten di `10–100 µg/m³` (`50–100`, `n=297`: `9,1–9,9` vs `10,9`).
- Error per kota tetap timpang >7×: tertinggi di Jawa (`Yogyakarta ±10,7–11,1`, `Jakarta ±9,6–10,0`, `Bandung ±7,5–8,0`, `Serang ±7,4–7,9`, `Surabaya ±7,2–7,9`), terendah di Indonesia timur (`Ambon ±1,0–1,1`, `Jayapura ±1,2–1,3`, `Sorong ±1,2–1,4`, `Kupang ±1,3–1,4`, `Ternate ±1,3–1,5`).

---

## 4. Kontribusi Fitur e2 (RQ2)

Permutation importance (`ΔMAE`, µg/m³, `5` repeat):

| Fitur | XGBoost | Random Forest | xRFM | Ridge |
|---|---:|---:|---:|---:|
| `pm2_5_mean` | **5,53** | **3,57** | 0,52 | 0,95 |
| `pm2_5_max` | 1,89 | 1,90 | **3,15** | **1,83** |
| `pm10_mean` | 0,05 | 0,32 | 0,24 | 0,19 |
| `nitrogen_dioxide_mean` | 0,17 | 0,04 | 0,12 | 0,07 |
| `carbon_monoxide_mean` | 0,06 | 0,02 | 0,10 | 0,13 |
| `sulphur_dioxide_mean` | 0,04 | 0,03 | 0,07 | 0,09 |
| `ozone_mean` | 0,04 | 0,04 | 0,13 | 0,04 |
| `uv_index_mean` | 0,02 | 0,01 | 0,02 | −0,00 |
| `dust_mean` | −0,00 | −0,00 | 0,01 | −0,00 |
| `longitude` | 0,06 | 0,04 | 0,33 | 0,01 |
| `latitude` | 0,04 | 0,01 | 0,25 | 0,00 |
| `pm2_5_lag1` | 0,07 | 0,03 | 0,33 | 0,65 |
| `pm2_5_lag2` | 0,02 | 0,03 | 0,15 | 0,17 |
| `pm2_5_lag3` | 0,11 | 0,04 | 0,10 | 0,23 |
| `pm2_5_lag7` | 0,13 | 0,07 | 0,41 | 0,72 |
| `pm2_5_lag14` | 0,12 | 0,09 | 0,18 | 0,27 |
| `pm2_5_diff1` | 0,01 | 0,01 | 0,17 | 0,28 |
| `pm2_5_diff7` | −0,00 | −0,00 | 0,02 | 0,06 |

![Importance XGBoost](figures/importance_xgb.png)
![Importance Random Forest](figures/importance_rf.png)
![Importance xRFM](figures/importance_xrfm.png)
![Importance Ridge](figures/importance_ridge.png)

- **`pm2_5_max` dominan**: langsung menempati posisi `#1` di xRFM (`3,15`) dan Ridge (`1,83`), serta `#2` di XGBoost (`1,89`) dan RF (`1,90`).
- **Kontribusi lag**: paling terasa di Ridge (`lag7` `0,72`, `lag1` `0,65`, `lag14` `0,27`, `lag3` `0,23`) dan xRFM (`lag7` `0,41`, `lag1` `0,33`).
- **`pm2_5_diff1` & `pm2_5_diff7`**: terbaca hampir `0` pada permutation importance XGBoost/RF (`0,01` / `−0,00`) karena bersifat kolinear langsung dengan `pm2_5_mean`, `lag1`, dan `lag7` yang masih utuh saat diacak; di Ridge (`diff1` `0,28`) dan xRFM (`diff1` `0,17`) tetap terpakai. Untuk `e3`/`e4`, fitur `diff` bisa dipertahankan atau dilepas tanpa efek berarti pada tree model.
- **`uv_index_mean` & `dust_mean`**: kontribusi praktis nol (`≤0,02`) di keempat model.

---

## 5. Segmen Ekstrem pada Validation (RQ3)

| Segmen | XGBoost | Random Forest | xRFM | Ridge | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | **3,77** | 3,78 | 3,82 | 3,83 | 4,22 |
| RMSE `<100` (`n=4.241`) | 5,82 | 5,85 | 5,89 | **5,80** | 6,57 |
| MAE `≥100` (`n=6`) | 15,57 | 17,18 | **10,84** | 18,02 | 11,70 |
| RMSE `≥100` (`n=6`) | 19,41 | 18,89 | **12,65** | 18,88 | 14,86 |

---

## 6. Kesimpulan e2

1. Melengkapi `e2` dengan seluruh 11 fitur base `e1` + lag (`18` fitur) menurunkan MAE ke `3,79–3,85` (margin `9,0%–10,4%` atas persistence), dengan `pm2_5_max` sebagai pembeda terbesar.
2. Keempat model setara secara keseluruhan (`XGB 3,79` · `RF 3,80` · `xRFM 3,83` · `Ridge 3,85`), dengan xRFM paling tahan pada `6` baris `≥100` di validation (`10,84` vs persistence `11,70`).
3. Artefak terlatih tersimpan di `experiments/experiment2/model/` (`best_xrfm_model_e2.pkl` sudah diserialisasi ke CPU).
