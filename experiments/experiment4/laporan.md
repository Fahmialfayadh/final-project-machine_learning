# Laporan Eksperimen 4 — e4 (+Ctx: City Encoding & Calendar)

Notebook: `experiments/experiment4/experiment4.ipynb` · Evaluasi: `val` (`4.247` city-days)

---

## 1. Ringkasan Hasil e4

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| XGBoost | **3,21** | **4,93** | **0,912** | 4.247 |
| Random Forest | 3,24 | 5,02 | 0,909 | 4.247 |
| Ridge | 3,29 | 5,04 | 0,909 | 4.247 |
| xRFM | 3,31 | 5,05 | 0,909 | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Penambahan fitur konteks `e4` (target encoding kota + 7 fitur kalender `t+1`, total **35 fitur**) menurunkan MAE tipis tapi konsisten di keempat model dibanding `e3`: XGBoost `3,24 → 3,21` (`-0,9%`), RF `3,26 → 3,24` (`-0,6%`), Ridge `3,32 → 3,29` (`-0,9%`), xRFM `3,35 → 3,31` (`-1,2%`).
- Margin atas persistence melebar menjadi **`-21,8%` sampai `-24,1%` MAE** (e3: `-20,8%` sampai `-23,4%`), dengan R² XGBoost menembus **0,912**.
- **XGBoost** tetap unggul di seluruh metrik keseluruhan (`MAE 3,21` · `RMSE 4,93` · `R² 0,912`), diikuti ketat RF (`3,24`), Ridge (`3,29`), dan xRFM (`3,31`).
- Pada segmen ekstrem `≥100 µg/m³` (`n=6`), **keempat model mengalahkan persistence** (`11,70` MAE), dengan **xRFM** paling tahan (`9,87` MAE · `13,19` RMSE) diikuti Random Forest (`10,22` MAE · `12,23` RMSE).
- **Temuan utama e4:** `city_target_enc` memberi kontribusi kecil tapi positif di keempat model, sedangkan seluruh fitur kalender mendekati nol — musiman sudah terserap oleh lag/rolling `e2`–`e3`.

---

## 2. Feature Engineering & Snapshot Kode (Siap Copas ke e5)

`e4` = **27 fitur `e3`** + **1 fitur target encoding kota** (fit hanya dari train, anti-leakage) + **7 fitur kalender pada tanggal target `t+1`** = **35 fitur**.

### Snapshot Cell Feature Engineering (kalender — Section 2, sebelum split)

```python
# implementasi experiment 4a: calendar features pada tanggal target (t+1) — bukan leakage
_td = df[TARGET_DATE_COL]
df["cal_day_of_week"] = _td.dt.dayofweek
df["cal_month"] = _td.dt.month
df["cal_day_of_year"] = _td.dt.dayofyear
df["cal_dow_sin"] = np.sin(2 * np.pi * df["cal_day_of_week"] / 7)
df["cal_dow_cos"] = np.cos(2 * np.pi * df["cal_day_of_week"] / 7)
df["cal_month_sin"] = np.sin(2 * np.pi * df["cal_month"] / 12)
df["cal_month_cos"] = np.cos(2 * np.pi * df["cal_month"] / 12)
```

### Snapshot Cell Target Encoding (Section 3 — setelah split ditetapkan)

```python
# implementasi experiment 4b: target encoding kota — fit HANYA dari train (anti-leakage)
# Jalankan setelah split ditetapkan, sebelum pemisahan train/val/test.
city_enc = df.loc[df["split"] == "train"].groupby("city", observed=True)[TARGET_NAME].mean()
global_enc = df.loc[df["split"] == "train", TARGET_NAME].mean()
df["city_target_enc"] = df["city"].map(city_enc).fillna(global_enc)
assert df["city_target_enc"].notna().all()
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
    # e4 (1 city target encoding + 7 calendar t+1)
    "city_target_enc",
    "cal_day_of_week",
    "cal_month",
    "cal_day_of_year",
    "cal_dow_sin",
    "cal_dow_cos",
    "cal_month_sin",
    "cal_month_cos",
]
```

*Catatan: `frame` train valid tetap `38.161` baris setelah `dropna` (`434` baris awal lag/rolling dibuang), `val` (`4.247`) dan `test` (`4.774`) punya `0` NaN. Encoding kota dihitung dari 31 kota pada train (global mean `19,087`) dan dipetakan ke semua split tanpa NaN.*

### Parameter Terbaik Optuna (Khusus e4)

| Model | Parameter |
|---|---|
| Ridge | `alpha=24,6583` |
| Random Forest | `n_estimators=600`, `min_samples_leaf=5`, `max_features=0,4273` |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=2`, `max_leaf_size=2310`, `bandwidth=8,762`, `reg=0,000985` |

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

Temuan spesifik pada `e4`:
- Keempat model **mengalahkan persistence di seluruh 6 bucket** — `<10` (`n=1.378`: `1,55–1,70` vs `1,87`), `10–20` (`n=1.494`: `2,35–2,45` vs `3,20`), `20–30` (`n=566`: `4,28–4,55` vs `5,49`), `30–50` (`n=506`: `5,99–6,42` vs `8,26`), `50–100` (`n=297`: `7,69–8,54` vs `10,95`), hingga `≥100` (`n=6`: `9,87–11,51` vs `11,70`).
- Error per kota tetap timpang >8×: tertinggi `Yogyakarta 9,05–9,55`, `Jakarta 7,87–8,48`, `Serang 6,56–6,80`, `Bandung 5,91–6,10`; terendah di Indonesia timur (`Ambon 0,93–1,06`, `Sorong 1,07–1,13`, `Jayapura 1,07–1,12`, `Ternate 1,12–1,32`, `Kupang 1,18–1,31`).

---

## 4. Kontribusi Fitur e4 (RQ2)

Permutation importance (`ΔMAE`, µg/m³, `5` repeat):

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

- **Sinyal hourly malam tetap pembeda terbesar**: `pm2_5_h23` #1 di keempat model (`4,01` XGB · `1,55` RF · `6,58` xRFM · `7,98` Ridge), diikuti `pm2_5_mean` (XGB `2,92`, RF `1,35`) dan `pm2_5_night_mean` (Ridge `4,44`).
- **`city_target_enc` — fitur baru e4 — konsisten positif di keempat model** (`0,22` xRFM · `0,15` XGB · `0,11` RF · `0,06` Ridge). Kontribusinya memang kecil dibanding sinyal malam, sejalan dengan penurunan MAE e4 yang tipis (`-0,6%` sampai `-1,2%` vs e3): encoding kota menambahkan level rata-rata per kota yang sebelumnya hanya lewat `latitude`/`longitude`.
- **Seluruh 7 fitur kalender (`cal_*`) mendekati nol (`|ΔMAE| ≤ 0,01`)** di semua model. Musiman/hari sudah terserap oleh lag `1–14` hari, rolling `3/7/14`, dan sinyal malam dari `e2`–`e3`, sehingga kalender `t+1` tidak menambah informasi baru pada val ini.
- `pm2_5_diff1`, `pm2_5_diff7`, `dust_mean`, `uv_index_mean` tetap mendekati nol seperti pada `e3`.

---

## 5. Segmen Ekstrem pada Validation (RQ3)

| Segmen | XGBoost | Random Forest | Ridge | xRFM | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | **3,20** | 3,23 | 3,28 | 3,30 | 4,22 |
| RMSE `<100` (`n=4.241`) | **4,92** | 5,01 | 5,02 | 5,02 | 6,57 |
| MAE `≥100` (`n=6`) | 11,31 | 10,22 | 11,51 | **9,87** | 11,70 |
| RMSE `≥100` (`n=6`) | 12,66 | **12,23** | 13,07 | 13,19 | 14,86 |

---

## 6. Kesimpulan e4

1. Penambahan fitur konteks `e4` (target encoding kota + kalender `t+1`, total `35` fitur) menurunkan MAE tipis tapi konsisten dari `3,24–3,35` (`e3`) menjadi **`3,21–3,31`** (margin **`-21,8%` sampai `-24,1%`** atas persistence; R² XGBoost `0,912`).
2. **`city_target_enc` adalah satu-satunya tambahan e4 yang bekerja** (positif di keempat model), sedangkan **fitur kalender `t+1` tidak berkontribusi** — sinyal musiman sudah tertangkap lag/rolling; karenanya gains e4 memang kecil.
3. **XGBoost** tetap model terbaik (`MAE 3,21` · `RMSE 4,93` · `R² 0,912`), sedangkan **xRFM** tetap paling tangguh pada segmen ekstrem `≥100 µg/m³` (`MAE 9,87`), dengan **Random Forest** RMSE ekstrem terbaik (`12,23`).
4. Seluruh artefak terlatih tersimpan di `experiments/experiment4/model/` (`best_xgb_model_e4.pkl`, `best_ridge_model_e4.pkl`, `best_xrfm_model_e4.pkl`, dan `best_rf_model_e4.pkl` ~335 MB yang sudah masuk `.gitignore`), figure di `experiments/experiment4/figures/`.

---

## 7. OOD Karhutla (test)

| model | e2 | e3 | e4 |
|---|---:|---:|---:|
| persistence | 9,49 | 9,49 | 9,49 |
| ridge | 9,17 | 9,24 | 9,26 |
| rf | 12,93 | 12,22 | 12,18 |
| xgb | 12,75 | 12,13 | 12,13 |
| xrfm | 14,80 | 14,19 | 14,62 |
| ens avg | 11,67 | 11,61 | 11,70 |
| ens blend | 10,71 | 10,75 | 10,88 |
| ens stack | 9,92 | 10,63 | 10,76 |

- **Ridge satu-satunya yang mengalahkan persistence** (`9,26` vs `9,49`, `-2,4%`); model nonlinear jatuh (`12,13–14,62`).
- **Ensemble tidak memperbaiki drift**: semua varian di atas persistence dan Ridge (`10,76–11,70`).
