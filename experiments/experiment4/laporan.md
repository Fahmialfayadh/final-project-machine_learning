# Laporan Eksperimen 4 — e4 (+Ctx: City Encoding & Calendar)

Notebook: `experiments/experiment4/experiment4.ipynb` · Evaluasi: `val` (`4.247` city-days) dan OOD `test` (`4.774` city-days)

> Catatan backend: notebook memakai `script/model_utils.py`. Run terbaru memakai backend cuML (GPU) untuk Random Forest; hasil run CPU dapat berbeda tipis karena split berbasis histogram.

---

## 1. Ringkasan Hasil e4

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| Ensemble Avg | **3,19** | **4,90** | **0,914** | 4.247 |
| Ensemble Blend | 3,20 | 4,91 | 0,913 | 4.247 |
| Ensemble Stack | 3,20 | 4,92 | 0,913 | 4.247 |
| XGBoost | 3,21 | 4,94 | 0,912 | 4.247 |
| Random Forest | 3,22 | 5,00 | 0,910 | 4.247 |
| xRFM | 3,29 | 5,00 | 0,910 | 4.247 |
| Ridge | 3,29 | 5,04 | 0,909 | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Penambahan fitur konteks `e4` (target encoding kota + 7 fitur kalender `t+1`, total **35 fitur**) menghasilkan MAE model tunggal **`3,21–3,29`** dan ensemble Avg **`3,19`**.
- Margin atas persistence: model tunggal **`-22,2%` sampai `-24,1%`**, ensemble Avg **`-24,6%`**; R² XGBoost `0,912` dan ensemble Avg `0,914`.
- **Ensemble Avg** terbaik keseluruhan (`3,19` · `4,90` · `0,914`). Di antara model tunggal, **XGBoost** unggul (`3,21` · `4,94` · `0,912`), diikuti RF (`3,22`), xRFM (`3,29`), dan Ridge (`3,29`).
- Pada segmen ekstrem `≥100 µg/m³` (`n=6`), **keempat model mengalahkan persistence** (`11,70` MAE): xRFM `8,98`, RF `10,50`, Ridge `11,51`, XGBoost `11,65`.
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

> Catatan: figure `eval_*.png` dan `comparison_mae.png` di repo masih dari run sebelumnya; angka tabel di bawah berasal dari output run terbaru.

![Perbandingan MAE antar model](figures/comparison_mae.png)

**XGBoost**
![Evaluasi XGBoost](figures/eval_xgb.png)

**Random Forest**
![Evaluasi Random Forest](figures/eval_rf.png)

**Ridge**
![Evaluasi Ridge](figures/eval_ridge.png)

**xRFM**
![Evaluasi xRFM](figures/eval_xrfm.png)

### Ensemble (OOF)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ensemble Avg | **3,19** | **4,90** | **0,914** |
| Ensemble Blend | 3,20 | 4,91 | 0,913 |
| Ensemble Stack | 3,20 | 4,92 | 0,913 |

Temuan spesifik pada `e4`:
- Pada validation, MAE `<100` (`n=4.241`) `3,20–3,28` vs persistence `4,22`; MAE `≥100` (`n=6`) `8,98–11,65` vs persistence `11,70`.
- Detail per bucket dan per kota mengikuti output notebook; figure `eval_*.png` di repo belum diperbarui.

---

## 4. Kontribusi Fitur e4 (RQ2)

Permutation importance (`ΔMAE`, µg/m³, `5` repeat):

> Catatan: nilai tabel dan figure importance di bawah berasal dari run sebelumnya; belum dihitung ulang pada run terbaru.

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
- **`city_target_enc` — fitur baru e4 — konsisten positif di keempat model** (`0,22` xRFM · `0,15` XGB · `0,11` RF · `0,06` Ridge). Kontribusinya memang kecil dibanding sinyal malam, sejalan dengan penurunan MAE e4 yang tipis dibanding e3: encoding kota menambahkan level rata-rata per kota yang sebelumnya hanya lewat `latitude`/`longitude`.
- **Seluruh 7 fitur kalender (`cal_*`) mendekati nol (`|ΔMAE| ≤ 0,01`)** di semua model. Musiman/hari sudah terserap oleh lag `1–14` hari, rolling `3/7/14`, dan sinyal malam dari `e2`–`e3`, sehingga kalender `t+1` tidak menambah informasi baru pada val ini.
- `pm2_5_diff1`, `pm2_5_diff7`, `dust_mean`, `uv_index_mean` tetap mendekati nol seperti pada `e3`.

---

## 5. Segmen Ekstrem pada Validation (RQ3)

| Segmen | XGBoost | Random Forest | Ridge | xRFM | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | **3,20** | 3,21 | 3,28 | 3,28 | 4,22 |
| RMSE `<100` (`n=4.241`) | **4,92** | 4,98 | 5,02 | 4,99 | 6,57 |
| MAE `≥100` (`n=6`) | 11,65 | 10,50 | 11,51 | **8,98** | 11,70 |
| RMSE `≥100` (`n=6`) | 13,08 | 12,75 | 13,07 | **10,66** | 14,86 |

---

## 6. Uji OOD Karhutla

Blok OOD: target `2026-06-15`–`2026-11-15`, `4.774` baris, 31 kota; tidak dipakai saat training/tuning dan memuat lonjakan karhutla (max `1.228 µg/m³`).

| Model | MAE OOD |
|---|---:|
| Persistence | 9,49 |
| **Ridge** | **9,26** |
| XGBoost | 12,13 |
| Random Forest | 12,18 |
| xRFM | 14,62 |
| Ensemble Avg | 11,70 |
| Ensemble Blend | 10,88 |
| Ensemble Stack | 10,76 |

- **Ridge satu-satunya yang mengalahkan persistence** (`9,26` vs `9,49`, `-2,4%`). Model nonlinear jatuh: XGBoost `12,13`, RF `12,18`, xRFM `14,62`.
- **Ensemble tidak memperbaiki drift**: Avg `11,70`, Blend `10,88`, Stack `10,76`; semuanya di atas persistence dan Ridge.
- Distribusi target OOD sangat skewed (mean `40,56`, p95 `100,54`, max `1.228,37`). MAE ~9–10 setara ~23% mean, tetapi skill terhadap persistence hanya `2,4%`. Diskusi lengkap ada di `experiments/perbandingan.md` bagian 7.

---

## 7. Kesimpulan e4

1. Penambahan fitur konteks `e4` (target encoding kota + kalender `t+1`, total `35` fitur) menghasilkan MAE model tunggal **`3,21–3,29`** dan ensemble Avg **`3,19`** (margin **`-22,2%` sampai `-24,1%`** atas persistence; ensemble `-24,6%`).
2. **`city_target_enc` adalah satu-satunya tambahan e4 yang bekerja** (positif di keempat model), sedangkan **fitur kalender `t+1` tidak berkontribusi** — sinyal musiman sudah tertangkap lag/rolling; karenanya gains e4 memang kecil.
3. **Ensemble Avg** terbaik keseluruhan (`MAE 3,19` · `RMSE 4,90` · `R² 0,914`); di antara model tunggal, **XGBoost** unggul (`3,21` · `4,94` · `0,912`). xRFM paling tangguh di segmen ekstrem (`8,98`), dengan RF RMSE ekstrem terbaik (`12,75`).
4. Seluruh artefak terlatih tersimpan di `experiments/experiment4/model/` (`best_xgb_model_e4.pkl`, `best_ridge_model_e4.pkl`, `best_xrfm_model_e4.pkl`, `ensemble_e4.pkl`, dan `best_rf_model_e4.pkl` ~335 MB yang sudah masuk `.gitignore`), figure di `experiments/experiment4/figures/`.
5. Pada OOD karhutla, **Ridge** (`9,26`) satu-satunya yang mengalahkan persistence (`9,49`), tetapi skill-nya hanya `2,4%`; model nonlinear `12,13–14,62` dan ensemble `10,76–11,70`. Untuk early warning, MAE keseluruhan belum cukup — perlu MAE segmen `≥100`, RMSE, dan skill score.
