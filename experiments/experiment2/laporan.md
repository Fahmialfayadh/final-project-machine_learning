# Laporan Eksperimen 2 — e2 (+Lag)

Notebook: `experiments/experiment2/experiment2.ipynb`
Split evaluasi: validation `2026-01-15` – `2026-05-31` · 4.247 city-days · 31 kota

---

## 1. Ringkasan

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| XGBoost | **3,91** | 6,05 | 0,868 | 4.247 |
| Random Forest | 3,92 | 6,06 | 0,868 | 4.247 |
| xRFM | 3,95 | 6,11 | 0,866 | 4.247 |
| Ridge | 3,97 | **6,05** | 0,868 | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Keempat model mengalahkan persistence, tapi marginnya kecil: MAE turun 6,2%–7,6%.
- Selisih antar model hanya 0,06 MAE (±1,5%) → secara praktis setara.
- XGBoost terbaik di MAE; Ridge menyamai RMSE terbaik dengan model paling sederhana.
- Fitur dominan `pm2_5_mean` (ΔMAE 8,85–10,00), kontribusi lag dan fitur lain satu orde lebih kecil.
- Di bucket ≥100 µg/m³ model kalah dari persistence, tetapi bucket itu hanya berisi 6 baris.

---

## 2. Konfigurasi Eksperimen

### 2.1 Data dan split

| Split | Periode (target date) | Baris | Kota | Mean PM2.5 | Max PM2.5 |
|---|---|---:|---:|---:|---:|
| Train | 2022-08-05 – 2025-12-31 | 38.595 | 31 | 19,09 | 278,13 |
| Validation | 2026-01-15 – 2026-05-31 | 4.247 | 31 | 19,62 | 110,27 |
| Test | 2026-06-15 – 2026-11-15 | 4.774 | 31 | 40,56 | 1.228,37 |
| Gap | di antara blok | 868 | – | – | – |

Target: `y(c, t+1) = pm2_5_mean` hari berikutnya. Fitur memakai nilai ≤ t.

### 2.2 Fitur e2 (12)

`pm2_5_mean`, `pm10_mean`, `carbon_monoxide_mean`, `uv_index_mean`, `dust_mean`, `latitude`, `longitude`, `pm2_5_lag1`, `pm2_5_lag2`, `pm2_5_lag3`, `pm2_5_lag7`, `pm2_5_lag14`

Lag dihitung per kota (`groupby("city").shift(k)`) pada data sebelum split, sehingga baris val/test tetap punya riwayat.

### 2.3 Tuning

| Item | Nilai |
|---|---|
| Metode | Optuna TPE, `seed=42` |
| Trial | 10 per model, `timeout=1800` |
| Validasi | Walk-forward 4 fold, window val 120 hari, gap 14 hari |
| Objektif | Rata-rata MAE val antar fold |
| Refit | Parameter terbaik di-fit ulang pada seluruh train, lalu dievaluasi di val |

Parameter terbaik:

| Model | Parameter |
|---|---|
| Ridge | `alpha=17,7188` |
| Random Forest | `n_estimators=400`, `min_samples_leaf=20`, `max_features=0,8124` |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=1`, `max_leaf_size=2.303`, `bandwidth=21,855`, `reg=0,01102` |

### 2.4 Anti-leakage

- Semua fitur memakai nilai ≤ t; target hanya `t+1`.
- Split memakai batas `target_date` yang sama untuk 31 kota.
- Ada gap 14 hari antar blok agar lag/rolling tidak menyambung ke periode evaluasi.
- Scaling hanya di-fit pada data latih: `Pipeline(StandardScaler, Ridge)` dan scaler internal `XRFMWrapperFM`.
- Baris dengan NaN fitur (434 baris awal lag per kota) dibuang sebelum tuning dan refit.

---

## 3. Metrik

| Metrik | Definisi |
|---|---|
| MAE | rata-rata `|y − ŷ|` |
| RMSE | akar rata-rata `(y − ŷ)²`, sensitif terhadap error ekstrem |
| R² | proporsi variansi target yang dijelaskan model |
| Persistence | `ŷ(t+1) = pm2_5_mean(t)`, dihitung ulang dari baris yang sama |

---

## 4. RQ1 — Perbandingan Model

### 4.1 Tabel perbandingan

![Perbandingan MAE antar model](figures/comparison_mae.png)

### 4.2 Dashboard per model

**XGBoost**

![Evaluasi XGBoost](figures/eval_xgb.png)

**Random Forest**

![Evaluasi Random Forest](figures/eval_rf.png)

**xRFM**

![Evaluasi xRFM](figures/eval_xrfm.png)

**Ridge**

![Evaluasi Ridge](figures/eval_ridge.png)

Pola yang sama di keempat dashboard:

- Parity rapat di sekitar garis diagonal pada rentang 0–60 µg/m³; sebaran melebar di atas 80 µg/m³.
- MAE naik monoton per bucket aktual: ±2 µg/m³ di bucket `<10` sampai ±10 µg/m³ di `50–100`.
- Kurva harian rata-rata 31 kota mengikuti aktual dengan baik; error terlihat pada lonjakan tajam (Feb, Mar, Mei 2026).
- MAE per kota bervariasi >7×: kota Jawa paling sulit, Indonesia timur paling mudah.

### 4.3 MAE per kota

Dibaca dari dashboard (pola serupa di keempat model); nilai dibulatkan.

| Paling sulit | MAE | Paling mudah | MAE |
|---|---:|---|---:|
| Yogyakarta | ±11,1 | Ambon | ±1,4 |
| Jakarta | ±9,9 | Sorong | ±1,6 |
| Bandung | ±8,7 | Jayapura | ±1,7 |
| Serang | ±7,7 | Kupang | ±1,7 |
| Surabaya | ±7,6 | Ternate | ±1,8 |

Kota dengan rata-rata PM2.5 tinggi (Jawa) punya error absolut paling besar, sementara kota dengan level rendah mendekati sempurna.

---

## 5. RQ2 — Kontribusi Fitur

Permutation importance pada validation: kenaikan MAE saat satu fitur diacak (5 repeat). Satuan µg/m³, jadi bisa dibandingkan langsung dengan MAE tabel.

| Fitur | XGBoost | Random Forest | xRFM | Ridge |
|---|---:|---:|---:|---:|
| pm2_5_mean | **10,00** | **8,10** | **9,65** | **8,85** |
| pm2_5_lag1 | 0,44 | 0,03 | 0,56 | 0,32 |
| pm2_5_lag7 | 0,18 | 0,11 | 0,27 | 0,37 |
| carbon_monoxide_mean | 0,17 | 0,04 | 0,20 | 0,17 |
| pm2_5_lag14 | 0,17 | 0,09 | 0,17 | 0,27 |
| pm10_mean | 0,14 | 0,33 | 0,28 | 0,00 |
| pm2_5_lag3 | 0,12 | 0,05 | 0,09 | 0,24 |
| longitude | 0,11 | 0,07 | 0,34 | 0,04 |
| latitude | 0,08 | 0,01 | 0,22 | 0,01 |
| uv_index_mean | 0,03 | 0,01 | 0,04 | −0,00 |
| pm2_5_lag2 | 0,03 | 0,01 | 0,19 | 0,13 |
| dust_mean | 0,00 | 0,00 | 0,00 | 0,00 |

![Importance XGBoost](figures/importance_xgb.png)
![Importance Random Forest](figures/importance_rf.png)
![Importance xRFM](figures/importance_xrfm.png)
![Importance Ridge](figures/importance_ridge.png)

Pembacaan:

1. `pm2_5_mean` mendominasi di semua model (8,10–10,00), sementara seluruh lag digabung hanya 0,3–1,4. Model pada dasarnya mempelajari koreksi kecil terhadap persistence.
2. `pm2_5_lag1` paling berguna di xRFM (0,56), sedangkan Ridge lebih memanfaatkan lag menengah (`lag7` 0,37, `lag14` 0,27).
3. `pm10_mean` penting untuk RF (0,33) dan xRFM (0,28), tetapi nol untuk Ridge — konsisten dengan multikolinearitas PM10–PM2.5 (r = 0,98): model linear membagi kontribusinya ke `pm2_5_mean`.
4. `uv_index_mean` dan `dust_mean` praktis tidak berkontribusi (≤0,04 dan ±0,00).
5. `longitude`/`latitude` kecil, tetapi konsisten positif di semua model (0,01–0,34).

---

## 6. RQ3 — Error Ekstrem dan Drift

| Segmen | XGBoost | Random Forest | xRFM | Ridge | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (n=4.241) | 3,89 | 3,90 | 3,93 | 3,96 | 4,22 |
| MAE `≥100` (n=6) | 17,58 | 18,82 | 13,32 | 16,58 | 11,70 |
| RMSE `≥100` | 20,04 | 21,11 | 17,50 | 17,90 | 14,86 |

- Pada hari normal model unggul 0,26–0,33 MAE dari persistence.
- Pada 6 hari ≥100 µg/m³, semua model kalah dari persistence; xRFM paling tahan (13,32 vs 11,70).
- Bucket `50–100` (n=297) justru menang tipis: model 9,7–10,5 vs persistence 10,9.
- Val 2026 (Jan–Mei) hanya memuat 6 baris ekstrem (max 110,27). Stress-test drift sebenarnya ada di test (`2026-06-15`–`2026-11-15`, mean 40,56, max 1.228) dan **belum dievaluasi** di laporan ini.

---

## 7. Kesimpulan

1. Untuk e2 (+Lag), keempat model setara: XGBoost 3,91 · RF 3,92 · xRFM 3,95 · Ridge 3,97 MAE, semuanya di bawah persistence 4,23.
2. Kompleksitas model tidak memberi keuntungan berarti; Ridge dengan 12 fitur sudah menyamai boosting dan kernel.
3. Sinyal utama ada di level PM2.5 hari ini (`pm2_5_mean`), bukan di lag tambahan.
4. Model belum bisa mengalahkan persistence pada hari ekstrem; keunggulan hanya muncul di rentang 10–100 µg/m³.
5. Klaim performa harus dibatasi pada validation Jan–Mei 2026; periode karhutla Jun–Nov 2026 belum diuji.

---

## 8. Keterbatasan

- **Periode evaluasi.** Validation hanya Jan–Mei 2026. Angka persistence di sini 4,23, bukan 6,80 seperti di proposal (proposal memakai seluruh 2026, 9.889 baris).
- **Bucket ekstrem.** `≥100` hanya 6 baris; selisih MAE di bucket itu tidak cukup untuk klaim signifikansi.
- **Deviasi fitur dari rencana.** Rencana e2 = 9 polutan/cuaca + lat/lon + lag. Yang dijalankan 12 fitur: hanya 5 polutan/cuaca (`pm2_5_mean`, `pm10_mean`, `CO`, `uv_index`, `dust`), tanpa `pm2_5_max`, `NO₂`, `SO₂`, `O₃`.
- **Permutation importance** mengukur kontribusi prediktif, bukan kausalitas; fitur yang berkorelasi tinggi saling berbagi kontribusi.
- **Belum ada ensemble** (Simple Avg, Blending, Stacking) dan belum ada evaluasi test split di laporan ini.

---

## 9. Reproduksi

1. Buka `experiments/experiment2/experiment2.ipynb`, jalankan berurutan dari cell data sampai split.
2. `script/` harus ada di `sys.path` (sudah di-handle cell import).
3. Tuning: cell `study_xrfm`, `study_ridge`, `study_xgb`, `study_rf`. Seed 42, 10 trial, `timeout=1800`.
4. Refit + evaluasi: satu cell per model; `evaluate(..., model=..., X=val_df[FEATURES])` menghasilkan dashboard dan importance.
5. Ringkasan antar model: `compare_models(val_pred_xrfm, val_pred_ridge, val_pred_xgb, val_pred_rf)`.

Gambar di laporan ini diekspor dari output notebook ke `experiments/experiment2/figures/`.
