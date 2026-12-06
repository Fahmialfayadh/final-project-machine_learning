# Laporan Eksperimen 1 — e1 (Base Features)

Notebook: `experiments/experiment1/experiment1.ipynb` · Evaluasi: `val` (`4.247` city-days, tahun 2026)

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

- Keempat model pada fitur dasar `e1` berhasil mengalahkan persistence baseline (`-5,0%` hingga `-9,2%` MAE); ensemble Avg `-9,5%`.
- Model berbasis pohon (*tree-based ensembles* seperti XGBoost dan Random Forest) unggul dibandingkan model linier (Ridge) dan kernel non-linier (xRFM) pada set fitur dasar tanpa *lag*.
- Meskipun tanpa fitur *lag* (hanya mengandalkan fitur meteorologi dan polutan pada hari $t$ ditambah koordinat geografis), Random Forest mampu mencetak MAE `3,84` ($R^2$ `0,872`), XGBoost `3,86` ($R^2$ `0,871`), dan ensemble Avg `3,83` ($R^2$ `0,876`).

---

## 2. Feature Engineering & Pengaturan Fitur e1

Fitur input `e1` terdiri atas **9 fitur polutan & meteorologi dasar** ditambah koordinat geografis (`latitude`, `longitude`), total **11 fitur** tanpa menyertakan *lag* atau *rolling statistics*.

### Daftar Fitur (`FEATURES`)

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

*Catatan pembagian data (Strictly Chronological Split):*
- **Train**: Tahun 2022–2025 (`38.626` baris) untuk tuning Optuna dan pelatihan model.
- **Validation**: Tahun 2026 (`4.247` baris setelah *dropna* bersih) untuk evaluasi performa out-of-sample di tengah pergeseran distribusi ekstrem akibat kebakaran hutan/lahan.

### Parameter Terbaik Optuna (Eksperimen 1)

| Model | Parameter Terbaik |
|---|---|
| Ridge | `alpha=58.71` |
| Random Forest | `n_estimators=400`, `min_samples_leaf=12`, `max_features=0.33` |
| XGBoost | `n_estimators=400`, `learning_rate=0.02`, `max_depth=6`, `subsample=0.65` |
| xRFM | `n_trees=2`, `max_leaf_size=2310`, `bandwidth=8.76`, `reg=0.001` |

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

Temuan spesifik pada `e1`:
- **Keunggulan Ensemble Pohon**: XGBoost dan Random Forest langsung menunjukkan performa tangguh meski tanpa informasi historis lampau (*lag*), didorong oleh kemampuan menangkap interaksi non-linier antara polutan sekunder (`pm10`, `nitrogen_dioxide`, `ozone`) dan meteorologi.
- **Keterbatasan Ridge**: Model linier Ridge tertinggal (MAE `4,02`), menunjukkan bahwa hubungan antara prediktor cuaca/polutan harian dengan target $\hat{y}(c, t+1)$ bersifat non-linier kompleks yang memerlukan ensemble pohon atau penambahan fitur historis di eksperimen berikutnya (`e2`).

---

## 4. Kontribusi Fitur e1 (Feature Importance / Permutation Importance)

![Importance XGBoost](figures/importance_xgb.png)
![Importance Random Forest](figures/importance_rf.png)
![Importance xRFM](figures/importance_xrfm.png)
![Importance Ridge](figures/importance_ridge.png)

- **`pm2_5_mean` dan `pm2_5_max`**: Menjadi prediktor terpenting di Ridge, Random Forest, dan XGBoost (ΔMAE `5,32`/`1,91`, `3,03`/`2,06`, `6,11`/`1,83`); xRFM menempatkan keduanya hampir setara (`3,33` vs `3,23`). Ini mengonfirmasi kuatnya sinyal persisten PM2.5 harian.
- **`pm10_mean`**: Masih memberi kontribusi kecil di Random Forest (`0,41`), tetapi jauh di bawah dua fitur PM2.5.
- **Koordinat Geografis (`latitude`, `longitude`)**: Membantu model menangkap perbedaan spasial tingkat polusi antar 31 kota di Indonesia; kontribusinya paling terlihat di xRFM (`longitude` `0,66`, `latitude` `0,51`).

---

## 5. Segmen Ekstrem pada Validation (RQ3)

Evaluasi performa pada kondisi polusi ekstrem ($\ge 100\ \mu\text{g/m}^3$) di tahun 2026:

| Segmen | XGBoost | Random Forest | xRFM | Ridge | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | 3,84 | **3,82** | 3,90 | 4,01 | 4,22 |
| RMSE `<100` (`n=4.241`) | **5,94** | **5,94** | 6,03 | 6,05 | 6,57 |
| MAE `≥100` (`n=6`) | 15,70 | 14,83 | **13,91** | 15,21 | 11,70 |
| RMSE `≥100` (`n=6`) | 18,35 | 18,26 | **15,48** | 16,51 | 14,86 |

*(Catatan: Rincian segmen ekstrem pada `e1` menunjukkan bahwapersistence baseline masih lebih stabil pada sampel ekstrem yang sangat sedikit (`n=6`), sebuah motivasi kuat untuk memperkaya fitur lag dan temporal di `e2` dan `e3`).*

---

## 6. Kesimpulan e1

1. Eksperimen 1 membuktikan bahwa model berbasis *ensemble* pohon (XGBoost & Random Forest) dengan 11 fitur dasar `e1` mampu memberikan performa awal yang sangat baik (MAE `3,84–3,86`, $R^2$ `0,871–0,872`; ensemble Avg `3,83`, $R^2$ `0,876`), mengungguli persistence baseline (`4,23`).
2. Fitur dasar tanpa *lag* sudah cukup kuat untuk menangkap tren umum, namun memerlukan ekspansi fitur historis (*lag* dan *rolling statistics*) pada eksperimen selanjutnya (`e2` dan `e3`) untuk meningkatkan ketahanan terhadap lonjakan polusi ekstrem.
3. Artefak model tersimpan di direktori `experiments/experiment1/models/`.
