# Laporan Eksperimen 2 — e2 (+Lag & Diff)

Notebook: `experiments/experiment2/experiment2.ipynb` · Evaluasi: `val` (`4.247` city-days) · Backend: **cuML (GPU)**

*Catatan: metrik utama (§1, §5) berasal dari output notebook cuML (GPU); figur evaluasi dan importance (§4) berasal dari run CPU sebelumnya (`RF 3,80`, `xRFM 3,83`).*

---

## 1. Ringkasan Hasil e2

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| Ensemble Avg | **3,75** | **5,76** | **0,881** | 4.247 |
| Ensemble Blend | 3,76 | 5,77 | 0,880 | 4.247 |
| Random Forest (cuML) | 3,78 | 5,85 | 0,877 | 4.247 |
| XGBoost | 3,79 | 5,86 | 0,876 | 4.247 |
| Ensemble Stack | 3,79 | 5,83 | 0,878 | 4.247 |
| xRFM | 3,82 | 5,85 | 0,877 | 4.247 |
| Ridge | 3,85 | 5,84 | 0,877 | 4.247 |
| Persistence | 4,23 | 6,58 | 0,844 | 4.247 |

- Seluruh model mengalahkan *persistence* (`-9,0%` sampai `-11,3%` MAE); `Ensemble Avg` turun dari `3,83` (`e1`) ke **`3,75`** (`-11,3%` vs *persistence*).
- Keempat model tunggal berada pada rentang yang rapat (`3,78–3,85` MAE), dengan perbaikan paling terasa pada `Ridge` (`4,02 → 3,85`) karena adanya sinyal historis eksplisit.
- Pada blok OOD karhutla ([experiments/perbandingan.md](../perbandingan.md)), `Ridge` mencapai MAE `9,17` (OOD terbaik di antara tahap `e1`–`e4`), sementara model nonlinear masih gagal mengekstrapolasi (`12,75–14,80`).

---

## 2. Spesifikasi Fitur dan Justifikasi Desain e2

Set fitur `e2` terdiri atas **11 fitur dasar `e1`** + **5 *lag* `pm2_5_mean`** (`1, 2, 3, 7, 14` hari) + **2 fitur selisih (*differencing*)** (`pm2_5_diff1`, `pm2_5_diff7`) = **18 fitur** (seluruhnya `≤ t`). Setelah membuang `434` baris awal (*warm-up* lag 14 hari pada 31 kota), blok `train` berisi `38.161` baris valid, sedangkan `val` (`4.247`) dan `test` (`4.774`) memiliki `0` nilai hilang.

```python
for lag in (1, 2, 3, 7, 14):
    df[f"pm2_5_lag{lag}"] = df.groupby("city", observed=True)["pm2_5_mean"].shift(lag)

df["pm2_5_diff1"] = df["pm2_5_mean"] - df["pm2_5_lag1"]
df["pm2_5_diff7"] = df["pm2_5_mean"] - df["pm2_5_lag7"]
```

```python
FEATURES = [
    "pm2_5_mean", "pm2_5_max", "pm10_mean",
    "carbon_monoxide_mean", "nitrogen_dioxide_mean", "sulphur_dioxide_mean",
    "ozone_mean", "dust_mean", "uv_index_mean", "latitude", "longitude",
    "pm2_5_lag1", "pm2_5_lag2", "pm2_5_lag3", "pm2_5_lag7", "pm2_5_lag14",
    "pm2_5_diff1", "pm2_5_diff7",
]
```

### Justifikasi Pemilihan `pm2_5_diff1` dan `pm2_5_diff7`

Selain lima nilai *lag* (`1, 2, 3, 7, 14`), implementasi `e2` menambahkan `diff1` dan `diff7` (di luar daftar ringkas awal pada `proposal.md` §5.2) tanpa menyertakan `diff2`, `diff3`, atau `diff14` atas tiga pertimbangan metodologis:

1. **Dua skala *differencing* standar deret waktu harian:** `pm2_5_diff1` ($y_t - y_{t-1}$, *first-order difference* $d=1$) menangkap arah perubahan jangka pendek harian, sedangkan `pm2_5_diff7` ($y_t - y_{t-7}$, *weekly difference* $s=7$) membandingkan kondisi hari ini terhadap hari yang sama pada pekan sebelumnya.
2. **Redundansi aljabar dan pembatasan multikolinearitas:** karena `pm2_5_mean` dan seluruh `lag1..14` sudah berada di dalam matriks fitur, setiap `diff_k` merupakan kombinasi linear eksak (*rank-deficient*). Penambahan `diff2`, `diff3`, dan `diff14` tidak menambah informasi bagi model linear dan berkorelasi tinggi dengan selisih tetangganya (pada data *train*: `r(diff1, diff2) = 0,671`, `r(diff2, diff3) = 0,755`, `r(diff7, diff14) = 0,518`).
3. **Pemisahan peran terhadap tahap `e3`:** selisih titik-ke-titik berjarak lebih panjang (`diff3`, `diff14`) lebih rentan terhadap fluktuasi satu hari di masa lalu; tren dan volatilitas jendela 3, 7, dan 14 hari dirancang untuk diwakili oleh *rolling mean* dan *rolling std* pada eksperimen `e3`.

Konsistensi pilihan ini terkonfirmasi oleh evaluasi empiris selanjutnya: pada *permutation importance* `e2`–`e4`, kontribusi `diff1`/`diff7` pada model pohon hampir nol akibat kolinearitas dengan `pm2_5_mean`, `lag1`, dan `lag7`, lalu redundansi eksaknya terhadap fitur *anchored* pada `e5` (`rel_pm2_5_lag1 = -pm2_5_diff1` dan `rel_pm2_5_lag7 = -pm2_5_diff7`) diuji secara formal melalui deduplikasi di `e6`.

### Parameter Terbaik Optuna (e2)

| Model | Parameter |
|---|---|
| Ridge | `alpha=506,1577` |
| Random Forest | `n_estimators=400`, `min_samples_leaf=12`, `max_features=0,3325` |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=1`, `max_leaf_size=2.303`, `bandwidth=21,855`, `reg=0,01102` |

---

## 3. Perbandingan Model (RQ1)

![Perbandingan model validation e2](figures/model_comparison_val.png)
![Perbandingan model OOD test e2](figures/model_comparison_test.png)

**XGBoost**
![Evaluasi XGBoost](figures/eval_xgb.png)

**Random Forest**
![Evaluasi Random Forest](figures/eval_rf.png)

**xRFM**
![Evaluasi xRFM](figures/eval_xrfm.png)

**Ridge**
![Evaluasi Ridge](figures/eval_ridge.png)

Temuan spesifik pada `e2` (mengacu pada diagnostik run CPU `figures/eval_*.png` dan OOF notebook):
- Model masih kalah tipis dari *persistence* pada *bucket* `<10 µg/m³` (`n = 1.378`: `~2,0` vs `~1,85`), lalu unggul konsisten pada rentang `10–100 µg/m³` (`50–100`, `n = 297`: `9,1–9,9` vs `10,9`).
- Disparitas error antar kota tetap >7× mengikuti level polusi lokal: tertinggi di Jawa (`Yogyakarta ±10,7–11,1`, `Jakarta ±9,6–10,0`, `Bandung ±7,5–8,0`, `Serang ±7,4–7,9`, `Surabaya ±7,2–7,9`), terendah di Indonesia timur (`Ambon ±1,0–1,1`, `Jayapura ±1,2–1,3`, `Sorong ±1,2–1,4`, `Kupang ±1,3–1,4`, `Ternate ±1,3–1,5`).
- `Ensemble Avg` (`3,75` MAE, `5,76` RMSE, `0,881` R²) unggul tipis atas `Blend` (`3,76 / 5,77 / 0,880`) dan `Stack` (`3,79 / 5,83 / 0,878`).

---

## 4. Kontribusi Fitur e2 (RQ2)

Permutation importance (`ΔMAE`, µg/m³, `5` repetisi; dari run CPU `figures/importance_*.png`):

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

- **Kontribusi *lag* paling terasa pada `Ridge` dan `xRFM`:** `lag7` (`0,72` / `0,41`) dan `lag1` (`0,65` / `0,33`) memindahkan sebagian beban dari `pm2_5_mean`.
- **`pm2_5_diff1` dan `pm2_5_diff7`:** terbaca mendekati `0` pada XGBoost dan Random Forest (`≤ 0,01`) karena sifat kolinearnya terhadap `pm2_5_mean`, `lag1`, dan `lag7`; pada `Ridge` dan `xRFM`, `diff1` memberi kontribusi positif kecil (`0,28` dan `0,17`).
- **`uv_index_mean` dan `dust_mean`:** kontribusi praktis nol (`≤ 0,02`) pada keempat model.

---

## 5. Segmen Ekstrem pada Validation (RQ3)

| Segmen | XGBoost | Random Forest | xRFM | Ridge | Persistence |
|---|---:|---:|---:|---:|---:|
| MAE `<100` (`n=4.241`) | 3,77 | **3,76** | 3,81 | 3,83 | 4,22 |
| RMSE `<100` (`n=4.241`) | 5,82 | 5,81 | 5,82 | **5,80** | 6,57 |
| MAE `≥100` (`n=6`) | 15,57 | 15,02 | **12,58** | 18,02 | 11,70 |
| RMSE `≥100` (`n=6`) | 19,41 | 18,01 | **14,48** | 18,88 | 14,86 |

Pada `n = 6` baris `≥100 µg/m³`, belum ada model yang mengalahkan MAE *persistence* (`11,70`); `xRFM` mencatatkan nilai paling dekat (`12,58`) dan unggul pada RMSE (`14,48` vs `14,86`).

---

## 6. Kesimpulan dan Artefak

1. Penambahan 5 *lag* dan 2 fitur *diff* (`18` fitur) menurunkan MAE *validation* ke `3,78–3,85` (`Ensemble Avg` `3,75`, `-11,3%` vs *persistence*), dengan penurunan error paling besar pada model linear `Ridge` (`4,02 → 3,85`).
2. `diff1` dan `diff7` memberi kontribusi terbatas pada `Ridge`/`xRFM` dan nyaris nol pada model pohon, mengonfirmasi bahwa tidak memperbanyak fitur selisih (`diff2, 3, 14`) sudah tepat untuk mencegah pembengkakan kolinearitas.
3. Artefak model terlatih tersedia di `experiments/experiment2/model/` (`best_rf_model_e2.pkl` berstatus *gitignored*).
