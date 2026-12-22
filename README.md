# PixelShift

Game platformer 2D berbasis webcam: pemain menyusun benda fisik di depan kamera untuk membentuk jalur pijakan *pixel art* bagi karakter 2D menuju portal di seberang jurang.

## Struktur Modul
- `config.py` — Konstanta resolusi kamera (`640×480`), grid default (`80×60` dari blok `8×8`), layar `1280×960` (4:3), serta tata letak arena referensi.
- `mock_data.py` — Generator 3 objek berwarna (buku merah, botol biru, baji hijau), skenario datar/lereng/jurang kosong/gradasi palet, serta perekaman sintetis.
- `vision/` (**P1**) — `segmentation.py` (background subtraction selisih warna RGB berbobot, morfologi open/close NumPy murni, stabilisasi temporal histeresis, fungsi IoU) dan `camera.py` (antarmuka terpadu `CameraSource`, `MockSource`, `ReplaySource`).
- `rendering/` (**P2**) — `grid.py` (masked block averaging murni NumPy, warna latar tidak masuk rata-rata), `palette.py` (kuantisasi `median_cut`, `uniform`, dan `kmeans` murni NumPy untuk 8/16/32 warna), dan `renderer.py` (Pygame `1280×960`, nearest-neighbor scaling, HUD & debug overlay).
- `game/` (**P3 & P4**) — `arena.py` (tepian tetap & penggabungan mask tunggal), `sdf.py` (Signed Distance Field 2D murni NumPy + baseline AABB), dan `physics.py` (gerak, lompatan tunggal tanpa double jump, koreksi penetrasi SDF, lereng, portal menang, respawn).
- `main.py` — Integrasi seluruh modul + mode `camera` / `mock` / `replay`, perekaman `.npz`, dan pencatatan profiling CSV per frame.
- `experiments/` — Skrip reproduksi otomatis untuk WBS `5.2`, `6.1`, `6.2`, dan `6.3`.
- `tests/test_pixelshift.py` — Pengujian otomatis kontrak data & perilaku P1–P4.
- `docs/` — Naskah demo & panduan penyusunan laporan (`demo_script.md`, `report_outline.md`).

## Instalasi & Setup

### macOS / Linux
```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python check_data.py
./.venv/bin/python check_camera.py --offline
```

### Windows (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_data.py
.\.venv\Scripts\python.exe check_camera.py --offline
```

## Menjalankan Aplikasi

```bash
# Mode simulasi interaktif (tanpa webcam)
./.venv/bin/python main.py --mode mock

# Mode webcam langsung
./.venv/bin/python main.py --mode camera --camera-index 0

# Mode replay rekaman + profiling CSV
./.venv/bin/python main.py --mode replay --input results/visual_eval/shared_demo_recording.npz --log-csv results/perf_log.csv

# Rekam sesi kamera ke .npz agar eksperimen A/B/C memakai data yang sama
./.venv/bin/python main.py --mode camera --record results/live_recording.npz
```

### Kontrol Keyboard
| Tombol | Fungsi |
|---|---|
| `A` / `D` atau Panah Kiri/Kanan | Gerakkan karakter |
| `Spasi` | Lompat (hanya aktif saat berpijak; mendukung *jump buffer* 0.10 dtk) |
| `K` / `Shift+K` | Kalibrasi / kalibrasi ulang latar kamera (countdown 3 dtk / instan) |
| `F` | Bekukan (*freeze*) / cairkan pijakan kamera saat bermain |
| `V` | Tampilkan / sembunyikan pratinjau kamera kecil (*PiP*) di pojok |
| `-` / `=` | Turunkan / naikkan ambang selisih warna segmentasi secara langsung |
| `Enter` | Coba buka ulang kamera saat terjadi error |
| `R` | Ulang level / kembali ke titik awal |
| `G` | Tampilkan / sembunyikan overlay grid, titik kontak SDF, & FPS |
| `B` | Ganti ukuran blok (`4` → `8` → `16` px) |
| `P` | Ganti jumlah palet warna (`8` → `16` → `32`) |
| `C` | Simpan screenshot ke `results/screenshots/` |
| `Q` / `ESC` | Keluar |
| `1`–`5`, `[` / `]` *(khusus mode mock)* | Ganti skenario (`bridge`, `empty`, `flat`, `slope`, `palette_rich`) dan geser jembatan |

## Reproduksi Pengujian & Eksperimen

```bash
# 1. Pengujian otomatis P1–P4 (14 unit tests)
./.venv/bin/python -m unittest discover -s tests -v

# 2. WBS 5.2 — Uji keselarasan tepi visual vs pijakan SDF (3 posisi benda)
./.venv/bin/python experiments/run_alignment_check.py

# 3. WBS 6.1 — Evaluasi segmentasi IoU
#    (a) Mode sintetis:
./.venv/bin/python experiments/run_segmentation_eval.py
#    (b) Capture 5 frame terang + 5 redup dari webcam nyata & labeli manual:
./.venv/bin/python experiments/capture_and_label_seg.py --camera-index 0
./.venv/bin/python experiments/run_segmentation_eval.py --npz results/segmentation_eval/real_lighting_5plus5.npz

# 4. WBS 6.2 — Evaluasi visual blok (4/8/16) & palet (8/16/32) + waktu render
./.venv/bin/python experiments/run_visual_eval.py

# 5. WBS 6.3 — Perbandingan kontak SDF vs AABB pada 30 titik uji
./.venv/bin/python experiments/run_contact_eval.py

# 6. P5 — Benchmark 60 detik (block=8 dan pembanding grid lebih kasar block=16)
./.venv/bin/python main.py --mode camera --block-size 8 --benchmark-seconds 60 --log-csv results/perf_live_b8.csv
./.venv/bin/python main.py --mode camera --block-size 16 --benchmark-seconds 60 --log-csv results/perf_live_b16.csv
./.venv/bin/python experiments/summarize_perf.py

# 7. WBS 7.5 — Bungkus & verifikasi arsip pengumpulan final (.zip)
./.venv/bin/python experiments/package_submission.py --group-name "PixelShift"
```

## Kontrak Data Antarmodul
| Data | Format NumPy | Keterangan |
|---|---|---|
| `frame` | `(480, 640, 3)` `uint8` RGB | Orientasi `[y, x]`, asal kiri atas |
| `mask` | `(480, 640)` `bool` | `True` = piksel objek |
| `pixel_frame` | `(60, 80, 3)` `uint8` RGB | Warna rata-rata piksel objek saja (default blok `8×8`) |
| `pixel_mask` | `(60, 80)` `bool` | `True` jika ≥ 50% area blok terisi (`≥ 32` px) |
| `sdf` | `(60, 80)` `float32` | Jarak bertanda dalam satuan sel (`> 0` kosong, `< 0` padat, `0` batas) |

## Atribusi & Bantuan Eksternal
- Acuan proyek: *Final-Project.pdf*, bagian 2 dan 4–7.
- Inspirasi interaksi: `@gazisj`, Instagram Reel `DgK23-ARbzS`.
- Library pendukung: Python, NumPy, OpenCV (`opencv-python`), `pygame-ce`.
- Inti algoritma segmentasi, morfologi, stabilisasi temporal, sampling grid, kuantisasi palet, SDF 2D, dan respons kontak ditulis sendiri di dalam modul `vision/`, `rendering/`, dan `game/`.
- Starter awal dan implementasi kode disusun dengan bantuan asisten AI; harap dokumentasikan kontribusi aktual anggota serta penggunaan bantuan eksternal di `report.pdf` sesuai ketentuan mata kuliah.
