# Kerangka & Data Laporan (`report.pdf`, WBS 7.1)

Format wajib PRD: **6–8 halaman, ACM SIGGRAPH atau TOG**.

## Struktur yang Disarankan
1. **Abstract & Introduction** — Motivasi interaksi fisik-ke-digital, inspirasi `@gazisj`, ruang lingkup v1 (1 arena, 1 karakter, benda buram kontras).
2. **System Architecture & Data Contract** — Diagram pipeline `A (vision) -> B (rendering) -> C (game/SDF) -> B (display)`, format NumPy `(480,640,3)`, `(60,80)`, layar `1280×960`.
3. **Methodology (Self-Written Algorithms)**:
   - *P1 Segmentasi*: jarak warna RGB berbobot, morfologi open/close 3×3 NumPy, stabilisasi temporal dengan pemungutan suara + histeresis.
   - *P2 Visualisasi*: *masked block averaging* (`≥50%` cakupan, `uint32` sum, anti-leak warna latar), kuantisasi *median cut* hanya pada piksel objek aktif, *nearest-neighbor scaling* 4:3.
   - *P3 & P4 Fisika*: SDF 2D Euclidean dari batas sel (satuan sel, `+` kosong / `-` padat / `0` batas), interpolasi bilinear & gradien normal untuk resolusi penetrasi iteratif, sub-stepping 4×, single jump & portal/respawn.
4. **Validation & Experiments**:
   - *Uji Penerimaan P1–P4* (termasuk tangkapan layar 3 posisi benda dari `results/alignment/`).
   - *Eksperimen A (`WBS 6.1`)*: IoU cahaya terang vs redup + FPS *(lengkapi dengan foto webcam nyata + ground-truth manual!)*.
   - *Eksperimen B (`WBS 6.2`)*: Tabel & gambar perbandingan blok `4/8/16` dan palet `8/16/32` dari `results/visual_eval/`.
   - *Eksperimen C (`WBS 6.3`)*: Tabel kesalahan SDF vs AABB pada 30 titik dari `results/contact_eval/`.
   - *Profiling P5*: Rata-rata ms per tahap & FPS dari `results/perf_60s.csv`.
5. **Discussion, Limitations & Failure Cases** — Benda saling menutupi, tangan terbaca sebagai objek, sensitivitas cahaya, trade-off ukuran blok vs FPS.
6. **Conclusion & Future Work** — Level tambahan, moving-platform carry, deteksi tipe benda.
7. **References, Attribution & External Assistance Disclosure** — `Final-Project.pdf` (bag. 2 & 4–7), `@gazisj` Reel `DgK23-ARbzS`, NumPy, OpenCV, `pygame-ce`, serta penjelasan jujur bagian mana yang dibantu AI.
