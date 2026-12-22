# Panduan Demo & Naskah Video PixelShift (WBS 7.2 & 7.4)

Target durasi: **10–15 menit** (tampilkan demo langsung + rekaman cadangan berlabel jika webcam terkendala).

## Rundown (Total ±12 menit)
| Waktu | Segmen | Visual / Aksi | Pembicara |
|---|---|---|---|
| 00:00 – 01:30 | Pembukaan & Konsep | Latar masalah, inspirasi (`@gazisj`), tujuan game | Nanda |
| 01:30 – 04:00 | Modul P1: Kamera & Segmentasi | Demo kalibrasi `K`, buku/botol muncul & hilang, penjelasan selisih warna + morfologi + histeresis | Firos *(atau Nanda jika solo)* |
| 04:00 – 06:30 | Modul P2: Grid, Palet & Rendering | Toggle `G`, `B` (4/8/16), `P` (8/16/32), tunjukkan `compare_blocks_4_8_16.png` & `compare_palettes_gradient.png` | Nanda |
| 06:30 – 09:00 | Modul P3 & P4: SDF & Gameplay | Demo jurang kosong → letakkan buku → diam 5 detik → jalan di lereng → angkat buku (jatuh) → capai portal menang & `R` ulang; bahas optimasi SDF (`0.77–1.06 ms`, cached `0.005 ms`), *jump buffer* `0.10 s`, dan animasi *squash & stretch* | Kasa *(atau Nanda jika solo)* |
| 09:00 – 11:00 | Evaluasi & Hasil Eksperimen | Tampilkan grafik/tabel `segmentation_eval.csv`, `visual_eval.csv`, `contact_eval_summary.png`, & FPS CSV | Nanda + tim |
| 11:00 – 12:00 | Keterbatasan & Penutup | Benda saling menutupi, sensitivitas cahaya, rencana pengembangan & kredit | Semua |

## Daftar Aset Visual yang Sudah Siap dari Skrip
- `results/rubik_demo/storyboard_4step.png` — Bukti gameplay kamera nyata 4 langkah hingga MENANG (`WBS 5.5`)
- `results/alignment/alignment_1_left_block.png` — Bukti keselarasan posisi kiri, error `0.000` sel (`WBS 5.2`)
- `results/alignment/alignment_2_center_block.png` — Bukti keselarasan posisi tengah, error `0.000` sel (`WBS 5.2`)
- `results/alignment/alignment_3_right_block.png` — Bukti keselarasan posisi kanan, error `0.000` sel (`WBS 5.2`)
- `results/visual_eval/compare_blocks_4_8_16.png` & `results/visual_eval_live/compare_blocks_4_8_16.png` — Perbandingan ukuran blok 4, 8, 16 px (`WBS 6.2`, sintetis & webcam live)
- `results/visual_eval/compare_palettes_8_16_32.png` & `results/visual_eval_live/compare_palettes_8_16_32.png` — Perbandingan palet 8, 16, 32 (`WBS 6.2`)
- `results/visual_eval/compare_palettes_gradient.png` — Perbandingan palet 8, 16, 32 pada objek bergradasi (`WBS 6.2`)
- `results/contact_eval/contact_eval_summary.png` — Grafik kesalahan kontak SDF (`0/30`) vs AABB (`8/30`) (`WBS 6.3`)
- `results/visual_eval/visual_eval.csv`, `results/visual_eval_live/visual_eval.csv`, `results/contact_eval/contact_eval.csv`, `results/segmentation_eval/segmentation_eval.csv`, serta log FPS live (`perf_live_v2.csv`, `perf_iphone.csv`)

## Naskah Ringkas Poin Bicara
### Pembukaan
> "Halo, kami dari tim PixelShift. PixelShift adalah game platformer 2D berbasis webcam tempat pemain menyusun benda fisik di depan kamera—seperti buku atau botol—untuk membangun jalur pijakan pixel art menuju portal di seberang jurang."

### Demo Alur Inti (3 Sesi Tanpa Restart)
1. Kosongkan meja → tekan **`K`** untuk kalibrasi latar.
2. Tunjukkan **jurang kosong**: coba lari & lompat ke kanan (gagal menyeberang dan respawn).
3. Letakkan buku di tengah jurang → tarik tangan → tekan **`G`** untuk perlihatkan grid & titik kontak SDF.
4. Jalankan karakter (`A`/`D`, `Spasi`) → berdiri diam 5 detik di atas buku → angkat buku (karakter langsung jatuh) → taruh kembali dan capai portal (**MENANG!**) → tekan **`R`** untuk mengulang.

### Bagian Rendering (Nanda)
> "Tantangan utama rendering adalah menjaga agar warna latar tidak ikut mencemari rata-rata warna blok benda, dan tepi visual harus selalu identik dengan batas pijakan fisika. Kami menulis sendiri algoritma *masked block averaging* dan kuantisasi *median cut* di NumPy, lalu merender layar 1280×960 menggunakan *nearest-neighbor scaling* tanpa penghalusan."

### Bagian Evaluasi & Penutup
- Bacakan angka aktual dari `visual_eval.csv` / `visual_eval_live/visual_eval.csv` (`block=8, palet=16`: 5.73 ms sintetis / 14.29 ms live), `contact_eval.csv` (SDF `0/30` salah vs AABB `8/30`), `segmentation_eval.csv` (IoU terang vs redup), dan ringkasan FPS via `python experiments/summarize_perf.py` (compute-only live 43.8 FPS; SDF 1.06 ms / 0.006 ms cached).
- Tutup dengan keterbatasan v1 (siluet tumpang tindih, tangan terbaca sebagai objek, perubahan cahaya butuh kalibrasi ulang `K` atau atur ambang `-`/`=`) serta atribusi (`Final-Project.pdf`, `@gazisj`, dan pengungkapan bantuan AI).
