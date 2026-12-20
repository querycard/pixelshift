# PixelShift | Fondasi tim

Kasa memulai WBS 1.1 dan 1.2. Firos menangani kamera dan integrasi, Nanda rendering, Kasa fisika serta animasi. Folder modul masih kosong selain penanda package. Simpan demo pribadi di folder terpisah.

## 1.1 — Menjalankan proyek di Windows

Gunakan Python 3.12 dan Git. Jalankan PowerShell di folder yang berisi README.md.

    git init -b main
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -c "import pygame, cv2, numpy"
    .\.venv\Scripts\python.exe check_camera.py --offline
    .\.venv\Scripts\python.exe check_camera.py

Setiap anggota membuat .venv sendiri. Git init hanya untuk pembuat repo baru. Jika repo tim sudah ada, salin file yang diperlukan ke clone tim tanpa menimpa kerja anggota lain dan lewati git init.

Pastikan gambar bergerak dan warna sesuai. Tekan Q untuk menutup. Jika kamera gagal, tutup aplikasi lain, periksa izin kamera untuk aplikasi desktop di Windows dan coba check_camera.py --index 1. Mode --offline hanya memeriksa konversi BGR menjadi RGB dan ukuran.

    git status --short
    git add .gitignore README.md requirements.txt config.py check_camera.py vision/__init__.py rendering/__init__.py game/__init__.py
    git commit -m "Set up PixelShift environment and camera preview"

Untuk repo baru, buat satu remote privat kosong tanpa README atau license. Ganti URL_REPO_TIM dengan URL Git sebenarnya, lalu jalankan perintah ini sekali. Beri Firos dan Nanda akses tulis.

    git remote add origin URL_REPO_TIM
    git push -u origin main

## 1.2 — Menyepakati data

| Data | Format NumPy | Pemakai |
|---|---|---|
| frame | (480, 640, 3) uint8 RGB | Firos ke Nanda |
| mask | (480, 640) bool | Firos ke Nanda |
| pixel_frame | (60, 80, 3) uint8 RGB | Nanda untuk tampilan |
| pixel_mask | (60, 80) bool | Nanda ke Kasa |

Indeks [y, x], asal kiri atas. X bertambah ke kanan, Y ke bawah. True berarti padat. Satu sel mewakili 8 × 8 piksel. Usulan ambang 32 piksel objek per sel. Warna blok dirata-ratakan dari piksel objek saja. Kamera fisik boleh punya resolusi lain. Samakan orientasi frame dan mask.

1. Isi TODO 1.2a di config.py. Hitung tinggi dan lebar grid dengan pembagian bulat.
2. Di mock_data.py, biarkan scene() untuk demo Kasa. Kerjakan create_mock_scene() mulai dari contoh buku merah. Gunakan pola [y:y+tinggi, x:x+lebar] untuk frame dan mask.
3. Jalankan pemeriksa setelah setiap perubahan. TODO pertama yang belum sesuai akan muncul.

    .\.venv\Scripts\python.exe check_data.py

Setelah lulus, simpan perubahan dan kirim ke repo tim.

    git add config.py mock_data.py check_data.py
    git commit -m "Define shared frame and mask formats with three mock objects"
    git push

Kirim hasil tes dan format data ke grup. WBS 1.3 dilanjutkan terpisah dengan mock_data_kasa.py. File latihan tersebut bergantung pada demo pribadi. Jangan menimpa mock_data.py saat menggabungkan modul.

## Kredit

Starter dan pemeriksa disusun dengan bantuan ChatGPT. Dokumentasikan bantuan eksternal dan kontribusi aktual di laporan. Komponen pendukung memakai Python, NumPy, OpenCV dan pygame-ce.
