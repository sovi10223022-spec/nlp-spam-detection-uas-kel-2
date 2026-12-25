# Deteksi Spam Promosi Judi Online pada Live Chat YouTube Menggunakan Deep Learning: Perbandingan BiGRU dan IndoBERT

Tugas Besar (UAS) Pemrosesan Teks dan Suara Bahasa Alami (NLP)
Program Studi Informatika, STT Cipasung
Dosen Pengampu: Sinta Siti Nuriah, S.Kom
Penyusun: Sovi Rahmawati (IF VII B)
          Syaira Diva Azzahra (IF VII B)
          Nafil Riziq Ridwanullah (IF VII B)

## Tautan
- Aplikasi online: https://deteksi-spam-judol.streamlit.app
- Model (Hugging Face): https://huggingface.co/sovi10223022/indobert-spam-judol
- Laporan: https://drive.google.com/drive/folders/1ojeeO0Me62XCHmoxEi2s3GiObUzpGcyJ

## Deskripsi
Sistem klasifikasi teks untuk mendeteksi pesan promosi judi online pada live chat YouTube.
Dua model dibandingkan: BiGRU dan IndoBERT (indobenchmark/indobert-base-p1).
Label: 1 = promosi judi online (spam), 0 = bukan promosi (normal).

## Dataset
- Sumber: Kaggle, "Deteksi Judi Online" oleh yaemico
  https://www.kaggle.com/datasets/yaemico/deteksi-judi-online
- Asal data: live chat siaran langsung "Wayang Jogja Night Carnival #9" (kanal Tribun Jogja)
  https://www.youtube.com/watch?v=HQvaHRvEVbY
- Data awal 6.350 pesan. Setelah baris kosong dan duplikat dibuang: 2.627 pesan (2.597 normal dan 30 spam).
- Tujuh label dikoreksi berdasarkan definisi: label 1 hanya untuk pesan yang mempromosikan atau mengajak ke situs judi.
- Pembagian data 80:20 (stratified, random_state=42); perbandingan model memakai 5-fold cross-validation.
- Hak atas data asli ada pada pembuatnya. Tersedia di sini hanya data hasil pengolahan untuk keperluan akademik.

## Hasil (5-fold cross-validation, kelas spam)
| Model | Precision | Recall | F1 | Spam tertangkap |
|---|---|---|---|---|
| BiGRU | [0,17] | [0,60] | [0,26] | [18] dari 30 |
| IndoBERT | [0,70] | [0,77] | [0,73] | [23] dari 30 |

Catatan: spam unik hanya 30 pesan, sehingga selisih antar model belum cukup kuat sebagai kesimpulan.

## Struktur Repositori
- `01_data_cleaning_dan_split.ipynb`: pembersihan data, koreksi label, normalisasi, pembagian data
- `02_[nama notebook BiGRU].ipynb`: model BiGRU dan cross-validation
- `03_indobert.ipynb`: fine-tuning IndoBERT dan perbandingan
- `data_bersih.csv`, `train.csv`, `test.csv`: data hasil pengolahan
- `hasil_cv_bigru.csv`, `hasil_cv_indobert.csv`: hasil prediksi cross-validation
- `app.py`, `requirements.txt`: aplikasi Streamlit

## Cara Menjalankan
1. Unduh dataset dari Kaggle (tautan di atas) dan unggah ke Google Colab.
2. Jalankan notebook 01, lalu 02, lalu 03 secara berurutan (Runtime, Run all). Notebook 03 membutuhkan GPU (T4).
3. Aplikasi: `pip install -r requirements.txt`, lalu `streamlit run app.py`.

## Keterbatasan
- Spam unik hanya 30 pesan dari beberapa nama situs, sehingga angka evaluasi tidak stabil.
- Data berasal dari satu siaran YouTube dan sebagian berbahasa Jawa.
- Pembersihan teks di aplikasi hanya meniru pembersihan pada dataset, sehingga hasil bisa sedikit berbeda.
