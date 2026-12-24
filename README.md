# Kilang Harga Minyak WTI
Dashboard analisis dan peramalan harga WTI (Hybrid CNN-LSTM). Analisis data dihitung dari unggahan. Evaluasi dan prediksi adalah hasil tersimpan dari notebook dan hanya tampil untuk data penelitian.

## Jalankan lokal (Python 3.12)
    python -m venv .venv
    .venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

## Unggah ke GitHub
1. Buat repository baru (Public) di github.com.
2. Pilih **uploading an existing file**, seret seluruh isi folder `wti-dashboard`, lalu **Commit changes**. Pastikan folder `.streamlit` ikut terunggah.

Atau lewat terminal di dalam folder:

    git init && git add . && git commit -m "Dashboard WTI" && git branch -M main
    git remote add origin https://github.com/USERNAME/wti-dashboard.git && git push -u origin main

## Deploy dan dapatkan link publik
1. Masuk share.streamlit.io dengan akun GitHub.
2. **Create app** → pilih repository, branch `main`, file `app.py`.
3. **Advanced settings** → Python 3.12. Isi alamat subdomain bila mau, lalu **Deploy**.
4. Link publiknya berbentuk `https://nama-pilihan.streamlit.app`. Buka lewat jendela penyamaran untuk memastikan bisa diakses tanpa login.

Data penelitian (`data/`) ikut terlihat bila repository publik.
