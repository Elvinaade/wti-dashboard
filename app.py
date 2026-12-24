import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.data import ROOT, PRED, baca, data_latih, hasil, tersimpan, uji_adf

st.set_page_config("Kilang Harga Minyak WTI", "🛢️", layout="wide")
st.markdown(f"<style>{(ROOT / 'assets/style.css').read_text()}</style>", unsafe_allow_html=True)
ss = st.session_state
BIRU, JINGGA, MERAH = "#0072C6", "#D97706", "#E31B23"

def fm(v, d=2):
    return "–" if v is None else f"{v:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")

def kartu(items):
    for col, (label, val, ket) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="kc"><span>{label}</span><b>{val}</b><small>{ket}</small></div>', unsafe_allow_html=True)

def grafik(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=36, b=8), legend=dict(orientation="h"), separators=",.")
    st.plotly_chart(fig, width="stretch")

def garis(x, series, judul="", h=380):
    fig = go.Figure([go.Scatter(x=x, y=y, name=n, line=dict(color=c)) for n, y, c in series])
    fig.update_layout(title=judul, hovermode="x unified")
    grafik(fig, h)
    return fig

def muat(file, nama):
    try:
        ss.df, ss.notes = baca(file, nama)
        ss.src, ss.err = nama, None
    except ValueError as e:
        ss.err = str(e)

with st.sidebar:
    st.title("Kilang Harga Minyak WTI")
    up = st.file_uploader("Unggah data bulanan", type=["csv", "xlsx", "xls"])
    if up and ss.get("fid") != up.file_id:
        ss.fid = up.file_id
        muat(up, up.name)
    if st.button("Gunakan data contoh", width="stretch"):
        muat(ROOT / "data/data_contoh.csv", "data_contoh.csv")
    st.download_button("Unduh contoh format", (ROOT / "data/data_contoh.csv").read_bytes(), "data_contoh.csv")
    if ss.get("err"):
        st.error(ss.err)
    if "df" in ss:
        st.caption(f"Data aktif: {ss.src}")
        for n in ss.notes:
            st.warning(n)

def siap():
    if "df" not in ss:
        st.info("Unggah data atau tekan “Gunakan data contoh” di sidebar. Di ponsel, buka sidebar lewat tombol di kiri atas.")
        st.stop()
    return ss.df, ss.df.index.to_timestamp()

def beranda():
    st.title("Harga minyak WTI")
    st.write("Analisis dan peramalan harga spot West Texas Intermediate dengan Hybrid CNN-LSTM.")
    st.image(str(ROOT / "assets/kilang.png"), width="stretch")
    df, t = siap()
    bt, fc = tersimpan(df)
    wti = df.WTI
    kartu([("Harga terakhir", fm(wti.iloc[-1]), f"USD/barel · {df.index[-1]}"),
           ("Estimasi bulan berikutnya", fm(fc), f"{df.index[-1] + 1} · hasil notebook" if fc else "model belum tersedia untuk data ini"),
           ("Rentang data", str(len(df)), f"bulan · {df.index[0]} s.d. {df.index[-1]}"),
           ("Tertinggi", fm(wti.max()), f"{wti.idxmax()}")])
    a, b = st.columns(2)
    with a:
        st.subheader("WTI 12 bulan terakhir")
        grafik(go.Figure(go.Bar(x=t[-12:], y=wti[-12:], marker_color=BIRU)), 300)
    with b:
        st.subheader("Ketepatan pada data uji")
        if bt is None:
            st.info("Hasil uji tersimpan tidak berlaku untuk data ini.")
        else:
            e = (bt.prediksi - bt.aktual).abs()
            kartu([("Selisih ≤ 5 USD", f"{(e <= 5).mean():.0%}", "bulan"), ("Selisih ≤ 10 USD", f"{(e <= 10).mean():.0%}", "bulan"), ("MAPE", fm((e / bt.aktual).mean() * 100) + "%", "periode testing")])
    r = df[PRED].corrwith(wti)
    st.subheader("Ringkasan")
    st.write(f"Korelasi positif terkuat dengan WTI: **{r.idxmax()}** ({fm(r.max(), 3)}). Korelasi negatif terkuat: **{r.idxmin()}** ({fm(r.min(), 3)}). Korelasi tidak menunjukkan sebab-akibat.")

def variabel():
    st.title("Variabel penelitian")
    df, t = siap()
    a, b = st.tabs(["Variabel prediktor", "Karakteristik WTI"])
    with a:
        i, j = st.select_slider("Periode", df.index.astype(str).tolist(), (str(df.index[0]), str(df.index[-1])))
        d = df.loc[i:j]
        if len(d) < 24:
            st.warning("Pilih minimal 24 bulan.")
        else:
            r = d[PRED].corrwith(d.WTI).sort_values()
            n = st.selectbox("Prediktor", PRED)
            rank = int(r.abs().rank(ascending=False)[n])
            kartu([("Korelasi dengan WTI", fm(r[n], 3), f"peringkat {rank} dari 15 menurut |r|"), ("Minimum", fm(d[n].min()), str(d[n].idxmin())), ("Maksimum", fm(d[n].max()), str(d[n].idxmax())), ("Jumlah bulan", len(d), f"{i} s.d. {j}")])
            x = d.index.to_timestamp()
            garis(x, [(n, d[n], BIRU)], f"Time series {n}")
            m, c = np.polyfit(d[n], d.WTI, 1)
            fig = go.Figure([go.Scatter(x=d[n], y=d.WTI, mode="markers", text=d.index.astype(str), name="Bulan"), go.Scatter(x=d[n], y=m * d[n] + c, mode="lines", name="Garis regresi")])
            fig.update_layout(title=f"{n} terhadap WTI", xaxis_title=n, yaxis_title="WTI")
            grafik(fig)
            awal, orde, akhir = uji_adf(data_latih(df)[n])
            st.subheader("Uji stasioneritas ADF (data training, taraf 5%)")
            kartu([("p pada level", fm(awal, 4), "stasioner" if awal < .05 else "tidak stasioner"), ("Orde differencing", orde, ""), ("p sesudah", fm(akhir, 4), "stasioner" if akhir < .05 else "tidak stasioner")])
            sesudah = d[n]
            for _ in range(orde):
                sesudah = sesudah.diff()
            kiri, kanan = st.columns([2, 1])
            with kiri:
                garis(x, [("Sebelum", d[n], BIRU)], "Sebelum differencing", 250)
                garis(x, [("Sesudah", sesudah, "#6F8C14")], f"Sesudah differencing orde {orde}", 250)
            with kanan:
                fig = px.bar(x=r.values, y=r.index, orientation="h", color=np.where(r > 0, "positif", "negatif"), color_discrete_map={"positif": BIRU, "negatif": MERAH}, title="Hubungan positif dan negatif")
                fig.update_yaxes(categoryorder="array", categoryarray=r.index.tolist(), title="")
                grafik(fig, 520)
        cols = st.columns(3)
        for col, (h, isi) in zip(cols, [("Searah waktu", "Non-OECD Demand, CPI, dan S&P 500 naik mengikuti waktu."), ("Naik-turun mengikuti periode", "USDX dan Federal Funds Rate berubah antar periode."), ("Sebaran sempit, ekstrem jarang", "OECD Demand, Capacity Utilization, AI-GPR, dan EPU.")]):
            col.markdown(f"**{h}**\n\n{isi}")
        st.caption("Pola ini diringkas dari Bab 4 (data penelitian), bukan dihitung dari unggahan.")
    with b:
        fig = go.Figure(go.Scatter(x=t, y=df.WTI, fill="tozeroy", line=dict(color=BIRU), name="WTI"))
        for tgl, nama in [("2008-09", "Krisis keuangan global"), ("2015-01", "Kelebihan pasokan"), ("2020-03", "COVID-19"), ("2022-02", "Invasi Rusia ke Ukraina")]:
            p = pd.Period(tgl, "M")
            if p in df.index:
                fig.add_trace(go.Scatter(x=[p.to_timestamp()], y=[df.WTI[p]], mode="markers", marker=dict(size=14, color=MERAH), name=nama, showlegend=False, hovertemplate=f"{nama}<br>{tgl}: %{{y}}<extra></extra>"))
        grafik(fig, 440)
        w = df.WTI
        kartu([("Awal periode", fm(w.iloc[0]), str(w.index[0])), ("Terendah", fm(w.min()), str(w.idxmin())), ("Puncak", fm(w.max()), str(w.idxmax())), ("Aktual terakhir", fm(w.iloc[-1]), str(w.index[-1]))])

def evaluasi():
    st.title("Evaluasi model")
    siap()
    H = hasil()
    st.caption("Angka di halaman ini adalah hasil tersimpan dari notebook penelitian, tidak dihitung ulang dari unggahan.")
    model = ["CNN", "LSTM", "Hybrid CNN-LSTM"]
    a, b, c, d = st.tabs(["RMSE, MAE, MAPE", "Diebold-Mariano dan 10 seed", "Learning curve", "Konfigurasi 5-fold"])
    with a:
        for tab, v in zip(st.tabs(["Seed 42", "Rata-rata 10 seed"]), H["VV"]):
            tabel = pd.DataFrame(v, index=model, columns=["RMSE", "MAE", "MAPE (%)"])
            tab.dataframe(tabel, width="stretch")
            for col, m in zip(tab.columns(3), tabel):
                col.plotly_chart(px.bar(tabel, y=m, title=m), width="stretch", key=f"{m}{v[0][0]}")
    with b:
        st.table(pd.DataFrame([["CNN vs LSTM", "1,274", "0,2085"], ["CNN vs Hybrid", "1,726", "0,0905"], ["LSTM vs Hybrid", "0,534", "0,5961"]], columns=["Pasangan", "DM", "p"]))
        st.write("Semua p ≥ 0,05: ketiga model memiliki akurasi yang sebanding secara statistik.")
        kolom = ["Model"] + [f"{m} {x}" for m in ["RMSE", "MAE", "MAPE"] for x in ["rerata", "SB", "CV (%)"]]
        st.dataframe(pd.DataFrame(H["TAB"]["rob"], columns=kolom), hide_index=True)
    with c:
        kartu([("Training loss akhir", "0,015376", "turun 80,39%"), ("Val loss minimum", "0,022634", "epoch 22"), ("Kenaikan akhir", "+1,43%", "dari minimum"), ("Patience", "10", "epoch")])
        fig = garis(list(range(1, 33)), [("Training loss", H["loss"], BIRU), ("Validation loss", H["val_loss"], JINGGA)], "CNN-LSTM, MSE ternormalisasi")
    with d:
        st.dataframe(pd.DataFrame(H["TAB"]["hp"], columns=["Model", "Hyperparameter terbaik", "MAE", "MAPE (%)", "RMSE"]), hide_index=True, width="stretch")
        st.caption("MAE, MAPE, dan RMSE adalah hasil validasi 5-fold pada data training.")

def peramalan():
    st.title("Hasil peramalan")
    df, t = siap()
    bt, fc = tersimpan(df)
    if bt is None:
        st.warning("Model terlatih belum tersedia. Hasil tersimpan hanya berlaku untuk data penelitian, jadi tidak ada prediksi untuk data ini.")
        return
    pred = bt.prediksi.copy()
    if fc:
        pred.loc[df.index[-1] + 1] = fc
    m = st.selectbox("Bulan target", pred.index[::-1], format_func=lambda p: f"{p} · " + ("testing" if p in bt.index else "peramalan"))
    akt = df.WTI.get(m)
    if akt is None:
        akt = st.number_input("Nilai aktual (opsional)", min_value=0.0, value=None)
    s = pred[m] - akt if akt else None
    kartu([("Aktual", fm(akt), "USD/barel"), ("Prediksi", fm(pred[m]), "hasil notebook"), ("Selisih", fm(s), "prediksi − aktual"), ("Error", fm(abs(s) / akt * 100) + "%" if akt else "–", "absolut")])
    semua = st.toggle("Tampilkan seluruh data")
    akt_s = df.WTI if semua else df.WTI[bt.index[0]:]
    fig = go.Figure([go.Scatter(x=akt_s.index.to_timestamp(), y=akt_s, name="Aktual", line=dict(color=BIRU)), go.Scatter(x=pred.index.to_timestamp(), y=pred, name="Prediksi", line=dict(color=JINGGA, dash="dash"))])
    fig.add_vline(x=m.to_timestamp(), line_color=MERAH)
    fig.update_layout(hovermode="x unified")
    grafik(fig, 420)
    tabel = bt.assign(selisih=bt.prediksi - bt.aktual)
    tabel.index = tabel.index.astype(str)
    st.subheader("Error terbesar")
    st.dataframe(tabel.loc[tabel.selisih.abs().nlargest(5).index], width="stretch")
    st.subheader("Seluruh periode testing")
    st.dataframe(tabel, width="stretch", height=300)
    st.download_button("Unduh tabel", tabel.to_csv(), "prediksi_testing.csv")

st.navigation([st.Page(beranda, title="Beranda", default=True), st.Page(variabel, title="Variabel penelitian", url_path="variabel"), st.Page(evaluasi, title="Evaluasi model", url_path="evaluasi"), st.Page(peramalan, title="Hasil peramalan", url_path="peramalan")]).run()
