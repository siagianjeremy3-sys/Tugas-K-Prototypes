"""
Segmentasi Pelanggan Telco dengan K-Prototypes
Konversi dari notebook: Tugas_K_Prototypes_Jeremy_Posdo_Noah_Siagian_5003241055.ipynb

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run streamlit_app.py
"""

import io
import os
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from kmodes.kprototypes import KPrototypes
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Segmentasi Pelanggan Telco - K-Prototypes",
    page_icon="📊",
    layout="wide",
)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

DEFAULT_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REQUIRED_COLS = ["customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
PALETTE = ["#1b9aaa", "#d1495b", "#f4a259", "#6a4c93", "#2e933c", "#8d99ae", "#e07a5f", "#3d405b"]
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


# ----------------------------------------------------------------------------
# Fungsi-fungsi (sama dengan logika di notebook)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def preprocess(df_raw: pd.DataFrame):
    """Preprocessing: TotalCharges -> numerik, SeniorCitizen -> Yes/No, pisahkan Churn."""
    df = df_raw.copy()

    tc_str = df["TotalCharges"].astype(str).str.strip()
    kosong = df[tc_str == ""]
    info_kosong = {
        "n_nan": int(df_raw.isna().sum().sum()),
        "n_kosong": int(len(kosong)),
        "tenure_unik": sorted(kosong["tenure"].unique().tolist()),
    }

    df["TotalCharges"] = pd.to_numeric(tc_str, errors="coerce").fillna(0)
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    churn = df["Churn"].copy()
    X = df.drop(columns=["customerID", "Churn"])
    cat_cols = [c for c in X.columns if c not in NUM_COLS]
    return X, churn, cat_cols, info_kosong


def build_matrix(X, cat_cols):
    """Standarisasi numerik; urutan kolom: numerik dulu, lalu kategorik."""
    scaler = StandardScaler()
    X_std = X.copy()
    X_std[NUM_COLS] = scaler.fit_transform(X[NUM_COLS])
    X_mat = X_std[NUM_COLS + cat_cols].to_numpy(dtype=object)
    cat_idx = list(range(len(NUM_COLS), len(NUM_COLS) + len(cat_cols)))
    return X_std, X_mat, cat_idx, scaler


def gower_matrix(Xnum, Xcat):
    """Jarak Gower: numerik = |selisih|/rentang, kategorik = 0/1, lalu dirata-ratakan."""
    n = Xnum.shape[0]
    D = np.zeros((n, n))
    rentang = np.ptp(Xnum, axis=0)
    rentang[rentang == 0] = 1.0  # hindari pembagian nol
    for j in range(Xnum.shape[1]):
        D += np.abs(Xnum[:, j][:, None] - Xnum[:, j][None, :]) / rentang[j]
    for j in range(Xcat.shape[1]):
        D += Xcat[:, j][:, None] != Xcat[:, j][None, :]
    return D / (Xnum.shape[1] + Xcat.shape[1])


@st.cache_data(show_spinner=False)
def sample_gower(X, cat_cols, n_samp):
    """Matriks Gower pada subsampel (seed 0, seperti notebook) untuk silhouette."""
    rng = np.random.default_rng(0)
    n_samp = min(n_samp, len(X))
    samp = rng.choice(len(X), n_samp, replace=False)
    D = gower_matrix(X[NUM_COLS].to_numpy(float)[samp], X[cat_cols].to_numpy()[samp])
    return D, samp


@st.cache_data(show_spinner=False)
def evaluate_k(X, cat_cols, k, n_init, seed, n_samp):
    """Fit K-Prototypes untuk satu nilai k, kembalikan (cost, silhouette Gower)."""
    _, X_mat, cat_idx, _ = build_matrix(X, cat_cols)
    D, samp = sample_gower(X, cat_cols, n_samp)
    kp = KPrototypes(n_clusters=k, init="Cao", n_init=n_init, random_state=seed)
    lab = kp.fit_predict(X_mat, categorical=cat_idx)
    sil = silhouette_score(D, lab[samp], metric="precomputed")
    return float(kp.cost_), float(sil)


@st.cache_data(show_spinner=False)
def fit_final(X, cat_cols, K, n_init, seed, gamma):
    """Model final K-Prototypes."""
    _, X_mat, cat_idx, _ = build_matrix(X, cat_cols)
    kp = KPrototypes(n_clusters=K, init="Cao", n_init=n_init, random_state=seed, gamma=gamma)
    labels_raw = kp.fit_predict(X_mat, categorical=cat_idx)
    return labels_raw, kp.cluster_centroids_, float(kp.cost_), int(kp.n_iter_), float(kp.gamma)


def annotate_bars(ax, fmt="{:.0f}"):
    for p in ax.patches:
        ax.annotate(
            fmt.format(p.get_height()),
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
        )


# ----------------------------------------------------------------------------
# Sidebar: input data & parameter
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Pengaturan")

uploaded = st.sidebar.file_uploader(
    "Unggah dataset (CSV)",
    type="csv",
    help="Telco Customer Churn: WA_Fn-UseC_-Telco-Customer-Churn.csv",
)

st.sidebar.subheader("Penentuan K")
k_max = st.sidebar.slider("Rentang k: 2 sampai", 3, 10, 8)
n_init_elbow = st.sidebar.number_input("n_init (pencarian k)", 1, 20, 3)
n_samp = st.sidebar.number_input("Ukuran subsampel silhouette", 500, 4000, 2000, step=500)

st.sidebar.subheader("Model Final")
K = st.sidebar.slider("Jumlah klaster (K)", 2, 8, 3)
n_init_final = st.sidebar.number_input("n_init (model final)", 1, 30, 10)
seed = st.sidebar.number_input("random_state", 0, 9999, 42)
use_gamma = st.sidebar.checkbox("Atur gamma manual", value=False, help="Jika tidak dicentang, dipakai default Huang.")
gamma_val = st.sidebar.number_input("gamma", 0.01, 10.0, 0.5, step=0.05) if use_gamma else None

# ----------------------------------------------------------------------------
# Pembacaan file
# ----------------------------------------------------------------------------
st.title("📊 Segmentasi Pelanggan Telco dengan K-Prototypes")
st.caption("Klasterisasi data campuran (numerik + kategorik). Variabel Churn tidak dipakai untuk klasterisasi, hanya untuk profiling.")

if uploaded is not None:
    df = pd.read_csv(uploaded)
elif os.path.exists(DEFAULT_FILE):
    df = pd.read_csv(DEFAULT_FILE)
else:
    st.info("Unggah file **WA_Fn-UseC_-Telco-Customer-Churn.csv** melalui sidebar untuk memulai.")
    st.stop()

missing = [c for c in REQUIRED_COLS if c not in df.columns]
if missing:
    st.error(f"Kolom berikut tidak ditemukan pada dataset: {missing}")
    st.stop()

X, churn, cat_cols, info_kosong = preprocess(df)
X_std, X_mat, cat_idx, scaler = build_matrix(X, cat_cols)

tab_data, tab_eda, tab_k, tab_model, tab_viz, tab_interp = st.tabs(
    ["1. Data & Preprocessing", "2. Eksplorasi", "3. Penentuan K", "4. Model & Profiling", "5. Visualisasi", "6. Interpretasi"]
)

# ----------------------------------------------------------------------------
# Tab 1: Data & preprocessing
# ----------------------------------------------------------------------------
with tab_data:
    st.subheader("Pembacaan Data")
    st.write(f"Dimensi data: **{df.shape[0]:,} baris × {df.shape[1]} kolom**")
    st.dataframe(df.head(), width="stretch")

    st.subheader("Info Data")
    buf = io.StringIO()
    df.info(buf=buf)
    st.text(buf.getvalue())

    st.subheader("Preprocessing")
    st.write(f"Sel kosong (NaN): **{info_kosong['n_nan']}**")
    st.write(
        f"Baris `TotalCharges` kosong (berisi spasi): **{info_kosong['n_kosong']}** "
        f"| tenure unik pada baris tsb: **{info_kosong['tenure_unik']}**"
    )
    st.caption("Baris tersebut adalah pelanggan baru (tenure 0), sehingga `TotalCharges` diisi 0. `SeniorCitizen` dipetakan 0/1 → No/Yes.")
    c1, c2 = st.columns(2)
    c1.write(f"**Variabel numerik** ({len(NUM_COLS)}):")
    c1.write(NUM_COLS)
    c2.write(f"**Variabel kategorik** ({len(cat_cols)}):")
    c2.write(cat_cols)

    st.subheader("Input K-Prototypes")
    st.write(f"Bentuk matriks: **{X_mat.shape}**")
    st.write(f"Indeks kolom kategorik: `{cat_idx}`")

# ----------------------------------------------------------------------------
# Tab 2: Eksplorasi
# ----------------------------------------------------------------------------
with tab_eda:
    st.subheader("Distribusi Variabel Numerik dan Churn")
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    for a, c in zip(ax[:3], NUM_COLS):
        sns.histplot(X[c], bins=30, ax=a, color="#1b9aaa")
        a.set_title(f"Distribusi {c}")
    churn.value_counts().plot(kind="bar", ax=ax[3], color=["#1b9aaa", "#d1495b"], rot=0)
    ax[3].set_title("Churn (tidak dipakai untuk klasterisasi)")
    annotate_bars(ax[3])
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(X[NUM_COLS].describe().round(2), width="stretch")

    st.subheader("Korelasi antarvariabel numerik")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.heatmap(X[NUM_COLS].corr(), annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax)
    ax.set_title("Korelasi variabel numerik")
    st.pyplot(fig)
    plt.close(fig)
    st.markdown(
        "`TotalCharges` berkorelasi tinggi dengan `tenure` dan `MonthlyCharges` karena secara kasar merupakan hasil kali "
        "keduanya. Variabel ini tetap dipertahankan sesuai struktur dataset, tetapi perlu diingat bahwa ia membuat dimensi "
        '"nilai pelanggan" mendapat bobot sedikit lebih besar pada jarak numerik.'
    )

# ----------------------------------------------------------------------------
# Tab 3: Penentuan K
# ----------------------------------------------------------------------------
with tab_k:
    st.subheader("Menentukan Jumlah Klaster (K)")
    st.markdown(
        "Dua kriteria dipakai: **Elbow** (cost K-Prototypes) dan **Silhouette** dengan **jarak Gower** pada subsampel "
        "(numerik = |selisih|/rentang, kategorik = 0/1, dirata-ratakan)."
    )
    st.warning("Proses ini bisa memakan waktu beberapa menit, karena K-Prototypes dijalankan untuk setiap k.")

    if st.button("▶️ Jalankan pencarian k", type="primary"):
        rows = []
        bar = st.progress(0.0, text="Memulai...")
        ks = list(range(2, k_max + 1))
        for i, k in enumerate(ks):
            bar.progress(i / len(ks), text=f"Menghitung k = {k} ...")
            cost, sil = evaluate_k(X, cat_cols, k, int(n_init_elbow), int(seed), int(n_samp))
            rows.append((k, cost, sil))
        bar.progress(1.0, text="Selesai")
        st.session_state["tabel_k"] = pd.DataFrame(rows, columns=["k", "cost", "silhouette"])

    if "tabel_k" in st.session_state:
        tabel_k = st.session_state["tabel_k"]
        st.dataframe(tabel_k.style.format({"cost": "{:.1f}", "silhouette": "{:.4f}"}), width="stretch")

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(tabel_k.k, tabel_k.cost, "o-", color="#d1495b")
        ax[0].set(title="Metode Elbow", xlabel="Jumlah klaster (k)", ylabel="Cost")
        ax[1].plot(tabel_k.k, tabel_k.silhouette, "o-", color="#1b9aaa")
        ax[1].set(title="Silhouette (jarak Gower)", xlabel="Jumlah klaster (k)", ylabel="Silhouette")
        best = tabel_k.loc[tabel_k.silhouette.idxmax(), "k"]
        ax[1].axvline(best, ls="--", color="gray")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.success(f"k dengan silhouette tertinggi: **{int(best)}**")

    st.markdown(
        "**Keputusan pada notebook: k = 3.** Penurunan cost paling tajam terjadi dari k = 2 ke k = 3 (±27%), sesudahnya "
        "melandai, dan silhouette mencapai puncak jelas di k = 3 (≈0,30) lalu turun untuk k ≥ 4. Nilai ±0,30 menunjukkan "
        "struktur klaster yang cukup masuk akal, bukan sangat tegas, wajar untuk data perilaku pelanggan dengan banyak "
        "variabel kategorik."
    )

# ----------------------------------------------------------------------------
# Model final (dijalankan sekali untuk tab 4-6)
# ----------------------------------------------------------------------------
with st.spinner(f"Melatih model final K-Prototypes (K = {K}) ..."):
    labels_raw, centroids, cost, n_iter, gamma_used = fit_final(
        X, cat_cols, int(K), int(n_init_final), int(seed), gamma_val
    )

# Urutkan label klaster berdasarkan rata-rata MonthlyCharges (naik) agar penomoran stabil
urut = X.assign(c=labels_raw).groupby("c")["MonthlyCharges"].mean().sort_values().index
peta = {lama: baru + 1 for baru, lama in enumerate(urut)}

hasil_df = X.copy()
hasil_df["Cluster"] = pd.Series(labels_raw).map(peta).values
hasil_df["Churn"] = churn.values

# Prototype (pusat klaster) dikembalikan ke skala asli
proto = pd.DataFrame(centroids, columns=NUM_COLS + cat_cols)
proto[NUM_COLS] = scaler.inverse_transform(proto[NUM_COLS].astype(float))
proto.index = [peta[i] for i in range(K)]
proto = proto.sort_index()
proto.index.name = "Cluster"

cluster_ids = sorted(hasil_df["Cluster"].unique())
warna = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(cluster_ids)}

ukuran = hasil_df["Cluster"].value_counts().sort_index()
ringkas = pd.DataFrame({"Jumlah": ukuran, "Persen (%)": (ukuran / len(hasil_df) * 100).round(1)})
ringkas.index.name = "Cluster"
churn_rate = hasil_df.groupby("Cluster")["Churn"].apply(lambda s: (s == "Yes").mean() * 100).round(1)
churn_rate.name = "Churn rate (%)"

dummies = pd.get_dummies(hasil_df[cat_cols]).astype(float)
prop = dummies.groupby(hasil_df["Cluster"]).mean().T * 100

# ----------------------------------------------------------------------------
# Tab 4: Model & profiling
# ----------------------------------------------------------------------------
with tab_model:
    st.subheader("Model Final K-Prototypes")
    m1, m2, m3 = st.columns(3)
    m1.metric("Cost akhir", f"{cost:,.1f}")
    m2.metric("Iterasi", n_iter)
    m3.metric("Gamma yang dipakai", f"{gamma_used:.4f}")

    st.subheader("Prototype (pusat klaster, skala asli)")
    proto_disp = proto.copy()
    proto_disp[NUM_COLS] = proto_disp[NUM_COLS].astype(float).round(2)
    st.dataframe(proto_disp.T.astype(str), width="stretch", height=500)

    st.subheader("Profiling Klaster")
    st.markdown("**Ukuran klaster**")
    st.dataframe(ringkas, width="stretch")

    st.markdown("**Statistik variabel numerik per klaster**")
    profil_num = hasil_df.groupby("Cluster")[NUM_COLS].agg(["mean", "median"]).round(1)
    profil_num.columns = [f"{a} ({b})" for a, b in profil_num.columns]
    st.dataframe(profil_num, width="stretch")

    st.markdown("**Churn rate per klaster**")
    st.dataframe(churn_rate.to_frame(), width="stretch")

    st.markdown("**Proporsi tiap kategori pada setiap klaster (%)**")
    st.dataframe(prop.round(0).astype(int), width="stretch", height=500)

    st.download_button(
        "⬇️ Unduh hasil klaster (CSV)",
        data=hasil_df.assign(customerID=df["customerID"].values).to_csv(index=False).encode("utf-8"),
        file_name="hasil_klaster_kprototypes.csv",
        mime="text/csv",
    )

# ----------------------------------------------------------------------------
# Tab 5: Visualisasi
# ----------------------------------------------------------------------------
with tab_viz:
    st.subheader("Variabel numerik per klaster")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, c in zip(ax, NUM_COLS):
        sns.boxplot(
            data=hasil_df, x="Cluster", y=c, order=cluster_ids,
            hue="Cluster", palette=warna, legend=False, ax=a,
        )
        a.set_title(f"{c} per klaster")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Ukuran klaster dan churn rate")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ukuran.plot(kind="bar", ax=ax[0], color=[warna[i] for i in ukuran.index], rot=0)
    ax[0].set(title="Ukuran klaster", ylabel="Jumlah pelanggan")
    annotate_bars(ax[0])
    churn_rate.plot(kind="bar", ax=ax[1], color=[warna[i] for i in churn_rate.index], rot=0)
    ax[1].axhline((churn == "Yes").mean() * 100, ls="--", color="gray", label="Rata-rata keseluruhan")
    ax[1].set(title="Churn rate per klaster", ylabel="%")
    ax[1].legend()
    annotate_bars(ax[1], "{:.1f}%")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Komposisi kategori per klaster")
    fig, ax = plt.subplots(figsize=(6.5, 13))
    sns.heatmap(prop, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={"label": "% pelanggan dalam klaster"}, ax=ax)
    ax.set_title("Komposisi kategori per klaster")
    ax.set_ylabel("")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Proyeksi PCA 2D")
    st.caption("Numerik terstandarisasi + kategorik one-hot, hanya untuk visualisasi.")
    Z = np.hstack([X_std[NUM_COLS].to_numpy(float), pd.get_dummies(X[cat_cols]).to_numpy(float)])
    pca = PCA(n_components=2, random_state=int(seed))
    Z2 = pca.fit_transform(Z)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for c in cluster_ids:
        m = (hasil_df.Cluster == c).to_numpy()
        ax.scatter(Z2[m, 0], Z2[m, 1], s=7, alpha=0.5, color=warna[c], label=f"Cluster {c}")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.set_title("Sebaran klaster pada proyeksi PCA")
    ax.legend(markerscale=3)
    st.pyplot(fig)
    plt.close(fig)

# ----------------------------------------------------------------------------
# Tab 6: Interpretasi & kesimpulan
# ----------------------------------------------------------------------------
with tab_interp:
    st.subheader("Interpretasi Klaster")
    st.write(f"Rata-rata churn seluruh pelanggan: **{(churn == 'Yes').mean() * 100:.1f}%**")

    if K == 3:
        st.markdown(
            """
**Cluster 1: pelanggan telepon saja.** Tagihan paling murah, hampir semuanya tidak memakai internet, tenure menengah, dan sebagian besar bukan lansia (96% non-senior). Churn paling rendah (7,3%), jauh di bawah rata-rata. Segmen stabil dengan nilai pendapatan per pelanggan kecil.

**Cluster 2: pelanggan baru dengan kontrak bulanan.** Segmen terbesar dan paling bermasalah. Tenure pendek, 86% berkontrak bulanan, setengahnya membayar dengan *electronic check*, dan sangat sedikit yang memakai layanan keamanan atau tech support walaupun sudah berlangganan internet. Churn 43,8%, hampir **dua kali lipat** rata-rata keseluruhan.

**Cluster 3: pelanggan loyal premium.** Tenure terpanjang, tagihan bulanan tertinggi, memakai banyak layanan sekaligus, dan kebanyakan berkontrak 1-2 tahun dengan pembayaran otomatis. Meski nilai pelanggannya tertinggi, churn-nya hanya 14,7%.
"""
        )
        st.caption("Interpretasi di atas berasal dari hasil notebook (K = 3, init Cao, n_init = 10, random_state = 42, gamma default).")
    else:
        st.info(
            "Interpretasi tertulis pada notebook hanya berlaku untuk **K = 3**. Untuk K lain, baca profil klaster "
            "pada tab *Model & Profiling* dan *Visualisasi*."
        )

    st.subheader("Kesimpulan dan Catatan")
    st.markdown(
        """
- K-Prototypes dengan **k = 3** (dipilih lewat elbow dan silhouette Gower) membagi 7.043 pelanggan menjadi tiga segmen yang berbeda jelas secara numerik maupun kategorik.
- Churn **tidak** dipakai saat klasterisasi, tetapi tingkat churn antarklaster berbeda sangat jauh. Ini bukti eksternal bahwa segmen yang terbentuk bermakna secara bisnis.
- **Catatan metodologis:**
  1. Hasil K-Prototypes bergantung pada inisialisasi, sehingga dipakai `init="Cao"`, `n_init=10`, dan `random_state=42` agar dapat direproduksi.
  2. Nilai $\\gamma$ memengaruhi hasil, dan di sini memakai default Huang (0,5).
  3. Silhouette ≈0,30 menandakan klaster tidak terpisah sempurna, jadi segmen sebaiknya dibaca sebagai kecenderungan, bukan batas tegas.
"""
    )
