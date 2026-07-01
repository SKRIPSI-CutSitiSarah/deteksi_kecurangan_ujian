import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend
import io, textwrap, datetime

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Deteksi Kecurangan Ujian",
    page_icon="🔍",
    layout="wide",
)

# ─────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace; }

.stApp { background-color: #0d0f14; color: #e8eaf0; }
section[data-testid="stSidebar"] { background-color: #13161e; border-right: 1px solid #2a2d3a; }

.metric-card {
    background: linear-gradient(135deg, #1a1d27 0%, #1e2130 100%);
    border: 1px solid #2a2d3a; border-radius: 12px;
    padding: 20px 24px; margin-bottom: 12px;
}
.metric-card .label {
    font-size: 11px; font-family: 'Space Mono', monospace;
    letter-spacing: 2px; text-transform: uppercase;
    color: #6b7280; margin-bottom: 6px;
}
.metric-card .value { font-size: 32px; font-weight: 700; font-family: 'Space Mono', monospace; }

.section-header {
    font-family: 'Space Mono', monospace; font-size: 11px;
    letter-spacing: 3px; text-transform: uppercase;
    color: #6b7280; margin-bottom: 16px;
    padding-bottom: 8px; border-bottom: 1px solid #2a2d3a;
}
.info-box {
    background: #1a1d2780; border-left: 3px solid #6366f1;
    border-radius: 0 8px 8px 0; padding: 12px 16px;
    margin: 12px 0; font-size: 14px; color: #9ca3af;
}
.alert-box {
    background: #ff2d5510; border-left: 3px solid #ff2d55;
    border-radius: 0 8px 8px 0; padding: 12px 16px;
    margin: 12px 0; font-size: 14px; color: #ff6b80;
}
.suspicious-table {
    background: #1a1d27; border-radius: 10px;
    border: 1px solid #2a2d3a; padding: 0; overflow: hidden; margin-bottom: 16px;
}
.suspicious-table table { width: 100%; border-collapse: collapse; }
.suspicious-table th {
    background: #ff2d5520; color: #ff6b80;
    font-family: 'Space Mono', monospace; font-size: 11px;
    letter-spacing: 1px; text-transform: uppercase;
    padding: 10px 14px; border-bottom: 1px solid #2a2d3a; text-align: left;
}
.suspicious-table td {
    padding: 9px 14px; font-size: 13px; color: #e8eaf0;
    border-bottom: 1px solid #1e2130;
}
.suspicious-table tr:last-child td { border-bottom: none; }
.suspicious-table tr:hover td { background: #ff2d5508; }

.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white; border: none; border-radius: 8px;
    padding: 10px 24px; font-family: 'Space Mono', monospace;
    font-size: 13px; letter-spacing: 1px; cursor: pointer;
    width: 100%; transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }
hr { border-color: #2a2d3a; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────
st.markdown("## 🔍 DETEKSI KECURANGAN UJIAN")
st.markdown("**Sistem Analisis Pola Jawaban — K-Means Clustering**")
st.markdown('<hr>', unsafe_allow_html=True)


# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Konfigurasi")
    st.markdown('<div class="section-header">Upload Data</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload file CSV ujian", type=["csv"],
        help="Format: Timestamp, NAMA, Score, kolom jawaban (TRUE/FALSE)"
    )

    st.markdown('<div class="section-header">Parameter Analisis</div>', unsafe_allow_html=True)

    sim_threshold = st.slider(
    "Threshold Similarity → Tinggi",
    0.50, 0.99, 0.85, 0.01   # dari 0.75 → 0.85
)

    dev_threshold = st.slider(
    "Threshold Deviasi → Rendah",
    0, 30, 3, 1   # dari 5 → 3
)
    n_answer_col_start = st.number_input(
        "Kolom jawaban mulai (indeks)", min_value=1, max_value=10, value=4
    )
    n_answer_col_end = st.number_input(
        "Abaikan N kolom terakhir", min_value=0, max_value=10, value=3
    )

    run_btn = st.button("🚀 JALANKAN ANALISIS")


# ─────────────────────────────────────────
#  HELPER — LABELING (diperbaiki)
# ─────────────────────────────────────────
def assign_labels(df, cluster_analysis, sim_threshold, dev_threshold):
    """
    Logika labeling berdasarkan composite suspicion score:
    - Cluster paling mencurigakan (suspicion tinggi):
        similarity >= threshold → Tinggi, else → Rendah
    - Cluster tengah → Rendah
    - Cluster paling aman:
        deviation <= dev_threshold → Rendah (pola terlalu mirip), else → Tidak
    """
    ca = cluster_analysis.copy()
    sim_max = ca['similarity'].max() or 1
    dev_max = ca['deviation'].max() or 1
    var_max = ca['answer_variance'].max() or 1

    ca['suspicion'] = (
        ca['similarity'] / sim_max * 0.5 +
        (1 - ca['deviation'] / dev_max) * 0.3 +
        (1 - ca['answer_variance'] / var_max) * 0.2
    )

    ranked            = ca['suspicion'].sort_values(ascending=False)
    most_suspicious   = ranked.index[0]
    least_suspicious  = ranked.index[-1]

    def label(row):
        c = row['cluster_final']
        if c == most_suspicious:
            return "Tinggi" if row['similarity'] >= sim_threshold else "Rendah"
        elif c == least_suspicious:
            return "Rendah" if row['deviation'] <= dev_threshold else "Tidak"
        else:
            return "Rendah"

    df['kecurangan_level'] = df.apply(label, axis=1)
    return df, ca


# ─────────────────────────────────────────
#  HELPER — CHARTS
# ─────────────────────────────────────────
COLOR_MAP = {'Tidak': '#10b981', 'Rendah': '#f59e0b', 'Tinggi': '#ff2d55'}

def dark_fig(figsize=(7, 4.5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor('#13161e')
    ax.set_facecolor('#1a1d27')
    ax.tick_params(colors='#6b7280')
    for spine in ax.spines.values():
        spine.set_edgecolor('#2a2d3a')
    return fig, ax

def make_scatter(df, x_col, y_col, title, xlabel, ylabel):
    fig, ax = dark_fig()
    for level, color in COLOR_MAP.items():
        mask = df['kecurangan_level'] == level
        ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col],
                   c=color, label=level, s=60, alpha=0.85, edgecolors='none')
    ax.set_xlabel(xlabel, color='#9ca3af')
    ax.set_ylabel(ylabel, color='#9ca3af')
    ax.set_title(title, color='#e8eaf0', fontsize=13, pad=12)
    legend = ax.legend(title="Kecurangan", facecolor='#1e2130',
                       labelcolor='#e8eaf0', edgecolor='#2a2d3a')
    legend.get_title().set_color('#6b7280')
    plt.tight_layout()
    return fig

def make_pie(counts, title):
    colors = [COLOR_MAP.get(c, '#6b7280') for c in counts.index]
    fig, ax = dark_fig((5, 4))
    ax.set_facecolor('#13161e')
    _, texts, autotexts = ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                                  colors=colors, startangle=90,
                                  textprops={'color': '#e8eaf0', 'fontsize': 12})
    for at in autotexts:
        at.set_color('#0d0f14'); at.set_fontweight('bold')
    ax.set_title(title, color='#e8eaf0', fontsize=13, pad=12)
    plt.tight_layout()
    return fig

def make_bar_difficulty(difficulty_df):
    order = ['Sulit', 'Sedang', 'Mudah']
    c_map = {'Sulit': '#ff2d55', 'Sedang': '#f59e0b', 'Mudah': '#10b981'}
    counts = difficulty_df['kategori'].value_counts().reindex(order, fill_value=0)
    fig, ax = dark_fig((5, 3.5))
    bars = ax.bar(counts.index, counts.values, color=[c_map[k] for k in counts.index], width=0.5)
    ax.set_title("Distribusi Tingkat Kesulitan Soal", color='#e8eaf0', fontsize=12, pad=10)
    ax.set_ylabel("Jumlah Soal", color='#9ca3af')
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.1,
                str(int(bar.get_height())), ha='center', color='#e8eaf0', fontsize=11)
    plt.tight_layout()
    return fig

def make_elbow(inertia, K_range):
    fig, ax = dark_fig((5, 3.5))
    ax.plot(list(K_range), inertia, marker='o', color='#6366f1', linewidth=2, markersize=7)
    ax.set_title("Elbow Method", color='#e8eaf0', fontsize=12)
    ax.set_xlabel("Jumlah Cluster", color='#9ca3af')
    ax.set_ylabel("Inertia", color='#9ca3af')
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────
#  HELPER — PDF EXPORT
# ─────────────────────────────────────────
def generate_pdf(df, counts, sil_score, cluster_analysis, difficulty_df, sim_threshold):
    buf = io.BytesIO()
    with pdf_backend.PdfPages(buf) as pages:

        # ── Hal 1: Ringkasan + Tabel Tinggi ──
        fig, ax = plt.subplots(figsize=(11, 8.5))
        fig.patch.set_facecolor('#0d0f14')
        ax.set_facecolor('#0d0f14')
        ax.axis('off')

        now = datetime.datetime.now().strftime("%d %B %Y, %H:%M")
        ax.text(0.5, 0.97, "LAPORAN DETEKSI KECURANGAN UJIAN",
                transform=ax.transAxes, ha='center', va='top',
                fontsize=18, fontweight='bold', color='#e8eaf0', fontfamily='monospace')
        ax.text(0.5, 0.92, f"Digenerate: {now}  |  Threshold Similarity: {sim_threshold}",
                transform=ax.transAxes, ha='center', fontsize=10, color='#6b7280')
        
        # FIX: Set transform on the line object after creation
        line = ax.axhline(y=0.89, xmin=0.05, xmax=0.95, color='#2a2d3a', linewidth=1)
        line.set_transform(ax.transAxes)

        # Stat boxes
        stats = [
            ("Total Peserta",      len(df),                    '#e8eaf0'),
            ("Kecurangan Tinggi",  counts.get('Tinggi', 0),    '#ff2d55'),
            ("Kecurangan Rendah",  counts.get('Rendah', 0),    '#f59e0b'),
            ("Tidak Mencurigakan", counts.get('Tidak', 0),     '#10b981'),
            (f"Silhouette",        f"{sil_score:.3f}",         '#6366f1'),
        ]
        for i, (label, val, col) in enumerate(stats):
            x = 0.10 + i * 0.19
            rect = plt.Rectangle((x-0.09, 0.74), 0.18, 0.12,
                                  transform=ax.transAxes,
                                  facecolor='#1a1d27', edgecolor='#2a2d3a',
                                  linewidth=1, clip_on=False)
            ax.add_patch(rect)
            ax.text(x, 0.855, label, transform=ax.transAxes, ha='center',
                    fontsize=7.5, color='#6b7280', fontfamily='monospace')
            ax.text(x, 0.79, str(val), transform=ax.transAxes, ha='center',
                    fontsize=20, fontweight='bold', color=col, fontfamily='monospace')

        # Tabel Tinggi
        tinggi_df = df[df['kecurangan_level'] == 'Tinggi'][
            ['NAMA','similarity','time_minutes','score','deviation']
        ].sort_values('similarity', ascending=False).head(20)

        ax.text(0.05, 0.69, "DAFTAR PESERTA — KECURANGAN TINGGI",
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                color='#ff6b80', fontfamily='monospace')

        col_headers = ['#', 'NAMA', 'Similarity', 'Waktu (mnt)', 'Score', 'Deviasi']
        col_x       = [0.05, 0.10, 0.50, 0.63, 0.75, 0.87]
        y_start     = 0.655
        row_h       = 0.032

        for hdr, cx in zip(col_headers, col_x):
            ax.text(cx, y_start, hdr, transform=ax.transAxes,
                    fontsize=8, color='#ff2d55', fontfamily='monospace', fontweight='bold')

        for i, (_, row) in enumerate(tinggi_df.iterrows()):
            y = y_start - (i+1) * row_h
            if y < 0.04: break
            bg = '#1a1d27' if i % 2 == 0 else '#151820'
            rect = plt.Rectangle((0.04, y-0.005), 0.92, row_h-0.003,
                                  transform=ax.transAxes,
                                  facecolor=bg, edgecolor='none', clip_on=False)
            ax.add_patch(rect)
            vals = [str(i+1),
                    textwrap.shorten(str(row['NAMA']), width=24, placeholder='...'),
                    f"{row['similarity']:.3f}",
                    f"{row['time_minutes']:.1f}",
                    f"{row['score']:.0f}",
                    f"{row['deviation']:.0f}"]
            for val, cx in zip(vals, col_x):
                ax.text(cx, y+0.008, val, transform=ax.transAxes, fontsize=8, color='#e8eaf0')

        pages.savefig(fig, bbox_inches='tight')
        plt.close(fig)

        # ── Hal 2: Scatter Plots ──
        fig2, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig2.patch.set_facecolor('#13161e')
        fig2.suptitle("Visualisasi Clustering", color='#e8eaf0',
                      fontsize=14, fontfamily='monospace')
        for ax2, (x, y, title, xl, yl) in zip(axes, [
            ('similarity','answer_variance','Similarity vs Variance','Similarity','Variance'),
            ('time_minutes','score','Waktu vs Score','Waktu (mnt)','Score'),
        ]):
            ax2.set_facecolor('#1a1d27')
            ax2.tick_params(colors='#6b7280')
            for sp in ax2.spines.values(): sp.set_edgecolor('#2a2d3a')
            for level, color in COLOR_MAP.items():
                mask = df['kecurangan_level'] == level
                ax2.scatter(df.loc[mask, x], df.loc[mask, y],
                            c=color, label=level, s=50, alpha=0.8, edgecolors='none')
            ax2.set_title(title, color='#e8eaf0', fontsize=11)
            ax2.set_xlabel(xl, color='#9ca3af')
            ax2.set_ylabel(yl, color='#9ca3af')
            ax2.legend(facecolor='#1e2130', labelcolor='#e8eaf0', edgecolor='#2a2d3a')
        plt.tight_layout()
        pages.savefig(fig2, bbox_inches='tight')
        plt.close(fig2)

        # ── Hal 3: Pie + Difficulty ──
        fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5))
        fig3.patch.set_facecolor('#13161e')
        ax_pie = axes3[0]; ax_pie.set_facecolor('#13161e')
        c_counts = df['kecurangan_level'].value_counts()
        ax_pie.pie(c_counts.values, labels=c_counts.index, autopct='%1.1f%%',
                   colors=[COLOR_MAP.get(c, '#6b7280') for c in c_counts.index],
                   startangle=90, textprops={'color': '#e8eaf0', 'fontsize': 11})
        ax_pie.set_title("Distribusi Kecurangan", color='#e8eaf0', fontsize=12)

        ax_bar = axes3[1]; ax_bar.set_facecolor('#1a1d27')
        ax_bar.tick_params(colors='#6b7280')
        for sp in ax_bar.spines.values(): sp.set_edgecolor('#2a2d3a')
        order = ['Sulit','Sedang','Mudah']
        cm2   = {'Sulit':'#ff2d55','Sedang':'#f59e0b','Mudah':'#10b981'}
        c2    = difficulty_df['kategori'].value_counts().reindex(order, fill_value=0)
        ax_bar.bar(c2.index, c2.values, color=[cm2[k] for k in c2.index], width=0.5)
        ax_bar.set_title("Tingkat Kesulitan Soal", color='#e8eaf0', fontsize=12)
        ax_bar.set_ylabel("Jumlah Soal", color='#9ca3af')
        plt.tight_layout()
        pages.savefig(fig3, bbox_inches='tight')
        plt.close(fig3)

    buf.seek(0)
    return buf


# ─────────────────────────────────────────
#  EARLY EXIT
# ─────────────────────────────────────────
if uploaded_file is None:
    st.markdown("""
    <div class="info-box">
        📂 Upload file <strong>data_ujian.csv</strong> di sidebar untuk memulai.<br><br>
        Kolom yang diharapkan: <code>Timestamp</code>, <code>NAMA</code>, <code>Score</code>,
        diikuti kolom jawaban berisi <code>TRUE</code>/<code>FALSE</code>.
    </div>""", unsafe_allow_html=True)
    st.stop()

if not run_btn:
    st.info("File berhasil diupload. Klik **🚀 JALANKAN ANALISIS** di sidebar.")
    st.stop()


# ─────────────────────────────────────────
#  PROCESSING
# ─────────────────────────────────────────
with st.spinner("Memproses data..."):
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip()

    df['score'] = pd.to_numeric(
        df['Score'].astype(str).str.extract(r'(\d+)')[0], errors='coerce'
    )
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df = df.sort_values('Timestamp').reset_index(drop=True)
    df['time_minutes'] = (df['Timestamp'] - df['Timestamp'].min()).dt.total_seconds() / 60

    end_idx     = -int(n_answer_col_end) if n_answer_col_end > 0 else len(df.columns)
    answer_cols = df.columns[int(n_answer_col_start):end_idx]

    for col in answer_cols:
        df[col] = df[col].astype(str).str.strip().str.upper().map({'TRUE': 1, 'FALSE': 0})
    df[answer_cols] = df[answer_cols].fillna(0)

    sim_matrix       = cosine_similarity(df[answer_cols].values)
    df['similarity'] = sim_matrix.mean(axis=1)

    df['total_true']      = df[answer_cols].sum(axis=1)
    df['answer_variance'] = df[answer_cols].var(axis=1)

    question_difficulty = df[answer_cols].mean()
    hard_q              = question_difficulty[question_difficulty < 0.3].index
    df['hard_correct']  = df[hard_q].sum(axis=1) if len(hard_q) else 0

    majority         = df[answer_cols].mode().iloc[0]
    df['deviation']  = (df[answer_cols] != majority).sum(axis=1)

    features = df[['similarity','total_true','answer_variance',
                   'time_minutes','hard_correct','deviation']].fillna(0)
    scaler   = MinMaxScaler()
    X        = scaler.fit_transform(features)

    inertia = []
    K_range = range(1, 6)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        inertia.append(km.fit(X).inertia_)

    kmeans              = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster_final'] = kmeans.fit_predict(X)

    cluster_analysis = df.groupby('cluster_final')[
        ['similarity','total_true','answer_variance','time_minutes','hard_correct','deviation']
    ].mean()

    df, cluster_analysis = assign_labels(df, cluster_analysis, sim_threshold, dev_threshold)
    sil_score            = silhouette_score(X, df['cluster_final'])

    difficulty_df            = question_difficulty.reset_index()
    difficulty_df.columns   = ['soal', 'p_value']
    difficulty_df['kategori'] = difficulty_df['p_value'].apply(
        lambda p: "Sulit" if p <= 0.3 else ("Sedang" if p <= 0.7 else "Mudah")
    )

    counts = df['kecurangan_level'].value_counts()


# ─────────────────────────────────────────
#  METRICS ROW
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Ringkasan Hasil</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
for col, label, val, color in [
    (c1, "Total Peserta",      len(df),                  '#e8eaf0'),
    (c2, "Kecurangan Tinggi",  counts.get('Tinggi', 0),  '#ff2d55'),
    (c3, "Kecurangan Rendah",  counts.get('Rendah', 0),  '#f59e0b'),
    (c4, "Tidak Mencurigakan", counts.get('Tidak',  0),  '#10b981'),
    (c5, "Silhouette Score",   f"{sil_score:.3f}",       '#6366f1'),
]:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value" style="color:{color}">{val}</div>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  ALERT TABLE — KECURANGAN TINGGI (homepage)
# ─────────────────────────────────────────
tinggi_df = df[df['kecurangan_level'] == 'Tinggi'][
    ['NAMA','similarity','time_minutes','score','deviation','total_true']
].sort_values('similarity', ascending=False).reset_index(drop=True)

st.markdown('<div class="section-header">⚠️ Peserta Terindikasi Kecurangan Tinggi</div>',
            unsafe_allow_html=True)

if len(tinggi_df) == 0:
    st.markdown('<div class="info-box">✅ Tidak ada peserta dengan indikasi kecurangan tinggi.</div>',
                unsafe_allow_html=True)
else:
    st.markdown(f'<div class="alert-box">🚨 Ditemukan <strong>{len(tinggi_df)} peserta</strong> '
                f'dengan similarity ≥ {sim_threshold} di cluster paling mencurigakan.</div>',
                unsafe_allow_html=True)
    rows_html = ""
    for i, row in tinggi_df.iterrows():
        rows_html += f"""
        <tr>
            <td>{i+1}</td>
            <td><strong>{row['NAMA']}</strong></td>
            <td style="color:#ff6b80;font-weight:700">{row['similarity']:.3f}</td>
            <td>{row['time_minutes']:.1f} mnt</td>
            <td>{row['score']:.0f}</td>
            <td>{row['deviation']:.0f}</td>
            <td>{row['total_true']:.0f}</td>
        </tr>"""
    st.markdown(f"""
    <div class="suspicious-table">
        <table>
            <thead><tr>
                <th>#</th><th>Nama</th><th>Similarity</th>
                <th>Waktu</th><th>Score</th><th>Deviasi</th><th>Total Benar</th>
            </tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  PDF EXPORT
# ─────────────────────────────────────────
st.markdown('<br>', unsafe_allow_html=True)
pdf_buf = generate_pdf(df, counts, sil_score, cluster_analysis, difficulty_df, sim_threshold)
st.download_button(
    label="📄 Download Laporan PDF",
    data=pdf_buf,
    file_name=f"laporan_kecurangan_{datetime.date.today()}.pdf",
    mime="application/pdf"
)


# ─────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────
st.markdown('<br>', unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 Data Peserta", "📊 Visualisasi", "📈 Analisis Soal", "🔬 Detail Cluster"]
)

# ── TAB 1 ──────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Tabel Hasil Prediksi</div>', unsafe_allow_html=True)
    filter_level = st.selectbox("Filter Tingkat Kecurangan",
                                ["Semua","Tinggi","Rendah","Tidak"], index=0)
    display_cols = ['NAMA','score','time_minutes','similarity',
                    'total_true','answer_variance','deviation','kecurangan_level']
    filtered = df[display_cols] if filter_level == "Semua" \
               else df[df['kecurangan_level'] == filter_level][display_cols]

    def highlight_row(row):
        cmap = {'Tinggi':'background-color:#ff2d5515;color:#ff2d55',
                'Rendah':'background-color:#f59e0b15;color:#f59e0b',
                'Tidak': 'background-color:#10b98115;color:#10b981'}
        s = cmap.get(row['kecurangan_level'], '')
        return [s if col == 'kecurangan_level' else '' for col in row.index]

    st.dataframe(
        filtered.style.apply(highlight_row, axis=1).format({
            'score':'{:.0f}','time_minutes':'{:.1f}','similarity':'{:.3f}',
            'total_true':'{:.0f}','answer_variance':'{:.3f}','deviation':'{:.0f}',
        }),
        use_container_width=True, height=420
    )
    st.download_button("⬇️ Download CSV Lengkap",
                       df.to_csv(index=False).encode('utf-8'),
                       "hasil_prediksi_kecurangan.csv", "text/csv")

# ── TAB 2 ──────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Visualisasi Clustering</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = make_scatter(df,'similarity','answer_variance',
                           "Similarity vs Answer Variance","Similarity","Answer Variance")
        st.pyplot(fig); plt.close(fig)
    with c2:
        fig = make_scatter(df,'time_minutes','score',"Waktu vs Score","Waktu (menit)","Score")
        st.pyplot(fig); plt.close(fig)
    c3, c4 = st.columns(2)
    with c3:
        fig = make_pie(counts,"Distribusi Tingkat Kecurangan")
        st.pyplot(fig); plt.close(fig)
    with c4:
        fig = make_elbow(inertia, K_range)
        st.pyplot(fig); plt.close(fig)

# ── TAB 3 ──────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Tingkat Kesulitan Soal</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = make_bar_difficulty(difficulty_df)
        st.pyplot(fig); plt.close(fig)
    with c2:
        st.dataframe(
            difficulty_df.sort_values('p_value')
            .style.format({'p_value':'{:.3f}'})
            .background_gradient(cmap='RdYlGn', subset=['p_value']),
            use_container_width=True, height=320
        )
    st.markdown(f"""<div class="info-box">
        📌 Total soal: <strong>{len(difficulty_df)}</strong> &nbsp;|&nbsp;
        Sulit: <strong>{(difficulty_df['kategori']=='Sulit').sum()}</strong> &nbsp;|&nbsp;
        Sedang: <strong>{(difficulty_df['kategori']=='Sedang').sum()}</strong> &nbsp;|&nbsp;
        Mudah: <strong>{(difficulty_df['kategori']=='Mudah').sum()}</strong>
    </div>""", unsafe_allow_html=True)

# ── TAB 4 ──────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Composite Suspicion Score per Cluster</div>',
                unsafe_allow_html=True)
    display_ca = cluster_analysis[['similarity','deviation','answer_variance','suspicion']].copy()
    st.dataframe(
        display_ca.style.format('{:.3f}')
        .background_gradient(cmap='RdYlGn', subset=['suspicion']),
        use_container_width=True
    )
    st.markdown("""<div class="info-box">
        🧮 <strong>Suspicion Score</strong> = komposit dari similarity tinggi (bobot 50%),
        deviasi rendah (30%), dan variance rendah (20%). Cluster dengan suspicion tertinggi
        = paling mencurigakan.
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">Peserta per Label</div>', unsafe_allow_html=True)
    for level, emoji in [('Tinggi','🔴'),('Rendah','🟡'),('Tidak','🟢')]:
        group = df[df['kecurangan_level']==level][
            ['NAMA','similarity','deviation','time_minutes','score']
        ]
        with st.expander(f"{emoji} Kecurangan **{level}** — {len(group)} peserta"):
            if len(group):
                st.dataframe(group.style.format({
                    'similarity':'{:.3f}','deviation':'{:.0f}',
                    'time_minutes':'{:.1f}','score':'{:.0f}'
                }), use_container_width=True)
            else:
                st.write("Tidak ada peserta.")