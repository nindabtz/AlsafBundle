import streamlit as st
import pandas as pd
import sqlite3
import time
import re
from datetime import datetime
from mlxtend.frequent_patterns import apriori, association_rules

# Mengatur nama tab dan layout web
st.set_page_config(page_title="AlsafBundle", layout="wide")

# ================= INISIALISASI DATABASE SQLITE =================
DB_NAME = "alsafbundle.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    # Tabel 1: riwayat_analisis (Parent)
    c.execute('''
        CREATE TABLE IF NOT EXISTS riwayat_analisis (
            id_analisis INTEGER PRIMARY KEY AUTOINCREMENT,
            tanggal_analisis TEXT NOT NULL,
            nama_file TEXT NOT NULL,
            total_transaksi INTEGER NOT NULL,
            min_support REAL NOT NULL,
            min_confidence REAL NOT NULL,
            jumlah_rules INTEGER NOT NULL
        )
    ''')
    # Tabel 2: hasil_bundling (Child - Foreign Key ke riwayat_analisis)
    c.execute('''
        CREATE TABLE IF NOT EXISTS hasil_bundling (
            id_bundling INTEGER PRIMARY KEY AUTOINCREMENT,
            id_analisis INTEGER NOT NULL,
            antecedents TEXT NOT NULL,
            consequents TEXT NOT NULL,
            support REAL NOT NULL,
            confidence REAL NOT NULL,
            lift_ratio REAL NOT NULL,
            FOREIGN KEY (id_analisis) REFERENCES riwayat_analisis (id_analisis) ON DELETE CASCADE
        )
    ''')
    conn.commit()
    conn.close()

def save_to_db(nama_file, total_transaksi, min_sup, min_conf, rules_df):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    waktu_sekarang = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    c.execute('''
        INSERT INTO riwayat_analisis (tanggal_analisis, nama_file, total_transaksi, min_support, min_confidence, jumlah_rules)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (waktu_sekarang, nama_file, total_transaksi, min_sup, min_conf, len(rules_df)))
    
    id_analisis_baru = c.lastrowid
    
    for _, row in rules_df.iterrows():
        c.execute('''
            INSERT INTO hasil_bundling (id_analisis, antecedents, consequents, support, confidence, lift_ratio)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (id_analisis_baru, row['antecedents'], row['consequents'], row['support'], row['confidence'], row['lift']))
    
    conn.commit()
    conn.close()

# Jalankan inisialisasi database saat aplikasi dibuka
init_db()
# ================================================================

# ================= FUNGSI TEXT CLEANING NAMA PRODUK =================
def clean_product_name(text):
    if not isinstance(text, str):
        return text
    
    # 1. Hapus Tag Awalan di dalam kurung siku [], contoh: [COD], [INSTANT], [BUY1GET1]
    text = re.sub(r'\[.*?\]', '', text)
    
    # 2. Hapus Pola Kuantitas/Isi Pack (Contoh: 40Pcs, 50 Pcs, 9 Pcs)
    text = re.sub(r'\b\d+\s*Pcs\b', '', text, flags=re.IGNORECASE)
    
    # 3. Hapus Pola Ukuran Dimensi (Contoh: 15x20, 4x4 cm, 10x15cm) -> Sesuai Tabel 3-2
    text = re.sub(r'\b\d+\s*[xX×]\s*\d+\s*(?:cm|mm)?\b', '', text, flags=re.IGNORECASE)
    
    # 4. Hapus kata-kata promosi, garansi, tema acara, dan spesifikasi umum
    promos = [
        '1 Hari Jadi', '1 Jam Jadi', 'Waterproof Vinyl Aesthetic', 
        'Murah Kualitas HD Motor Helm Buku Laptop', 'Ukuran 4x4 cm',
        'High Resolution', 'Anti Air Waterproof', 'Anti Luntur',
        'Kpop Anime Custom', 'Souvenir & Hadiah Unik', 'Lucu', 'Aesthetic',
        'Korea Cute Pack Murah Kualitas HD', 'Depan Belakang', 'Cute Pack',
        'Kado Ulang Tahun Anniversary Wisuda Pigura Kayu Unik Murah',
        'Aesthetic – Kado Ulang Tahun Anniversary Pigura Kayu Unik Murah',
        'Aesthetic – Kado Ulang Tahun Anniversary Wisuda Pigura Kayu 15x20 Unik Murah',
        'Free Edit Background / Pasfoto Ijazah KUA Lamaran Kerja',
        'Wisuda', 'Unik Murah'
    ]
    for promo in promos:
        text = re.sub(re.escape(promo), '', text, flags=re.IGNORECASE)
    
    # 5. Hapus tanda baca berlebih di awal/akhir kata
    text = re.sub(r'^[\s\|–-]+|[\s\|–-]+$', '', text)
    
    # 6. Hapus spasi ganda dan rapikan spasi
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
# =====================================================================

# Membangun Sidebar untuk Parameter
with st.sidebar:
    st.header("⚙️ Control Panel")
    
    min_support_pct = st.number_input(
        "Minimum Support (%)", 
        min_value=0.001, 
        max_value=100.0, 
        value=0.5,
        step=0.25,
        format="%g"
    )
    st.caption("Rekomendasi Alsaf Gift: 0.3% - 0.5%")
    min_support = min_support_pct / 100

    min_confidence_pct = st.number_input(
        "Minimum Confidence (%)", 
        min_value=1, 
        max_value=100, 
        value=20,
        step=1
    )
    st.caption("Rekomendasi Alsaf Gift: 20% - 30%")
    min_confidence = min_confidence_pct / 100

# Membangun Header Utama
st.title("🛍️ Apriori Bundling Analysis")
st.write("Sistem Rekomendasi Paket Bundling E-Commerce — **Toko Alsaf Gift**")

# Navigasi Tab: Analisis Baru vs Riwayat Database
tab1, tab2 = st.tabs(["🚀 Analisis Bundling Baru", "📜 Riwayat Hasil Analisis (Database)"])

with tab1:
    uploaded_files = st.file_uploader(
        "Upload Transaction Dataset Shopee (CSV/XLSX)", 
        type=['csv', 'xlsx'], 
        accept_multiple_files=True
    )

    if st.button("Run Apriori Algorithm"):
        if uploaded_files:
            with st.spinner('Membaca dan memproses data... Mohon tunggu.'):
                all_data = []
                nama_file_list = []
                for file in uploaded_files:
                    nama_file_list.append(file.name)
                    if file.name.endswith('csv'):
                        df = pd.read_csv(file)
                    else:
                        df = pd.read_excel(file)
                    all_data.append(df)
                
                df_combined = pd.concat(all_data, ignore_index=True)
                
                progress_text = "Menjalankan Pembersihan Data & Algoritma Apriori..."
                my_bar = st.progress(0, text=progress_text)
                for percent_complete in range(100):
                    time.sleep(0.01)
                    my_bar.progress(percent_complete + 1, text=progress_text)
                
                try:
                    # 2. DATA CLEANING
                    if 'Status Pesanan' in df_combined.columns:
                        df_clean = df_combined[df_combined['Status Pesanan'] == 'Selesai'].copy()
                    else:
                        df_clean = df_combined.copy()
                    
                    if 'Nama Produk' in df_clean.columns:
                        df_clean['Nama Produk'] = df_clean['Nama Produk'].apply(clean_product_name)
                    
                    # 3. DATA TRANSFORMATION
                    basket_matrix = (
                        df_clean.groupby(['No. Pesanan', 'Nama Produk'])
                        .size()
                        .unstack()
                        .fillna(0)
                    )
                    basket_binary = (basket_matrix > 0).astype(int)
                    
                    with st.expander("📋 Preview Data Keranjang Transaksi (Format Matrix 1 & 0)", expanded=False):
                        st.write(f"Total Transaksi Unik (Nomor Pesanan): **{len(basket_binary)} transaksi**")
                        st.dataframe(basket_binary.head(10), use_container_width=True)
                        csv_basket = basket_binary.to_csv().encode('utf-8')
                        st.download_button(
                            label="📥 Download Clean Basket Data (CSV 1/0)",
                            data=csv_basket,
                            file_name="transaksi_keranjang_apriori.csv",
                            mime="text/csv"
                        )

                    # 4. PENERAPAN ALGORITMA APRIORI
                    basket_sets = basket_binary.astype(bool)
                    frequent_itemsets = apriori(basket_sets, min_support=min_support, use_colnames=True)
                    
                    if frequent_itemsets.empty:
                        st.error("❌ Tidak ditemukan kombinasi produk. Coba turunkan nilai Minimum Support di Control Panel.")
                    else:
                        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
                        
                        if rules.empty:
                            st.error("❌ Tidak ditemukan aturan asosiasi. Coba turunkan nilai Minimum Confidence di Control Panel.")
                        else:
                            # 5. EVALUASI DAN MERAPIKAN HASIL
                            rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].copy()
                            rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
                            rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
                            rules = rules.sort_values('lift', ascending=False).reset_index(drop=True)
                            
                            # SIMPAN KE DATABASE SQLITE
                            save_to_db(
                                nama_file=", ".join(nama_file_list),
                                total_transaksi=len(basket_binary),
                                min_sup=min_support_pct,
                                min_conf=min_confidence_pct,
                                rules_df=rules
                            )
                            
                            rules_download = rules.copy()
                            csv_rules = rules_download.to_csv(index=False).encode('utf-8')
                            
                            rules['support'] = (rules['support'] * 100).round(2).astype(str) + '%'
                            rules['confidence'] = (rules['confidence'] * 100).round(2).astype(str) + '%'
                            rules['lift'] = rules['lift'].round(3)
                            
                            st.success("✅ Analisis Apriori Selesai & Tersimpan ke Database! Berikut rekomendasi paket bundling:")
                            st.dataframe(rules.style.highlight_max(subset=['lift'], color="#1970A6"), use_container_width=True)
                            
                            st.download_button(
                                label="📊 Download Hasil Rekomendasi Bundling (CSV)",
                                data=csv_rules,
                                file_name="hasil_rekomendasi_bundling.csv",
                                mime="text/csv"
                            )
                            
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat memproses data: {e}")
        else:
            st.warning("Silakan unggah minimal satu dataset transaksi terlebih dahulu!")

with tab2:
    st.subheader("Riwayat Pengujian & Rekomendasi Bundling Tersimpan")
    conn = sqlite3.connect(DB_NAME)
    df_riwayat = pd.read_sql_query("SELECT * FROM riwayat_analisis ORDER BY id_analisis DESC", conn)
    
    if df_riwayat.empty:
        st.info("Belum ada riwayat analisis tersimpan di database. Jalankan analisis pada tab pertama.")
    else:
        st.dataframe(df_riwayat, use_container_width=True)
        
        selected_id = st.selectbox(
            "Pilih ID Analisis untuk melihat detail paket bundling:",
            df_riwayat['id_analisis'].tolist(),
            format_func=lambda x: f"ID #{x} — {df_riwayat[df_riwayat['id_analisis']==x]['tanggal_analisis'].values[0]} ({df_riwayat[df_riwayat['id_analisis']==x]['nama_file'].values[0]})"
        )
        
        if selected_id:
            df_detail = pd.read_sql_query(
                "SELECT antecedents AS 'Produk Utama (Antecedents)', consequents AS 'Rekomendasi Pasangan (Consequents)', ROUND(support*100, 2) || '%' AS 'Support', ROUND(confidence*100, 2) || '%' AS 'Confidence', ROUND(lift_ratio, 3) AS 'Lift Ratio' FROM hasil_bundling WHERE id_analisis = ?",
                conn,
                params=(selected_id,)
            )
            st.write("**Detail Paket Bundling:**")
            st.dataframe(df_detail, use_container_width=True)
            
            if st.button("🗑️ Hapus Riwayat Terpilih"):
                c = conn.cursor()
                c.execute("DELETE FROM hasil_bundling WHERE id_analisis = ?", (selected_id,))
                c.execute("DELETE FROM riwayat_analisis WHERE id_analisis = ?", (selected_id,))
                conn.commit()
                st.rerun()
    conn.close()
