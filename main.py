# -------------------------------------------------------------------
# PROYEK CREDIT RISK SCORING - HOME CREDIT (VERSI FINAL LENGKAP)
# Termasuk: FE, Cleaning, Visualisasi, LogReg, RF, dan DecisionTree
# -------------------------------------------------------------------

# Bagian 0: Setup (Import Libraries)
print("Memulai program...")
print("Meng-import library yang dibutuhkan...")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, classification_report

# Mengabaikan warning agar output lebih bersih
warnings.filterwarnings('ignore')

print("Library berhasil di-import.")

# -------------------------------------------------------------------

# Bagian 1: Memuat SEMUA Data (Load Data)
print("\nBagian 1: Memuat Data")
try:
    df = pd.read_csv('application_train.csv')
    df_prev = pd.read_csv('previous_application.csv')
    df_bureau = pd.read_csv('bureau.csv')
    print("Semua file data (train, previous, bureau) berhasil dimuat.")
except FileNotFoundError as e:
    print(f"ERROR: File tidak ditemukan. Pastikan {e.filename} ada di folder yang sama.")
    exit()

# -------------------------------------------------------------------

# Bagian 2: FEATURE ENGINEERING (Membuat Fitur Baru)
print("\nBagian 2: Feature Engineering (Membuat Fitur Baru)")

# 2a. Fitur dari previous_application.csv
print("Membuat fitur dari 'previous_application.csv'...")
prev_count = df_prev.groupby('SK_ID_CURR').size().to_frame('PREV_APP_COUNT')
prev_refused = df_prev[df_prev['NAME_CONTRACT_STATUS'] == 'Refused'].groupby('SK_ID_CURR').size().to_frame('PREV_REFUSED_COUNT')

# 2b. Fitur dari bureau.csv
print("Membuat fitur dari 'bureau.csv'...")
bureau_active = df_bureau[df_bureau['CREDIT_ACTIVE'] == 'Active'].groupby('SK_ID_CURR').size().to_frame('BUREAU_ACTIVE_LOANS')
bureau_overdue = df_bureau.groupby('SK_ID_CURR')['AMT_CREDIT_SUM_OVERDUE'].sum().to_frame('BUREAU_TOTAL_OVERDUE')

# 2c. Gabungkan (Merge) fitur baru ke data utama
print("Menggabungkan fitur-fitur baru ke data utama...")
df = df.merge(prev_count, on='SK_ID_CURR', how='left')
df = df.merge(prev_refused, on='SK_ID_CURR', how='left')
df = df.merge(bureau_active, on='SK_ID_CURR', how='left')
df = df.merge(bureau_overdue, on='SK_ID_CURR', how='left')

# 2d. Isi NaN untuk fitur baru (Imputasi)
fitur_baru = ['PREV_APP_COUNT', 'PREV_REFUSED_COUNT', 'BUREAU_ACTIVE_LOANS', 'BUREAU_TOTAL_OVERDUE']
df[fitur_baru] = df[fitur_baru].fillna(0)
print("Feature Engineering selesai.")

# -------------------------------------------------------------------

# Bagian 3: Pembersihan & Persiapan Data (Pre-Processing)
print("\nBagian 3: Membersihkan Data Gabungan")

# 3a. Pembersihan & Imputasi
print("Membersihkan data hilang...")
missing_percentage = (df.isnull().sum() / len(df)) * 100
kolom_drop = missing_percentage[missing_percentage > 50].index
df_cleaned = df.drop(columns=kolom_drop) # df_cleaned adalah data yang sudah di-drop kolomnya
print(f"Membuang {len(kolom_drop)} kolom karena > 50% datanya hilang.")

kolom_numerik = df_cleaned.select_dtypes(include=['int64', 'float64']).columns
kolom_kategori = df_cleaned.select_dtypes(include=['object']).columns

print("Mengisi sisa data yang hilang (Imputasi)...")
for col in kolom_numerik:
    if col != 'TARGET':
        median_value = df_cleaned[col].median()
        df_cleaned[col] = df_cleaned[col].fillna(median_value)

for col in kolom_kategori:
    # .mode()[0] untuk mengambil nilai modus (paling sering muncul)
    mode_value = df_cleaned[col].mode()[0]
    df_cleaned[col] = df_cleaned[col].fillna(mode_value)
print("Imputasi selesai. 'df_cleaned' sudah bersih.")

# -------------------------------------------------------------------

# Bagian 3b: Visualisasi & Insight (UNTUK PPT)
# (Kode ini ditambahkan di sini, menggunakan 'df_cleaned' yang sudah bersih)
print("\nBagian 3b: Membuat Visualisasi (Insight)")

# Insight 1: Pendidikan vs Gagal Bayar
plt.figure(figsize=(12, 7))
sns.countplot(data=df_cleaned, x='NAME_EDUCATION_TYPE', hue='TARGET') # Menggunakan df_cleaned
plt.title('Insight 1: Proporsi Gagal Bayar vs Lancar berdasarkan Pendidikan')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('insight_1_pendidikan.png')
print("Grafik 'insight_1_pendidikan.png' berhasil disimpan.")

# Insight 2: Tipe Pendapatan vs Gagal Bayar
plt.figure(figsize=(12, 7))
sns.countplot(data=df_cleaned, x='NAME_INCOME_TYPE', hue='TARGET') # Menggunakan df_cleaned
plt.title('Insight 2: Proporsi Gagal Bayar vs Lancar berdasarkan Tipe Pendapatan')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('insight_2_pendapatan.png')
print("Grafik 'insight_2_pendapatan.png' berhasil disimpan.")

# -------------------------------------------------------------------

# Bagian 3c: Encoding Data (Finalisasi)
print("\nBagian 3c: Encoding Data (Persiapan Model)")
# Mengubah 'df_cleaned' (yang bersih & punya teks) menjadi 'df_processed' (angka semua)
df_processed = pd.get_dummies(df_cleaned, drop_first=True) 
print("Data cleaning dan encoding selesai.")

# -------------------------------------------------------------------

# Bagian 4: Memisahkan Data
print("\nBagian 4: Memisahkan Data")
# Sekarang kita gunakan 'df_processed' untuk training
y = df_processed['TARGET']
X = df_processed.drop(columns=['TARGET', 'SK_ID_CURR'])

X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                    test_size=0.2, 
                                                    random_state=42, 
                                                    stratify=y)
print(f"Data latih: {len(X_train)} baris, Data uji: {len(X_test)} baris")

# -------------------------------------------------------------------

# Bagian 5: Model 1 - Logistic Regression
print("\nBagian 5: Melatih Model 1 - Logistic Regression")

print("Menyamakan skala fitur (Scaling)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Scaling selesai.")

print("Melatih Logistic Regression...")
model_lr = LogisticRegression(max_iter=1000, 
                              random_state=42, 
                              class_weight='balanced')
model_lr.fit(X_train_scaled, y_train)
print("Model LR selesai dilatih.")

print("\n--- Evaluasi Model 1: Logistic Regression ---")
y_pred_proba_lr = model_lr.predict_proba(X_test_scaled)[:, 1]
y_pred_lr = model_lr.predict(X_test_scaled)
auc_lr = roc_auc_score(y_test, y_pred_proba_lr)

print(f"Skor AUC-ROC: {auc_lr:.4f}")
print(classification_report(y_test, y_pred_lr, target_names=['Lancar (0)', 'GalBay (1)']))

# -------------------------------------------------------------------

# Bagian 6: Model 2 - RandomForestClassifier
print("\nBagian 6: Melatih Model 2 - RandomForestClassifier")
print("Melatih RandomForest... (Ini mungkin butuh beberapa menit)")

model_rf = RandomForestClassifier(
    n_estimators=100,      
    max_depth=10,          
    random_state=42, 
    class_weight='balanced',
    n_jobs=-1
)
model_rf.fit(X_train, y_train) # Pakai data non-scaled (X_train)
print("Model RF selesai dilatih.")

print("\n--- Evaluasi Model 2: RandomForest ---")
y_pred_proba_rf = model_rf.predict_proba(X_test)[:, 1] # Pakai data non-scaled (X_test)
y_pred_rf = model_rf.predict(X_test)
auc_rf = roc_auc_score(y_test, y_pred_proba_rf)

print(f"Skor AUC-ROC: {auc_rf:.4f}")
print(classification_report(y_test, y_pred_rf, target_names=['Lancar (0)', 'GalBay (1)']))

# -------------------------------------------------------------------

# Bagian 7: Model 3 - DecisionTreeClassifier
print("\nBagian 7: Melatih Model 3 - DecisionTreeClassifier")
print("Melatih DecisionTree...")

model_dt = DecisionTreeClassifier(
    max_depth=10,         
    random_state=42,
    class_weight='balanced'
)

model_dt.fit(X_train, y_train) # Pakai data non-scaled (X_train)
print("Model DT selesai dilatih.")

print("\n--- Evaluasi Model 3: DecisionTree ---")
y_pred_proba_dt = model_dt.predict_proba(X_test)[:, 1] # Pakai data non-scaled (X_test)
y_pred_dt = model_dt.predict(X_test)
auc_dt = roc_auc_score(y_test, y_pred_proba_dt)

print(f"Skor AUC-ROC: {auc_dt:.4f}")
print(classification_report(y_test, y_pred_dt, target_names=['Lancar (0)', 'GalBay (1)']))

# -------------------------------------------------------------------

# Bagian 8: Kesimpulan
print("\n" + "="*50)
print("             PERBANDINGAN AKHIR MODEL")
print("="*50)
print(f"Model 1 - Logistic Regression: AUC = {auc_lr:.4f}")
print(f"Model 2 - RandomForest         : AUC = {auc_rf:.4f}")
print(f"Model 3 - DecisionTree         : AUC = {auc_dt:.4f}")
print("="*50)
print("\nModel dengan AUC-ROC tertinggi adalah model terbaik Anda.")
print("Periksa juga 'Recall' untuk 'GalBay (1)' pada setiap model.")
print("\n--- PROGRAM SELESAI ---")