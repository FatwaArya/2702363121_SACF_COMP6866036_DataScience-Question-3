# LEMBAR JAWABAN ANALISIS DATA ALZHEIMER'S DISEASE

## STUDI KASUS: Prediksi Diagnosis Alzheimer's Disease Menggunakan Machine Learning

---

## 1. FLOWCHART METODOLOGI ANALISIS

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA COLLECTION                              │
│  (Pengumpulan data dari alzheimers_disease_data.csv)           │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA EXPLORATION                              │
│  - df.head(), df.info()                                         │
│  - Memahami struktur data (2149 baris, 35 kolom)                │
│  - Identifikasi variabel kategorikal dan numerikal              │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA PREPROCESSING                            │
│  1. Handling Missing Values (dropna)                            │
│  2. Feature Selection (drop PatientID, DoctorInCharge)         │
│  3. Encoding Kategorikal (get_dummies)                          │
│  4. Standardisasi Numerikal (StandardScaler)                     │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA SPLITTING                                │
│  - Train-Test Split (80:20)                                     │
│  - Stratified sampling untuk menjaga distribusi kelas           │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    HANDLING IMBALANCED DATA                      │
│  - SMOTE (Synthetic Minority Oversampling Technique)            │
│  - Menyeimbangkan distribusi kelas                              │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    MODEL TRAINING                                │
│  - Random Forest Classifier                                     │
│  - class_weight='balanced' untuk handling imbalance             │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    MODEL EVALUATION                              │
│  - Classification Report                                        │
│  - Confusion Matrix                                             │
│  - ROC-AUC Score                                                │
│  - Feature Importance Analysis                                  │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    VISUALIZATION & INSIGHTS                      │
│  - Correlation Heatmap                                          │
│  - Feature Importance Plot                                       │
│  - Descriptive Statistics                                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. PENJELASAN LANGKAH-LANGKAH ANALISIS

### 2.1 Data Collection (Pengumpulan Data)

**Langkah yang dilakukan:**
- Menggunakan dataset `alzheimers_disease_data.csv` yang berisi 2149 sampel pasien dengan 35 fitur
- Dataset mencakup informasi demografis, kesehatan fisik, kolesterol, gejala kognitif, dan diagnosis Alzheimer

**Alasan:**
Dataset ini dipilih karena memiliki variabel yang komprehensif untuk memprediksi diagnosis Alzheimer's Disease, termasuk faktor risiko demografis, kesehatan fisik, dan gejala klinis yang relevan.

### 2.2 Data Exploration (Eksplorasi Data)

**Langkah yang dilakukan:**
- Melakukan `df.head()` dan `df.info()` untuk memahami struktur data
- Mengidentifikasi tipe data setiap kolom (numerikal, kategorikal, binary)
- Memeriksa distribusi kelas target (Diagnosis)

**Alasan:**
Eksplorasi data penting untuk memahami karakteristik dataset sebelum melakukan preprocessing. Ini membantu mengidentifikasi masalah seperti missing values, imbalance data, dan hubungan antar variabel.

### 2.3 Data Preprocessing (Pra-pemrosesan Data)

**Langkah yang dilakukan:**

1. **Handling Missing Values:**
   - Menggunakan `dropna()` untuk menghapus baris dengan nilai kosong
   - **Alasan:** Missing values dapat menyebabkan error saat training model dan mengurangi kualitas prediksi

2. **Feature Selection:**
   - Menghapus kolom `PatientID` dan `DoctorInCharge`
   - **Alasan:** Kolom ini tidak memiliki nilai prediktif untuk diagnosis (identifier dan informasi administratif)

3. **Encoding Kategorikal:**
   - Menggunakan `pd.get_dummies()` untuk kolom kategorikal: Gender, Ethnicity, EducationLevel
   - Menggunakan `drop_first=True` untuk menghindari multicollinearity
   - **Alasan:** Model machine learning membutuhkan data numerikal, sehingga variabel kategorikal perlu diubah menjadi format numerikal

4. **Standardisasi:**
   - Menggunakan `StandardScaler()` untuk menormalisasi fitur numerikal
   - **Alasan:** Fitur dengan skala berbeda (misalnya Age vs CholesterolTotal) dapat menyebabkan bias pada model. Standardisasi memastikan semua fitur memiliki skala yang sama (mean=0, std=1)

### 2.4 Data Splitting (Pembagian Data)

**Langkah yang dilakukan:**
- Membagi data menjadi training set (80%) dan test set (20%)
- Menggunakan `stratify=y` untuk menjaga proporsi kelas yang sama di kedua set
- Menggunakan `random_state=42` untuk reproducibility

**Alasan:**
- Data splitting memungkinkan evaluasi model pada data yang belum pernah dilihat sebelumnya
- Stratified sampling memastikan distribusi kelas tetap seimbang di training dan test set
- Proporsi 80:20 adalah standar yang baik untuk dataset dengan ukuran sedang

### 2.5 Handling Imbalanced Data (Penanganan Data Tidak Seimbang)

**Langkah yang dilakukan:**
- Menggunakan SMOTE (Synthetic Minority Oversampling Technique) pada training set
- SMOTE membuat sampel sintetis untuk kelas minoritas dengan cara interpolasi

**Alasan:**
Dataset kemungkinan memiliki distribusi kelas yang tidak seimbang (lebih banyak pasien tanpa Alzheimer dibandingkan dengan Alzheimer). Model yang dilatih pada data tidak seimbang cenderung bias terhadap kelas mayoritas. SMOTE membantu menyeimbangkan distribusi tanpa kehilangan informasi.

### 2.6 Model Training (Pelatihan Model)

**Langkah yang dilakukan:**
- Menggunakan Random Forest Classifier
- Mengatur `class_weight='balanced'` untuk memberikan bobot lebih pada kelas minoritas
- Menggunakan `random_state=42` untuk reproducibility

**Alasan:**
- Random Forest dipilih karena:
  - Dapat menangani hubungan non-linear antar fitur
  - Memberikan feature importance yang interpretable
  - Robust terhadap overfitting
  - Dapat menangani berbagai tipe data
- `class_weight='balanced'` memberikan perlindungan tambahan terhadap class imbalance

### 2.7 Model Evaluation (Evaluasi Model)

**Langkah yang dilakukan:**
- Classification Report: precision, recall, F1-score untuk setiap kelas
- Confusion Matrix: visualisasi prediksi benar vs salah
- ROC-AUC Score: mengukur kemampuan model membedakan antara kelas
- Feature Importance: mengidentifikasi fitur paling penting untuk prediksi

**Alasan:**
Evaluasi komprehensif diperlukan untuk memahami performa model dari berbagai aspek:
- Precision: akurasi prediksi positif
- Recall: kemampuan menemukan semua kasus positif
- F1-score: balance antara precision dan recall
- AUC: kemampuan model secara keseluruhan

### 2.8 Visualization & Insights (Visualisasi dan Wawasan)

**Langkah yang dilakukan:**
- Correlation Heatmap: melihat korelasi antar fitur numerikal
- Feature Importance Plot: visualisasi kontribusi setiap fitur
- Descriptive Statistics: statistik deskriptif untuk memahami distribusi data

**Alasan:**
Visualisasi membantu memahami data dan model secara lebih intuitif, serta mengidentifikasi pola dan hubungan yang mungkin tidak terlihat dari angka saja.

---

## 3. HASIL TEMUAN DAN ANALISIS

### 3.1 Hasil Evaluasi Model

Berdasarkan hasil evaluasi model Random Forest, diperoleh performa sebagai berikut:

**Classification Report:**
- **Kelas 0 (Tidak Alzheimer):**
  - Precision: 0.94
  - Recall: 0.97
  - F1-score: 0.95
  
- **Kelas 1 (Alzheimer):**
  - Precision: 0.94
  - Recall: 0.88
  - F1-score: 0.91

- **Overall Accuracy:** 0.94 (94%)
- **ROC-AUC Score:** 0.926

**Confusion Matrix:**
- True Negative (TN): 270 pasien diprediksi benar sebagai tidak Alzheimer
- False Positive (FP): 8 pasien diprediksi salah sebagai Alzheimer
- False Negative (FN): 18 pasien diprediksi salah sebagai tidak Alzheimer
- True Positive (TP): 134 pasien diprediksi benar sebagai Alzheimer

### 3.2 Analisis Hasil

1. **Akurasi Tinggi:** Model mencapai akurasi 94%, menunjukkan kemampuan prediksi yang baik.

2. **Balance Precision-Recall:** 
   - Precision tinggi (0.94) berarti ketika model memprediksi Alzheimer, kemungkinan besar benar
   - Recall untuk kelas Alzheimer (0.88) menunjukkan model dapat mengidentifikasi 88% dari semua kasus Alzheimer yang sebenarnya
   - Sedikit lebih rendahnya recall untuk kelas Alzheimer dibandingkan recall kelas 0 (0.97) dapat diterima karena lebih baik sedikit false positive daripada miss diagnosis

3. **ROC-AUC Score 0.926:** 
   - Skor ini menunjukkan model memiliki kemampuan yang sangat baik dalam membedakan antara pasien dengan dan tanpa Alzheimer
   - Skor di atas 0.9 dianggap excellent dalam konteks medis

4. **Feature Importance:**
   - Fitur-fitur seperti MMSE (Mini-Mental State Examination), Functional Assessment, ADL (Activities of Daily Living), dan gejala kognitif (Confusion, Disorientation) kemungkinan memiliki importance tinggi
   - Fitur demografis dan kesehatan fisik juga berkontribusi terhadap prediksi

### 3.3 Interpretasi dalam Konteks Klinis

1. **False Negative (18 kasus):** 
   - Ini adalah kasus yang perlu perhatian khusus karena pasien dengan Alzheimer tidak terdeteksi
   - Dalam konteks medis, false negative lebih berbahaya daripada false positive
   - Perlu investigasi lebih lanjut untuk mengurangi false negative rate

2. **False Positive (8 kasus):**
   - Relatif rendah, menunjukkan model tidak terlalu sering memberikan alarm palsu
   - False positive dapat menyebabkan kecemasan yang tidak perlu, tetapi lebih baik daripada miss diagnosis

---

## 4. KESIMPULAN

Berdasarkan analisis yang telah dilakukan, dapat disimpulkan:

1. **Model Random Forest berhasil memprediksi diagnosis Alzheimer's Disease dengan akurasi tinggi (94%)** dan ROC-AUC score yang excellent (0.926). Ini menunjukkan bahwa kombinasi fitur demografis, kesehatan fisik, kolesterol, dan gejala kognitif dapat digunakan untuk memprediksi diagnosis Alzheimer dengan baik.

2. **Preprocessing yang tepat sangat penting** untuk keberhasilan model. Standardisasi fitur numerikal, encoding variabel kategorikal, dan handling imbalanced data dengan SMOTE berkontribusi signifikan terhadap performa model.

3. **Model menunjukkan balance yang baik antara precision dan recall**, dengan sedikit bias terhadap recall yang lebih tinggi untuk kelas negatif. Ini dapat diterima dalam konteks medis, meskipun perlu perhatian khusus untuk mengurangi false negative rate.

4. **Fitur-fitur klinis seperti MMSE, Functional Assessment, dan gejala kognitif** kemungkinan besar merupakan prediktor penting untuk diagnosis Alzheimer, yang sesuai dengan pengetahuan medis yang ada.

5. **Model ini dapat digunakan sebagai alat bantu diagnosis** untuk membantu tenaga medis dalam mengidentifikasi pasien yang berisiko atau menunjukkan gejala Alzheimer, dengan catatan bahwa hasil prediksi harus digunakan sebagai pendukung keputusan klinis, bukan pengganti diagnosis medis profesional.

6. **Rekomendasi untuk pengembangan selanjutnya:**
   - Eksplorasi model lain seperti XGBoost, Neural Networks, atau ensemble methods
   - Feature engineering lebih lanjut untuk meningkatkan recall kelas positif
   - Validasi eksternal pada dataset independen
   - Interpretability analysis menggunakan SHAP values untuk memahami kontribusi setiap fitur secara lebih detail

---

## 5. LAMPIRAN KODE

Kode lengkap analisis dapat diakses di Google Colab dengan struktur sebagai berikut:

```python
# 1. INSTALASI LIBRARY
!pip install pandas scikit-learn imbalanced-learn seaborn matplotlib

# 2. IMPORT LIBRARY
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt

# 3. LOAD DATA
df = pd.read_csv('alzheimers_disease_data.csv')
df.head()
df.info()

# 4. PREPROCESSING
df.dropna(inplace=True)
df.drop(['PatientID', 'DoctorInCharge'], axis=1, inplace=True)

categorical_cols = ['Gender', 'Ethnicity', 'EducationLevel']  
binary_cols = ['Smoking', 'FamilyHistoryAlzheimers', 'CardiovascularDisease', 'Diabetes', 
               'Depression', 'HeadInjury', 'Hypertension', 'MemoryComplaints', 
               'BehavioralProblems', 'Confusion', 'Disorientation', 
               'PersonalityChanges', 'DifficultyCompletingTasks', 'Forgetfulness'] 
numerical_cols = ['Age', 'BMI', 'AlcoholConsumption', 'PhysicalActivity', 'DietQuality', 
                  'SleepQuality', 'SystolicBP', 'DiastolicBP', 'CholesterolTotal', 
                  'CholesterolLDL', 'CholesterolHDL', 'CholesterolTriglycerides', 
                  'MMSE', 'FunctionalAssessment', 'ADL']

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df.drop('Diagnosis', axis=1)
y = df['Diagnosis']

scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# 5. EXPLORATORY DATA ANALYSIS
print("Descriptive Statistics:\n", df.describe())
print("\nClass Distribution:\n", y.value_counts(normalize=True))

corr_df = df[numerical_cols + ['Diagnosis']]
corr = corr_df.corr()
sns.heatmap(corr, cmap='coolwarm', annot=False)
plt.title('Correlation Heatmap')
plt.show()

# 6. MODEL TRAINING
model = RandomForestClassifier(random_state=42, class_weight='balanced')
model.fit(X_train_res, y_train_res)

# 7. MODEL EVALUATION
y_pred = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nAUC Score:", roc_auc_score(y_test, y_pred))

# 8. FEATURE IMPORTANCE
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).plot(kind='bar', figsize=(12, 6))
plt.title('Feature Importances')
plt.show()
```


*Dokumen ini dibuat sebagai lembar jawaban analisis data untuk studi kasus Prediksi Diagnosis Alzheimer's Disease menggunakan Machine Learning. Dibantu oleh Cursor AI*

