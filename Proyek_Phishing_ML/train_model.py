import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

print("Mulai melatih model...")

# 1. Data Dummy (Nanti ganti dengan dataset aslimu yang ribuan baris)
data = {
    'url': ['http://uniska-bjm.ac.id', 'http://hadiah-bank-palsu.com'],
    'teks_website': ['Portal akademik resmi', 'Klaim hadiah uang tunai login disini'],
    'label': [1, -1] # 1 Asli, -1 Phishing
}
df = pd.DataFrame(data)

# 2. Ekstraksi Fitur
df['panjang_url'] = df['url'].apply(len)
tfidf = TfidfVectorizer(max_features=100)
teks_vektor = tfidf.fit_transform(df['teks_website']).toarray()
df_teks = pd.DataFrame(teks_vektor, columns=tfidf.get_feature_names_out())
X = pd.concat([df[['panjang_url']], df_teks], axis=1)
y = df['label']

# 3. Latih Random Forest
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# 4. SIMPAN MODEL DAN TF-IDF (Sangat Penting!)
joblib.dump(model, 'model_rf.pkl')
joblib.dump(tfidf, 'tfidf_vektor.pkl')

print("✅ Model AI berhasil disimpan sebagai model_rf.pkl dan tfidf_vektor.pkl")