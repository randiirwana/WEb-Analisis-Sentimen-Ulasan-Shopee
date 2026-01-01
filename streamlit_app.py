import streamlit as st
import pandas as pd
import re
import nltk
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO
import joblib
import os

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

st.set_page_config(page_title="Shopee Sentiment (Streamlit)", layout="wide")

st.title("📊 Analisis Sentimen Ulasan Shopee — Streamlit")
st.write("Ringkasan: muat dataset, pilih kolom ulasan, latih atau muat model, lalu prediksi teks.")

# --------------------
# Utilities / Resources
# --------------------
@st.cache_data
def load_csv(path):
    # try different encodings and skip bad lines
    for enc in ('utf-8', 'latin1', 'cp1252'):
        try:
            df = pd.read_csv(path, encoding=enc, engine='python', on_bad_lines='skip')
            return df
        except Exception:
            continue
    raise RuntimeError("Gagal membaca CSV dengan encoding standar.")

@st.cache_resource
def get_stemmer_and_stopwords():
    stop_words = set(stopwords.words('indonesian'))
    stemmer = StemmerFactory().create_stemmer()
    return stemmer, stop_words

stemmer, stop_words = get_stemmer_and_stopwords()

# safe preprocessing adapted from app.py
def preprocess_text_raw(x):
    if pd.isna(x):
        return ""
    text = str(x).lower()
    text = re.sub(r'http\S+|www\.\S+|@\w+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    filtered = []
    for w in tokens:
        if w in stop_words or any(ch.isdigit() for ch in w) or len(w) < 2 or len(w) > 30:
            continue
        try:
            s = stemmer.stem(w)
        except Exception:
            s = w
        filtered.append(s)
        if len(filtered) >= 200:
            break
    return ' '.join(filtered)

# quick sentiment labeling (same heuristic as model.ipynb)
positive_words = ['bagus','baik','puas','senang','mantap','mudah','praktis','cocok','suka','terima kasih','murah','cepat','sesuai','berkualitas','memuaskan','rekomendasi','terbaik','membantu','nyaman','lengkap']
negative_words = ['buruk','jelek','kecewa','sangat buruk','tidak puas','mengecewakan','lambat','susah','sulit','tidak sesuai','rusak','gagal','masalah','ganggu','tidak nyaman','mahal','sampah','benci','jengkel','muak']

def classify_sentiment(text):
    if pd.isna(text):
        return 'neutral'
    tl = str(text).lower()
    pos = sum(1 for w in positive_words if w in tl)
    neg = sum(1 for w in negative_words if w in tl)
    if neg > pos:
        return 'negative'
    if pos > neg:
        return 'positive'
    return 'neutral'

# wordcloud helper
def make_wordcloud_img(text, colormap='viridis', bg_color='white'):
    if not text or len(text.strip())==0:
        return None
    wc = WordCloud(width=800, height=400, background_color=bg_color, colormap=colormap, max_words=200)
    wc = wc.generate(text)
    buf = BytesIO()
    plt.figure(figsize=(8,4))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    buf.seek(0)
    return buf

# load or train model
@st.cache_resource
def load_or_train_model(df=None, review_col='review'):
    model_path = 'model/svm_model.pkl'
    vec_path = 'model/tfidf.pkl'
    if os.path.exists(model_path) and os.path.exists(vec_path):
        model = joblib.load(model_path)
        vec = joblib.load(vec_path)
        return model, vec, None

    if df is None:
        return None, None, 'No data to train model.'

    if review_col not in df.columns:
        return None, None, f"Review column '{review_col}' not in DataFrame"

    # prepare sentiment and clean text
    df['sentiment'] = df[review_col].apply(classify_sentiment)
    df['clean_review'] = df[review_col].apply(preprocess_text_raw)
    X = df['clean_review']
    y = df['sentiment'].map({'positive':1,'negative':0,'neutral':0})

    if y.nunique() == 1:
        # cannot stratify; but we'll train anyway and warn
        stratify = None
    else:
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    model = SVC(kernel='linear', probability=True, random_state=42)
    model.fit(X_train_tfidf, y_train)

    # save
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)

    report = {
        'accuracy': float(accuracy_score(y_test, model.predict(X_test_tfidf)))
    }
    return model, vectorizer, report

# --------------------
# Sidebar: data / model controls
# --------------------
with st.sidebar:
    st.header('⚙️ Pengaturan')
    uploaded = st.file_uploader('Unggah CSV dataset (opsional)', type=['csv'])
    use_example = st.checkbox('Gunakan dataset bawaan (dataset_shopee.csv)', value=True)
    if uploaded is None and use_example:
        csv_path = 'dataset_shopee.csv'
    elif uploaded is not None:
        csv_path = uploaded
    else:
        csv_path = None

    st.markdown('---')
    st.write('Model & aksi')
    retrain = st.button('Latih Ulang Model (pakai dataset terpilih)')
    force_reload_model = st.button('Muat model tersimpan')

# --------------------
# Load data if provided
# --------------------
df = None
if csv_path:
    try:
        if isinstance(csv_path, str):
            df = load_csv(csv_path)
        else:
            df = pd.read_csv(csv_path)
    except Exception as e:
        st.sidebar.error(f"Gagal membaca CSV: {e}")

if df is None:
    st.info('Tidak ada dataset dimuat. Anda bisa menggunakan dataset lokal `dataset_shopee.csv` atau mengunggah CSV Anda.')

# If df exists, try to normalize header if malformed
if df is not None:
    # basic header sanity: if header looks like data, try reading without header
    def header_looks_like_data(cols):
        for c in cols:
            s = str(c)
            if len(s) > 80 or s.count(' ') > 8 or len(re.findall(r'[,.!?]', s)) > 0:
                return True
        return False
    if header_looks_like_data(df.columns):
        st.sidebar.warning('Terlihat header CSV mungkin merupakan baris data; mencoba pembacaan ulang tanpa header...')
        df = load_csv(csv_path)  # load_csv already has fallback; keep it

# choose review column if df loaded
review_col = None
if df is not None:
    object_cols = df.select_dtypes(include=['object']).columns.tolist()
    # auto select most likely text by average length
    if object_cols:
        avg_lens = {c: df[c].dropna().astype(str).map(len).mean() if df[c].dropna().size>0 else 0 for c in object_cols}
        review_col = max(avg_lens, key=avg_lens.get)
    review_col = st.sidebar.selectbox('Pilih kolom review/ulasan', options=list(df.columns) if df is not None else ['review'], index=list(df.columns).index(review_col) if review_col in list(df.columns) else 0)

# load or train model
model, vectorizer, train_report = load_or_train_model(df if retrain or df is not None else None, review_col if review_col else 'review')

if force_reload_model:
    # attempt to reload saved model
    try:
        model_path = 'model/svm_model.pkl'
        vec_path = 'model/tfidf.pkl'
        if os.path.exists(model_path) and os.path.exists(vec_path):
            model = joblib.load(model_path)
            vectorizer = joblib.load(vec_path)
            st.sidebar.success('Model dimuat dari disk.')
        else:
            st.sidebar.error('Model tersimpan tidak ditemukan di folder model/.')
    except Exception as e:
        st.sidebar.error(f'Gagal memuat model: {e}')

# display model status
if model is not None and vectorizer is not None:
    st.sidebar.success('Model siap 📦')
    if train_report:
        st.sidebar.write(f"Akurasi (validasi): {train_report.get('accuracy', 'n/a'):.3f}")
else:
    st.sidebar.warning('Model belum tersedia. Tekan *Latih Ulang Model* untuk membuat model dari dataset yang dimuat.')

# --------------------
# Main app: Predict UI
# --------------------
col1, col2 = st.columns((2,1))
with col1:
    st.header('✍️ Prediksi Sentimen')
    txt = st.text_area('Masukkan ulasan (bahasa Indonesia):', height=160)
    if st.button('Prediksi'):
        if not txt.strip():
            st.error('Silakan masukkan teks ulasan.')
        elif not model or not vectorizer:
            st.error('Model tidak tersedia. Muat atau latih model terlebih dahulu.')
        else:
            clean = preprocess_text_raw(txt)
            vec = vectorizer.transform([clean])
            pred = model.predict(vec)[0]
            prob = float(model.predict_proba(vec).max())
            label = 'POSITIF' if pred == 1 else 'NEGATIF'
            st.success(f'Sentimen: {label}  — Confidence: {prob*100:.2f}%')

    st.markdown('---')
    if df is not None:
        st.subheader('Preview data')
        st.dataframe(df.head(6))

with col2:
    st.header('Status & Statistik')
    if df is not None and 'sentiment' not in df.columns:
        st.info('Sedang membuat label sentimen cepat (heuristik kata kunci) untuk ringkasan...')
        df['sentiment'] = df[review_col].apply(classify_sentiment)
    if df is not None:
        counts = df['sentiment'].value_counts()
        st.write(counts)
        # wordclouds
        pos_text = ' '.join(df[df['sentiment']=='positive'][review_col].dropna().astype(str).tolist())
        neg_text = ' '.join(df[df['sentiment']=='negative'][review_col].dropna().astype(str).tolist())
        img_pos = make_wordcloud_img(pos_text, colormap='Greens', bg_color='white')
        img_neg = make_wordcloud_img(neg_text, colormap='Reds', bg_color='black')
        cols = st.columns(2)
        with cols[0]:
            st.subheader('Positif')
            if img_pos:
                st.image(img_pos)
            else:
                st.write('Tidak ada data positif')
        with cols[1]:
            st.subheader('Negatif')
            if img_neg:
                st.image(img_neg)
            else:
                st.write('Tidak ada data negatif')

# footer / run instructions
st.markdown('---')
st.write('Menjalankan Streamlit:')
st.code('streamlit run streamlit_app.py', language='bash')

# end
