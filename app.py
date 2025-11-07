from flask import Flask, request, jsonify
from flask_cors import CORS
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
import os

# Unduh tokenizer
nltk.download('punkt')

app = Flask(__name__)
CORS(app)  # supaya Laravel bisa akses API ini tanpa error CORS

MODEL_PATH = "word2vec.model"
wordvec = None


# ======================
# Helper: Train Word2Vec
# ======================
def train_word2vec(texts):
    """Melatih model Word2Vec berdasarkan teks input."""
    global wordvec
    tokenized_data = [word_tokenize(text.lower()) for text in texts]

    wordvec = Word2Vec(
        sentences=tokenized_data,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4,
        sg=1,          # 1 = Skip-gram, 0 = CBOW
        epochs=10
    )
    wordvec.save(MODEL_PATH)
    return True


# ======================
# Routes / Endpoints
# ======================
@app.route('/')
def home():
    return jsonify({
        "message": "Word2Vec Flask API aktif 🚀",
        "endpoints": {
            "POST /train-text": "Latih model dari input teks (JSON)",
            "POST /train-file": "Latih model dari file .txt",
            "GET /vocab": "Lihat daftar kata",
            "GET /vector?word=kata": "Ambil embedding kata",
            "GET /similar?word=kata": "Cari kata mirip"
        }
    })


# 🧩 Latih model dari input teks JSON
@app.route('/train-text', methods=['POST'])
def train_from_text():
    data = request.get_json()
    if not data or 'texts' not in data:
        return jsonify({"error": "Masukkan JSON dengan key 'texts' (list kalimat)."}), 400

    texts = data['texts']
    train_word2vec(texts)
    return jsonify({"message": "✅ Model berhasil dilatih dari input teks."})


# 🧾 Latih model dari file upload
@app.route('/train-file', methods=['POST'])
def train_from_file():
    if 'file' not in request.files:
        return jsonify({"error": "Harap unggah file teks (.txt)."}), 400

    file = request.files['file']
    if not file.filename.endswith('.txt'):
        return jsonify({"error": "Hanya mendukung file .txt."}), 400

    content = file.read().decode('utf-8').splitlines()
    train_word2vec(content)
    return jsonify({"message": f"✅ Model berhasil dilatih dari file '{file.filename}'."})


# 📚 Lihat vocabulary
@app.route('/vocab', methods=['GET'])
def get_vocab():
    global wordvec
    if wordvec is None:
        if not os.path.exists(MODEL_PATH):
            return jsonify({"error": "Model belum dilatih."}), 400
        wordvec = Word2Vec.load(MODEL_PATH)

    words = list(wordvec.wv.index_to_key)
    return jsonify({"vocabulary": words})


# 🔡 Lihat vektor kata
@app.route('/vector', methods=['GET'])
def get_vector():
    word = request.args.get('word')
    if not word:
        return jsonify({"error": "Parameter 'word' wajib diisi."}), 400

    global wordvec
    if wordvec is None:
        if not os.path.exists(MODEL_PATH):
            return jsonify({"error": "Model belum dilatih."}), 400
        wordvec = Word2Vec.load(MODEL_PATH)

    if word not in wordvec.wv:
        return jsonify({"error": f"Kata '{word}' tidak ditemukan dalam vocabulary."}), 404

    return jsonify({
        "word": word,
        "vector": wordvec.wv[word].tolist()
    })


# 🤝 Cari kata mirip
@app.route('/similar', methods=['GET'])
def get_similar():
    word = request.args.get('word')
    if not word:
        return jsonify({"error": "Parameter 'word' wajib diisi."}), 400

    global wordvec
    if wordvec is None:
        if not os.path.exists(MODEL_PATH):
            return jsonify({"error": "Model belum dilatih."}), 400
        wordvec = Word2Vec.load(MODEL_PATH)

    if word not in wordvec.wv:
        return jsonify({"error": f"Kata '{word}' tidak ditemukan dalam vocabulary."}), 404

    similar = wordvec.wv.most_similar(word, topn=5)
    return jsonify({
        "word": word,
        "similar_words": similar
    })


# Jalankan server
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
