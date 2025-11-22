import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from heapq import nlargest
import networkx as nx
from transformers import pipeline
from PIL import Image
import pytesseract
import io
import os
import re

# --- Suppress TensorFlow/PyTorch warnings ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

# --- Robust NLTK Data Downloader ---
def download_nltk_data():
    # [UPDATE] Added 'averaged_perceptron_tagger_eng' which is required for newer NLTK versions
    required_packages = [
        'punkt', 
        'punkt_tab', 
        'stopwords', 
        'wordnet', 
        'averaged_perceptron_tagger',
        'averaged_perceptron_tagger_eng'
    ]
    
    for package in required_packages:
        try:
            if package == 'punkt' or package == 'punkt_tab':
                nltk.data.find(f'tokenizers/{package}')
            elif 'averaged_perceptron_tagger' in package:
                 nltk.data.find(f'taggers/{package}')
            else:
                nltk.data.find(f'corpora/{package}')
        except LookupError:
            print(f"NLTK package '{package}' not found. Downloading...")
            nltk.download(package, quiet=True)
            print(f"'{package}' downloaded successfully.")

print("Checking NLTK data...")
download_nltk_data()
print("NLTK check complete.")

# --- Pre-load models ---
print("Loading NLP models. This might take a moment...")
try:
    summarization_pipeline = pipeline('summarization', model="facebook/bart-large-cnn")
    qa_pipeline = pipeline('question-answering', model="distilbert-base-cased-distilled-squad")
    print("NLP models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}. AI features may be unavailable.")
    summarization_pipeline = None
    qa_pipeline = None

# --- Enhanced Preprocessing for Classic Algorithms ---
def get_wordnet_pos(word):
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ, "N": wordnet.NOUN, "V": wordnet.VERB, "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)

def preprocess_and_tokenize(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(nltk.corpus.stopwords.words('english'))
    original_sentences = nltk.sent_tokenize(text)
    cleaned_sentences = []
    for sentence in original_sentences:
        words = nltk.word_tokenize(sentence.lower())
        lemmatized_words = [lemmatizer.lemmatize(w, get_wordnet_pos(w)) for w in words if w not in stop_words and w not in string.punctuation]
        cleaned_sentences.append(" ".join(lemmatized_words))
    return original_sentences, cleaned_sentences

# --- Helper: Clean Chat Logs for Deep Learning ---
def clean_chat_for_bart(text):
    """Removes timestamps and extra noise from chat logs."""
    text = re.sub(r'\d{1,2}:\d{2}\s?[apAP][mM]', '', text)
    text = text.replace('|', '')
    text = ' '.join(text.split())
    return text

# --- Summarization Methods ---
def tfidf_summarizer(text, num_sentences=3):
    original_sentences, cleaned_sentences = preprocess_and_tokenize(text)
    if len(original_sentences) < num_sentences: return "Input text is too short for a meaningful summary."
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(cleaned_sentences)
    sentence_scores = tfidf_matrix.sum(axis=1)
    top_sentence_indices = nlargest(num_sentences, range(len(original_sentences)), key=lambda i: sentence_scores[i, 0])
    top_sentence_indices.sort()
    return ' '.join([original_sentences[i] for i in top_sentence_indices])

def textrank_summarizer(text, num_sentences=3):
    original_sentences, cleaned_sentences = preprocess_and_tokenize(text)
    if len(original_sentences) < num_sentences: return "Input text is too short for a meaningful summary."
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(cleaned_sentences)
    similarity_matrix = (tfidf_matrix * tfidf_matrix.T).A
    graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(graph, max_iter=1000)
    ranked_indices = sorted(range(len(original_sentences)), key=lambda i: scores[i], reverse=True)
    top_sentence_indices = ranked_indices[:num_sentences]
    top_sentence_indices.sort()
    return ' '.join([original_sentences[i] for i in top_sentence_indices])

def transformers_summarizer(text):
    if not summarization_pipeline: raise RuntimeError("Summarization model could not be loaded.")
    cleaned_text = clean_chat_for_bart(text)
    summary_result = summarization_pipeline(cleaned_text, max_length=150, min_length=40, do_sample=False, length_penalty=1.0)
    return summary_result[0]['summary_text']

# --- AI Chatbot ---
def chatbot_answer(question, context):
    if not qa_pipeline: raise RuntimeError("Question-Answering model could not be loaded.")
    result = qa_pipeline(question=question, context=context)
    return result['answer']

# --- OCR Function ---
def extract_text_from_image(image_file):
    try:
        image_bytes = image_file.read()
        image = Image.open(io.BytesIO(image_bytes))
        text = pytesseract.image_to_string(image)
        if not text.strip():
            return "OCR Error: No text could be extracted from the image. It might be too blurry or have a complex layout."
        return text
    except pytesseract.TesseractNotFoundError:
        return "OCR Error: Tesseract is not installed or not in your system's PATH. Please follow installation instructions."
    except Exception as e:
        return f"OCR Error: Could not process the image. Details: {e}"