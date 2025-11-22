from flask import Flask, request, render_template, jsonify
import summarizer
import traceback
import os

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16 MB max upload size

# --- Main Route ---
@app.route('/')
def index():
    """Renders the main HTML page."""
    return render_template('index.html')

# --- OCR Route ---
@app.route('/extract_text', methods=['POST'])
def extract_text_route():
    """Handles image upload and extracts text using OCR."""
    if 'screenshot' not in request.files:
        return jsonify({'error': 'No screenshot file found in the request.'}), 400
    
    file = request.files['screenshot']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file.'}), 400

    if file:
        try:
            text = summarizer.extract_text_from_image(file)
            # Check if the function returned an error message
            if "OCR Error:" in text:
                return jsonify({'error': text}), 500
            return jsonify({'text': text})
        except Exception:
            trace = traceback.format_exc()
            print(f"UNEXPECTED OCR ERROR: {trace}")
            return jsonify({'error': f'An unexpected server error occurred during OCR. Trace: {trace}'}), 500
    
    return jsonify({'error': 'An unknown error occurred.'}), 500


# --- Summarization Route ---
@app.route('/summarize', methods=['POST'])
def summarize_route():
    """Handles text summarization using one of the selected methods."""
    data = request.get_json()
    text = data.get('text')
    method = data.get('method')

    if not text or not method:
        return jsonify({'error': 'Missing text or summarization method.'}), 400

    try:
        summary = ""
        if method == 'tfidf':
            summary = summarizer.tfidf_summarizer(text)
        elif method == 'textrank':
            summary = summarizer.textrank_summarizer(text)
        elif method == 'transformers':
            summary = summarizer.transformers_summarizer(text)
        else:
            return jsonify({'error': 'Invalid summarization method specified.'}), 400
        
        return jsonify({'summary': summary})
    except Exception as e:
        trace = traceback.format_exc()
        print(f"SUMMARIZATION ERROR ({method}): {trace}")
        return jsonify({'error': f'An unexpected server error occurred during summarization. Details: {e}'}), 500


# --- Chatbot Route ---
@app.route('/chat', methods=['POST'])
def chat_route():
    """Handles follow-up questions for the AI chatbot."""
    data = request.get_json()
    question = data.get('question')
    context = data.get('context')

    if not question or not context:
        return jsonify({'error': 'Missing question or context for the chatbot.'}), 400
    
    try:
        answer = summarizer.chatbot_answer(question, context)
        return jsonify({'answer': answer})
    except Exception as e:
        trace = traceback.format_exc()
        print(f"CHATBOT ERROR: {trace}")
        return jsonify({'error': f'An unexpected server error occurred in the chatbot. Details: {e}'}), 500


if __name__ == '__main__':
    app.run(debug=True)