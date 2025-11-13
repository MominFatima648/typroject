#!/usr/bin/env python3
"""
Real-Time Translator Backend - Fixed Version
With proper language code handling and error fixes
"""

import logging
import time
import re
import json
import hashlib
import os
import base64
from functools import wraps, lru_cache
from datetime import datetime
from typing import Dict, List, Optional
from io import BytesIO

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from googletrans import Translator, LANGUAGES

try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("Warning: pytesseract/PIL not available. OCR features disabled.")

# ==================== CONFIGURATION ====================


class Config:
    """Application configuration"""
    DEBUG = os.environ.get('DEBUG', 'False').lower() == 'true'
    HOST = '127.0.0.1'
    PORT = 5000
    MAX_TEXT_LENGTH = 10000
    MAX_CHUNK_SIZE = 500
    TRANSLATION_TIMEOUT = 30
    MAX_RETRIES = 3
    CACHE_ENABLED = False  # Disable Redis for now
    LOG_LEVEL = logging.INFO

# ==================== LOGGING ====================

logging.basicConfig(
    level=Config.LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== SIMPLE CACHE ====================

class SimpleCache:
    """Simple in-memory cache"""
    def __init__(self):
        self.cache = {}
        self.max_size = 100

    def get(self, key):
        return self.cache.get(key)

    def set(self, key, value):
        if len(self.cache) >= self.max_size:
            # Remove oldest entry
            oldest = next(iter(self.cache))
            del self.cache[oldest]
        self.cache[key] = value

# ==================== TRANSLATION MANAGER ====================

class TranslationManager:
    """Translation management"""

    def __init__(self):
        self.translator = Translator()
        self.cache = SimpleCache()
        self.stats = {
            'total_translations': 0,
            'total_characters': 0,
            'errors': 0
        }

    def translate(self, text: str, target_lang: str, source_lang: str = 'auto') -> Dict:
        """Translate text with caching and error handling"""

        try:
            # Validate and clean inputs
            text = self._validate_text(text)
            target_lang = self._normalize_language_code(target_lang)
            source_lang = self._normalize_language_code(source_lang)

            # Check cache
            cache_key = f"{text}:{target_lang}:{source_lang}"
            cached = self.cache.get(cache_key)
            if cached:
                logger.info(f"Cache hit for: {text[:50]}...")
                return cached

            # Perform translation
            result = self._translate_with_retry(text, target_lang, source_lang)

            # Cache result
            self.cache.set(cache_key, result)

            # Update stats
            self.stats['total_translations'] += 1
            self.stats['total_characters'] += len(text)

            return result

        except Exception as e:
            logger.error(f"Translation failed: {e}")
            self.stats['errors'] += 1
            raise

    def translate_long(self, text: str, target_lang: str, source_lang: str = 'auto') -> Dict:
        """Translate long text by chunking"""

        chunks = self._chunk_text(text, Config.MAX_CHUNK_SIZE)
        translated_chunks = []
        detected_lang = 'auto'
        failed_chunks = 0

        logger.info(f"Processing {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            try:
                result = self.translate(chunk, target_lang, source_lang)
                translated_chunks.append(result['translated_text'])

                if i == 0:
                    detected_lang = result.get('source_language', 'auto')

            except Exception as e:
                logger.error(f"Chunk {i+1} failed: {e}")
                translated_chunks.append(chunk)
                failed_chunks += 1

        success_rate = (len(chunks) - failed_chunks) / len(chunks) if chunks else 0

        return {
            'original_text': text,
            'translated_text': ' '.join(translated_chunks),
            'source_language': detected_lang,
            'target_language': target_lang,
            'chunks_processed': len(chunks),
            'chunks_failed': failed_chunks,
            'success_rate': success_rate,
            'confidence': max(0.5, 0.95 * success_rate)
        }

    def _translate_with_retry(self, text: str, target_lang: str, source_lang: str) -> Dict:
        """Translate with retry logic"""

        last_error = None

        for attempt in range(Config.MAX_RETRIES):
            try:
                result = self.translator.translate(text, dest=target_lang, src=source_lang)

                if not result or not result.text:
                    raise ValueError("Empty translation result")

                return {
                    'original_text': text,
                    'translated_text': result.text,
                    'source_language': result.src,
                    'target_language': target_lang,
                    'confidence': 0.95,
                    'timestamp': datetime.utcnow().isoformat()
                }

            except Exception as e:
                last_error = e
                logger.warning(f"Translation attempt {attempt + 1} failed: {e}")

                if attempt < Config.MAX_RETRIES - 1:
                    time.sleep(0.5 * (attempt + 1))

        raise Exception(f"Translation failed after {Config.MAX_RETRIES} attempts: {last_error}")

    def _chunk_text(self, text: str, max_length: int) -> List[str]:
        """Split text into chunks"""
        if len(text) <= max_length:
            return [text]

        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= max_length:
                current_chunk = (current_chunk + " " + sentence).strip()
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _validate_text(self, text: str) -> str:
        """Validate and sanitize text"""
        if not isinstance(text, str):
            raise ValueError("Text must be a string")

        # Remove dangerous characters but keep regular punctuation
        text = re.sub(r'[<>]', '', text)
        text = text.strip()

        if not text:
            raise ValueError("Text cannot be empty")

        if len(text) > Config.MAX_TEXT_LENGTH:
            raise ValueError(f"Text too long (max {Config.MAX_TEXT_LENGTH} characters)")

        return text

    def _normalize_language_code(self, lang_code: str) -> str:
        """Normalize language code to standard format"""
        if not isinstance(lang_code, str):
            raise ValueError("Language code must be a string")

        if lang_code == 'auto':
            return lang_code

        lang_code = lang_code.lower().strip()

        # Handle variants like en-gb, zh-cn, etc.
        if '-' in lang_code:
            base_code = lang_code.split('-')[0]

            # Map common variants to googletrans codes
            variant_map = {
                'zh-cn': 'zh-cn',
                'zh-tw': 'zh-tw',
                'pt-br': 'pt',
                'pt-pt': 'pt',
                'en-us': 'en',
                'en-gb': 'en',
                'es-es': 'es',
                'es-mx': 'es',
                'fr-fr': 'fr',
                'fr-ca': 'fr'
            }

            if lang_code in variant_map:
                return variant_map[lang_code]
            else:
                lang_code = base_code

        # Validate against googletrans languages
        if lang_code not in LANGUAGES:
            # Try to find closest match
            for code in LANGUAGES:
                if code.startswith(lang_code) or lang_code.startswith(code):
                    return code

            # If still not found, raise error
            raise ValueError(f"Unsupported language code: {lang_code}. Supported: {', '.join(list(LANGUAGES.keys())[:10])}...")

        return lang_code

# ==================== FLASK APPLICATION ====================

# Initialize components
translation_manager = TranslationManager()

# Initialize Flask with absolute static folder path
static_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
app = Flask(__name__, static_folder=static_folder, static_url_path='/static')

# Log static folder info
logger.info(f"Static folder: {app.static_folder}")
logger.info(f"Static folder exists: {os.path.exists(app.static_folder)}")
if os.path.exists(app.static_folder):
    logger.info(f"Static files: {os.listdir(app.static_folder)}")

# Enable CORS
CORS(app, origins=["*"], methods=["GET", "POST", "OPTIONS"])

# ==================== ERROR HANDLERS ====================

def handle_errors(f):
    """Decorator for consistent error handling"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except ValueError as e:
            logger.warning(f"Validation error in {f.__name__}: {e}")
            return jsonify({
                'error': 'Validation error',
                'message': str(e)
            }), 400
        except Exception as e:
            logger.error(f"Unexpected error in {f.__name__}: {e}", exc_info=True)
            return jsonify({
                'error': 'Internal server error',
                'message': str(e)  # Include actual error for debugging
            }), 500
    return decorated_function

# ==================== ROUTES ====================

@app.route('/')
def index():
    """Serve main application"""
    try:
        return send_from_directory(app.static_folder, 'index.html')
    except Exception as e:
        logger.error(f"Static file error: {e}")
        # Return a simple HTML page with links to test the API
        return '''
<!DOCTYPE html>
<html>
<head>
    <title>Real-Time Translator API</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .container { max-width: 800px; margin: 0 auto; }
        .status { background: #e8f5e8; padding: 20px; border-radius: 8px; margin: 20px 0; }
        .error { background: #ffe8e8; padding: 20px; border-radius: 8px; margin: 20px 0; }
        .endpoint { background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }
        code { background: #f0f0f0; padding: 2px 5px; border-radius: 3px; }
        button { background: #007bff; color: white; border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; margin: 5px; }
        button:hover { background: #0056b3; }
        #result { background: #f8f9fa; padding: 15px; border-radius: 5px; margin: 10px 0; white-space: pre-wrap; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🌐 Real-Time Translator API</h1>
        
        <div class="status">
            <h3>✅ API Status: Running</h3>
            <p>The backend API is working correctly. Static files are not available in this deployment.</p>
        </div>
        
        <div class="error">
            <h3>⚠️ Frontend Issue</h3>
            <p>Static folder: <code>''' + str(app.static_folder) + '''</code></p>
            <p>Error: ''' + str(e) + '''</p>
        </div>
        
        <h2>🧪 Test the API</h2>
        
        <div class="endpoint">
            <h3>Health Check</h3>
            <button onclick="testHealth()">Test /health</button>
        </div>
        
        <div class="endpoint">
            <h3>Translation Test</h3>
            <button onclick="testTranslation()">Test Translation</button>
        </div>
        
        <div class="endpoint">
            <h3>Languages List</h3>
            <button onclick="testLanguages()">Get Languages</button>
        </div>
        
        <div id="result"></div>
        
        <h2>📋 API Endpoints</h2>
        <div class="endpoint">
            <strong>POST /translate</strong><br>
            Body: <code>{"text": "Hello", "target_language": "es"}</code>
        </div>
        <div class="endpoint">
            <strong>GET /languages</strong><br>
            Returns list of supported languages
        </div>
        <div class="endpoint">
            <strong>GET /health</strong><br>
            API health status
        </div>
    </div>
    
    <script>
        function showResult(data) {
            document.getElementById('result').textContent = JSON.stringify(data, null, 2);
        }
        
        async function testHealth() {
            try {
                const response = await fetch('/health');
                const data = await response.json();
                showResult(data);
            } catch (error) {
                showResult({error: error.message});
            }
        }
        
        async function testTranslation() {
            try {
                const response = await fetch('/translate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({text: 'Hello world', target_language: 'es'})
                });
                const data = await response.json();
                showResult(data);
            } catch (error) {
                showResult({error: error.message});
            }
        }
        
        async function testLanguages() {
            try {
                const response = await fetch('/languages');
                const data = await response.json();
                showResult(data);
            } catch (error) {
                showResult({error: error.message});
            }
        }
    </script>
</body>
</html>
        '''

@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    try:
        return send_from_directory(app.static_folder, filename)
    except Exception as e:
        logger.error(f"Static file not found: {filename} - {e}")
        # If it's a CSS or JS file, try to serve inline versions
        if filename == 'style.css':
            return get_inline_css(), 200, {'Content-Type': 'text/css'}
        elif filename == 'script.js':
            return get_inline_js(), 200, {'Content-Type': 'application/javascript'}
        else:
            return jsonify({
                'error': f'File not found: {filename}',
                'static_folder': app.static_folder,
                'available_files': os.listdir(app.static_folder) if os.path.exists(app.static_folder) else []
            }), 404

@app.route('/app')
def full_app():
    """Serve full application with inline CSS and JS"""
    return get_inline_html()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'Real-Time Translator API is running',
        'version': '2.0',
        'timestamp': datetime.utcnow().isoformat(),
        'static_folder': app.static_folder,
        'static_files': os.listdir(app.static_folder) if os.path.exists(app.static_folder) else 'Not found'
    }), 200

@app.route('/translate', methods=['POST', 'OPTIONS'])
@handle_errors
def translate_text():
    """Translate text endpoint"""

    # Handle OPTIONS request for CORS
    if request.method == 'OPTIONS':
        return '', 204

    if not request.is_json:
        return jsonify({
            'error': 'Invalid request',
            'message': 'Request must be JSON'
        }), 400

    data = request.get_json()

    # Validate required fields
    if not data or 'text' not in data or 'target_language' not in data:
        return jsonify({
            'error': 'Missing required fields',
            'message': 'Both text and target_language are required'
        }), 400

    # Extract parameters
    text = data['text']
    target_lang = data['target_language']
    source_lang = data.get('source_language', 'auto')

    logger.info(f"Translation request: '{text[:50]}...' from {source_lang} to {target_lang}")

    try:
        # Check if long text
        if len(text) > Config.MAX_CHUNK_SIZE:
            result = translation_manager.translate_long(text, target_lang, source_lang)
        else:
            result = translation_manager.translate(text, target_lang, source_lang)

        return jsonify(result), 200

    except Exception as e:
        logger.error(f"Translation error: {e}")
        return jsonify({
            'error': 'Translation failed',
            'message': str(e)
        }), 500

@app.route('/translate-long', methods=['POST', 'OPTIONS'])
@handle_errors
def translate_long_text():
    """Translate long text endpoint"""

    if request.method == 'OPTIONS':
        return '', 204

    if not request.is_json:
        return jsonify({
            'error': 'Invalid request',
            'message': 'Request must be JSON'
        }), 400

    data = request.get_json()

    if not data or 'text' not in data or 'target_language' not in data:
        return jsonify({
            'error': 'Missing required fields',
            'message': 'Both text and target_language are required'
        }), 400

    text = data['text']
    target_lang = data['target_language']
    source_lang = data.get('source_language', 'auto')

    logger.info(f"Long text translation: {len(text)} chars -> {target_lang}")

    result = translation_manager.translate_long(text, target_lang, source_lang)

    if result['success_rate'] >= 0.8:
        return jsonify(result), 200
    elif result['success_rate'] >= 0.5:
        return jsonify(result), 206
    else:
        return jsonify({
            **result,
            'error': 'Translation mostly failed',
            'message': 'Most chunks failed to translate'
        }), 503

@app.route('/languages', methods=['GET'])
@handle_errors
def get_supported_languages():
    """Get supported languages endpoint"""

    # Core languages with proper display names
    languages = {
        'en': 'English',
        'es': 'Spanish',
        'fr': 'French',
        'de': 'German',
        'it': 'Italian',
        'pt': 'Portuguese',
        'ru': 'Russian',
        'ja': 'Japanese',
        'ko': 'Korean',
        'zh-cn': 'Chinese (Simplified)',
        'zh-tw': 'Chinese (Traditional)',
        'ar': 'Arabic',
        'hi': 'Hindi',
        'nl': 'Dutch',
        'sv': 'Swedish',
        'no': 'Norwegian',
        'da': 'Danish',
        'fi': 'Finnish',
        'pl': 'Polish',
        'tr': 'Turkish',
        'th': 'Thai',
        'vi': 'Vietnamese',
        'id': 'Indonesian',
        'ms': 'Malay',
        'fa': 'Persian',
        'he': 'Hebrew',
        'ur': 'Urdu',
        'bn': 'Bengali',
        'ta': 'Tamil',
        'te': 'Telugu',
        'mr': 'Marathi',
        'gu': 'Gujarati',
        'pa': 'Punjabi'
    }

    logger.info(f"Languages requested, returning {len(languages)} languages")

    return jsonify({
        'languages': languages,
        'count': len(languages),
        'default': 'en'
    }), 200

@app.route('/detect', methods=['POST'])
@handle_errors
def detect_language():
    """Detect language of text"""

    if not request.is_json:
        return jsonify({
            'error': 'Invalid request',
            'message': 'Request must be JSON'
        }), 400

    data = request.get_json()

    if not data or 'text' not in data:
        return jsonify({
            'error': 'Missing required field',
            'message': 'Text is required'
        }), 400

    text = translation_manager._validate_text(data['text'])

    try:
        result = translation_manager.translator.detect(text)

        return jsonify({
            'detected_language': result.lang,
            'confidence': getattr(result, 'confidence', 0.95),
            'text': text[:100] + '...' if len(text) > 100 else text
        }), 200

    except Exception as e:
        logger.error(f"Language detection failed: {e}")
        return jsonify({
            'error': 'Detection failed',
            'message': 'Could not detect language'
        }), 500

@app.route('/ocr', methods=['POST', 'OPTIONS'])
@handle_errors
def ocr_image():
    """Extract text from image using Web OCR API"""

    if request.method == 'OPTIONS':
        return '', 204

    if not request.is_json:
        return jsonify({
            'error': 'Invalid request',
            'message': 'Request must be JSON with base64 image'
        }), 400

    data = request.get_json()

    if not data or 'image' not in data:
        return jsonify({
            'error': 'Missing image data',
            'message': 'base64 image data required'
        }), 400

    try:
        # Use OCR.space free API as fallback
        import requests

        # Prepare image for OCR.space API
        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        # Try multiple OCR approaches for better accuracy
        extracted_text = ''
        
        # Method 1: OCR.space with enhanced settings
        ocr_url = 'https://api.ocr.space/parse/image'
        payload = {
            'base64Image': f'data:image/jpeg;base64,{image_data}',
            'apikey': 'helloworld',
            'language': 'eng',
            'isOverlayRequired': False,
            'OCREngine': 2,  # Use better engine
            'scale': True,
            'isTable': False,
            'detectOrientation': True
        }

        response = requests.post(ocr_url, data=payload, timeout=30)
        result = response.json()

        if result.get('IsErroredOnProcessing'):
            raise Exception(result.get('ErrorMessage', 'OCR processing failed'))

        # Extract and clean text
        extracted_text = ''
        if result.get('ParsedResults'):
            raw_text = result['ParsedResults'][0].get('ParsedText', '').strip()
            # Clean OCR noise aggressively
            import re
            # Remove UI elements and noise
            cleaned = re.sub(r'\d+\s*[A-Z]\s*=+', '', raw_text)  # Remove "26 B ==="
            cleaned = re.sub(r'Background\s+\w+\s+\w+', '', cleaned, flags=re.IGNORECASE)  # Remove "Background li abri"
            cleaned = re.sub(r'Search\s+\w+\s+\w+\d*', '', cleaned, flags=re.IGNORECASE)  # Remove "Search FIO F12"
            cleaned = re.sub(r'[=]{2,}', '', cleaned)  # Remove === patterns
            cleaned = re.sub(r'\b[A-Z]\d+\b', '', cleaned)  # Remove F12, B26 etc
            cleaned = re.sub(r'\ba\s+Search\b', '', cleaned, flags=re.IGNORECASE)  # Remove "a Search"
            cleaned = re.sub(r'\s+', ' ', cleaned)  # Multiple spaces to single
            extracted_text = cleaned.strip()

        if not extracted_text:
            return jsonify({
                'extracted_text': '',
                'detected_language': 'unknown',
                'message': 'No text found in image'
            }), 200

        # Detect language
        detected_lang = 'en'  # default
        try:
            detection = translation_manager.translator.detect(extracted_text)
            detected_lang = detection.lang
        except:
            pass

        # Translate if target language specified
        translation = None
        if 'target_language' in data and data['target_language'] != detected_lang:
            try:
                translation = translation_manager.translate(
                    extracted_text,
                    data['target_language'],
                    detected_lang
                )
            except Exception as e:
                logger.error(f"OCR translation failed: {e}")

        return jsonify({
            'extracted_text': extracted_text,
            'detected_language': detected_lang,
            'translation': translation
        }), 200

    except Exception as e:
        logger.error(f"OCR processing failed: {e}")
        return jsonify({
            'error': 'OCR failed',
            'message': str(e)
        }), 500

# ==================== ERROR HANDLERS ====================

@app.errorhandler(400)
def bad_request(error):
    logger.warning(f"Bad request: {error}")
    return jsonify({
        'error': 'Bad request',
        'message': 'Invalid request format or parameters'
    }), 400

@app.errorhandler(404)
def not_found(error):
    logger.warning(f"Endpoint not found: {request.url}")
    return jsonify({
        'error': 'Endpoint not found',
        'message': 'The requested endpoint does not exist'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {error}")
    return jsonify({
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500

# ==================== INLINE CONTENT FUNCTIONS ====================

def get_inline_css():
    """Return inline CSS when static files aren't available"""
    return '''
/* Real-Time Translator Styles */
* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    min-height: 100vh;
    color: #333;
}

.container {
    max-width: 1200px;
    margin: 0 auto;
    padding: 20px;
}

header {
    text-align: center;
    margin-bottom: 30px;
    color: white;
}

header h1 {
    font-size: 2.5rem;
    margin-bottom: 10px;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
}

header p {
    font-size: 1.1rem;
    opacity: 0.9;
}

.mode-selector {
    display: flex;
    justify-content: center;
    gap: 10px;
    margin-bottom: 30px;
    flex-wrap: wrap;
}

.mode-btn {
    padding: 12px 24px;
    border: none;
    border-radius: 25px;
    background: rgba(255,255,255,0.2);
    color: white;
    cursor: pointer;
    transition: all 0.3s ease;
    font-size: 1rem;
    backdrop-filter: blur(10px);
}

.mode-btn:hover {
    background: rgba(255,255,255,0.3);
    transform: translateY(-2px);
}

.mode-btn.active {
    background: rgba(255,255,255,0.9);
    color: #333;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

.language-selector {
    background: rgba(255,255,255,0.95);
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 30px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.1);
}

.language-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 20px;
    flex-wrap: wrap;
}

.language-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
}

.language-item label {
    font-weight: 600;
    color: #555;
}

.language-item select {
    padding: 10px 15px;
    border: 2px solid #ddd;
    border-radius: 8px;
    font-size: 1rem;
    min-width: 150px;
    background: white;
}

.swap-btn {
    background: #4CAF50;
    color: white;
    border: none;
    border-radius: 50%;
    width: 50px;
    height: 50px;
    font-size: 1.5rem;
    cursor: pointer;
    transition: all 0.3s ease;
}

.swap-btn:hover {
    background: #45a049;
    transform: rotate(180deg);
}

.mode-interface {
    background: rgba(255,255,255,0.95);
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    backdrop-filter: blur(10px);
}

.hidden {
    display: none;
}

.controls {
    display: flex;
    justify-content: center;
    gap: 15px;
    margin-bottom: 20px;
    flex-wrap: wrap;
}

.control-btn {
    padding: 12px 24px;
    border: none;
    border-radius: 8px;
    font-size: 1rem;
    cursor: pointer;
    transition: all 0.3s ease;
    min-width: 120px;
}

.control-btn:not(:disabled) {
    background: #007bff;
    color: white;
}

.control-btn:not(:disabled):hover {
    background: #0056b3;
    transform: translateY(-2px);
}

.control-btn:disabled {
    background: #ccc;
    color: #666;
    cursor: not-allowed;
}

.status {
    text-align: center;
    padding: 15px;
    margin-bottom: 20px;
    border-radius: 8px;
    font-weight: 600;
    background: #e3f2fd;
    color: #1976d2;
}

.text-display {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-top: 20px;
}

@media (max-width: 768px) {
    .text-display {
        grid-template-columns: 1fr;
    }
}

.original-text, .translated-text {
    background: #f8f9fa;
    padding: 20px;
    border-radius: 8px;
    border-left: 4px solid #007bff;
}

.original-text h3, .translated-text h3 {
    margin-bottom: 10px;
    color: #333;
}

.original-text p, .translated-text p {
    font-size: 1.1rem;
    line-height: 1.5;
    min-height: 60px;
}

.camera-container {
    position: relative;
    max-width: 640px;
    margin: 0 auto;
    border-radius: 8px;
    overflow: hidden;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

#videoElement, #ocrVideoElement {
    width: 100%;
    height: auto;
    display: block;
}

#detectionCanvas {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
}

.detection-results, .ocr-results {
    margin-top: 20px;
    padding: 20px;
    background: #f8f9fa;
    border-radius: 8px;
}

.detection-results h3, .ocr-results h3 {
    margin-bottom: 15px;
    color: #333;
}

#detectedObjects, #ocrOutput {
    font-size: 1.1rem;
    line-height: 1.6;
    min-height: 60px;
}

.text-input-container {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 30px;
}

@media (max-width: 768px) {
    .text-input-container {
        grid-template-columns: 1fr;
    }
}

.input-section, .output-section {
    background: #f8f9fa;
    padding: 20px;
    border-radius: 8px;
}

.input-section h3, .output-section h3 {
    margin-bottom: 15px;
    color: #333;
}

#textInput {
    width: 100%;
    padding: 15px;
    border: 2px solid #ddd;
    border-radius: 8px;
    font-size: 1rem;
    font-family: inherit;
    resize: vertical;
    margin-bottom: 15px;
}

.text-controls {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.translation-output {
    background: white;
    padding: 15px;
    border-radius: 8px;
    border: 2px solid #e9ecef;
    min-height: 120px;
    font-size: 1.1rem;
    line-height: 1.5;
}

.error-message {
    background: #f8d7da;
    color: #721c24;
    padding: 15px;
    border-radius: 8px;
    margin: 20px 0;
    border: 1px solid #f5c6cb;
}

.performance-stats {
    background: rgba(255,255,255,0.1);
    color: white;
    padding: 10px;
    border-radius: 8px;
    margin-top: 20px;
    font-size: 0.9rem;
    text-align: center;
}

/* Loading animations */
.loading {
    position: relative;
    overflow: hidden;
}

.loading::after {
    content: '';
    position: absolute;
    top: 0;
    left: -100%;
    width: 100%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.4), transparent);
    animation: loading 1.5s infinite;
}

@keyframes loading {
    0% { left: -100%; }
    100% { left: 100%; }
}
    '''

def get_inline_js():
    """Return inline JavaScript when static files aren't available"""
    return '''
// Real-Time Translator JavaScript
class RealTimeTranslator {
    constructor() {
        this.currentMode = 'voice';
        this.isListening = false;
        this.recognition = null;
        this.synthesis = window.speechSynthesis;
        this.camera = null;
        this.model = null;
        this.detectionInterval = null;
        this.ocrCamera = null;
        
        this.init();
    }
    
    init() {
        this.setupEventListeners();
        this.setupSpeechRecognition();
        this.loadObjectDetectionModel();
        this.updateStatus('Ready');
    }
    
    setupEventListeners() {
        // Mode switching
        document.getElementById('voiceMode').addEventListener('click', () => this.switchMode('voice'));
        document.getElementById('textMode').addEventListener('click', () => this.switchMode('text'));
        document.getElementById('cameraMode').addEventListener('click', () => this.switchMode('camera'));
        document.getElementById('ocrMode').addEventListener('click', () => this.switchMode('ocr'));
        
        // Voice controls
        document.getElementById('startListening').addEventListener('click', () => this.startListening());
        document.getElementById('stopListening').addEventListener('click', () => this.stopListening());
        
        // Text controls
        document.getElementById('translateText').addEventListener('click', () => this.translateText());
        document.getElementById('clearText').addEventListener('click', () => this.clearText());
        
        // Camera controls
        document.getElementById('startCamera').addEventListener('click', () => this.startCamera());
        document.getElementById('stopCamera').addEventListener('click', () => this.stopCamera());
        
        // OCR controls
        document.getElementById('startOcrCamera').addEventListener('click', () => this.startOcrCamera());
        document.getElementById('captureOcrPhoto').addEventListener('click', () => this.captureOcrPhoto());
        document.getElementById('stopOcrCamera').addEventListener('click', () => this.stopOcrCamera());
        
        // Language swap
        document.getElementById('swapLanguages').addEventListener('click', () => this.swapLanguages());
    }
    
    switchMode(mode) {
        // Stop current activities
        this.stopListening();
        this.stopCamera();
        this.stopOcrCamera();
        
        // Update UI
        document.querySelectorAll('.mode-btn').forEach(btn => btn.classList.remove('active'));
        document.querySelectorAll('.mode-interface').forEach(interface => interface.classList.add('hidden'));
        
        document.getElementById(mode + 'Mode').classList.add('active');
        document.getElementById(mode + 'Interface').classList.remove('hidden');
        
        this.currentMode = mode;
        this.updateStatus('Ready');
    }
    
    setupSpeechRecognition() {
        if ('webkitSpeechRecognition' in window) {
            this.recognition = new webkitSpeechRecognition();
            this.recognition.continuous = true;
            this.recognition.interimResults = true;
            
            this.recognition.onresult = (event) => {
                let finalTranscript = '';
                for (let i = event.resultIndex; i < event.results.length; i++) {
                    if (event.results[i].isFinal) {
                        finalTranscript += event.results[i][0].transcript;
                    }
                }
                
                if (finalTranscript) {
                    document.getElementById('originalText').textContent = finalTranscript;
                    this.translateAndSpeak(finalTranscript);
                }
            };
            
            this.recognition.onerror = (event) => {
                this.showError('Speech recognition error: ' + event.error);
                this.stopListening();
            };
        } else {
            this.showError('Speech recognition not supported in this browser');
        }
    }
    
    startListening() {
        if (this.recognition && !this.isListening) {
            this.recognition.start();
            this.isListening = true;
            document.getElementById('startListening').disabled = true;
            document.getElementById('stopListening').disabled = false;
            this.updateStatus('Listening...');
        }
    }
    
    stopListening() {
        if (this.recognition && this.isListening) {
            this.recognition.stop();
            this.isListening = false;
            document.getElementById('startListening').disabled = false;
            document.getElementById('stopListening').disabled = true;
            this.updateStatus('Ready');
        }
    }
    
    async translateText() {
        const text = document.getElementById('textInput').value.trim();
        if (!text) return;
        
        const targetLang = document.getElementById('targetLanguage').value;
        
        try {
            const response = await fetch('/translate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, target_language: targetLang })
            });
            
            const result = await response.json();
            document.getElementById('textTranslationOutput').textContent = result.translated_text || result.error;
        } catch (error) {
            this.showError('Translation failed: ' + error.message);
        }
    }
    
    clearText() {
        document.getElementById('textInput').value = '';
        document.getElementById('textTranslationOutput').textContent = 'Translation will appear here...';
    }
    
    async translateAndSpeak(text) {
        const targetLang = document.getElementById('targetLanguage').value;
        
        try {
            const response = await fetch('/translate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, target_language: targetLang })
            });
            
            const result = await response.json();
            const translatedText = result.translated_text;
            
            document.getElementById('translatedText').textContent = translatedText;
            
            // Speak the translation
            if (this.synthesis) {
                const utterance = new SpeechSynthesisUtterance(translatedText);
                utterance.lang = targetLang;
                this.synthesis.speak(utterance);
            }
        } catch (error) {
            this.showError('Translation failed: ' + error.message);
        }
    }
    
    async startCamera() {
        try {
            this.camera = await navigator.mediaDevices.getUserMedia({ video: true });
            const video = document.getElementById('videoElement');
            video.srcObject = this.camera;
            
            document.getElementById('startCamera').disabled = true;
            document.getElementById('stopCamera').disabled = false;
            
            this.updateStatus('Camera active - Loading model...');
            
            // Start object detection when model is loaded
            if (this.model) {
                this.startObjectDetection();
            }
        } catch (error) {
            this.showError('Camera access failed: ' + error.message);
        }
    }
    
    stopCamera() {
        if (this.camera) {
            this.camera.getTracks().forEach(track => track.stop());
            this.camera = null;
        }
        
        if (this.detectionInterval) {
            clearInterval(this.detectionInterval);
            this.detectionInterval = null;
        }
        
        document.getElementById('startCamera').disabled = false;
        document.getElementById('stopCamera').disabled = true;
        this.updateStatus('Camera stopped');
    }
    
    async loadObjectDetectionModel() {
        try {
            if (typeof cocoSsd !== 'undefined') {
                this.model = await cocoSsd.load();
                console.log('Object detection model loaded');
            }
        } catch (error) {
            console.error('Failed to load object detection model:', error);
        }
    }
    
    startObjectDetection() {
        if (!this.model || !this.camera) return;
        
        this.updateStatus('Camera active - Detecting objects...');
        
        this.detectionInterval = setInterval(async () => {
            const video = document.getElementById('videoElement');
            const canvas = document.getElementById('detectionCanvas');
            const ctx = canvas.getContext('2d');
            
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            
            try {
                const predictions = await this.model.detect(video);
                
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                
                let detectedObjects = [];
                
                predictions.forEach(prediction => {
                    const [x, y, width, height] = prediction.bbox;
                    
                    // Draw bounding box
                    ctx.strokeStyle = '#00ff00';
                    ctx.lineWidth = 2;
                    ctx.strokeRect(x, y, width, height);
                    
                    // Draw label
                    ctx.fillStyle = '#00ff00';
                    ctx.font = '16px Arial';
                    ctx.fillText(prediction.class, x, y - 5);
                    
                    detectedObjects.push(prediction.class);
                });
                
                if (detectedObjects.length > 0) {
                    this.translateObjects(detectedObjects);
                }
            } catch (error) {
                console.error('Object detection error:', error);
            }
        }, 1000);
    }
    
    async translateObjects(objects) {
        const targetLang = document.getElementById('targetLanguage').value;
        const objectText = objects.join(', ');
        
        try {
            const response = await fetch('/translate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: objectText, target_language: targetLang })
            });
            
            const result = await response.json();
            document.getElementById('detectedObjects').innerHTML = 
                `<strong>English:</strong> ${objectText}<br><strong>Translation:</strong> ${result.translated_text}`;
        } catch (error) {
            document.getElementById('detectedObjects').textContent = objectText;
        }
    }
    
    async startOcrCamera() {
        try {
            this.ocrCamera = await navigator.mediaDevices.getUserMedia({ video: true });
            const video = document.getElementById('ocrVideoElement');
            video.srcObject = this.ocrCamera;
            
            document.getElementById('startOcrCamera').disabled = true;
            document.getElementById('captureOcrPhoto').disabled = false;
            document.getElementById('stopOcrCamera').disabled = false;
            
            this.updateStatus('OCR camera active - Ready to capture');
        } catch (error) {
            this.showError('Camera access failed: ' + error.message);
        }
    }
    
    stopOcrCamera() {
        if (this.ocrCamera) {
            this.ocrCamera.getTracks().forEach(track => track.stop());
            this.ocrCamera = null;
        }
        
        document.getElementById('startOcrCamera').disabled = false;
        document.getElementById('captureOcrPhoto').disabled = true;
        document.getElementById('stopOcrCamera').disabled = true;
        this.updateStatus('OCR camera stopped');
    }
    
    async captureOcrPhoto() {
        const video = document.getElementById('ocrVideoElement');
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        
        const ctx = canvas.getContext('2d');
        ctx.drawImage(video, 0, 0);
        
        const imageData = canvas.toDataURL('image/jpeg', 0.8);
        
        try {
            const targetLang = document.getElementById('targetLanguage').value;
            const response = await fetch('/ocr', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: imageData, target_language: targetLang })
            });
            
            const result = await response.json();
            
            let output = '';
            if (result.extracted_text) {
                output += `<strong>Extracted Text:</strong><br>${result.extracted_text}<br><br>`;
                
                if (result.translation) {
                    output += `<strong>Translation:</strong><br>${result.translation.translated_text}`;
                }
            } else {
                output = 'No text found in image';
            }
            
            document.getElementById('ocrOutput').innerHTML = output;
        } catch (error) {
            this.showError('OCR failed: ' + error.message);
        }
    }
    
    swapLanguages() {
        const source = document.getElementById('sourceLanguage');
        const target = document.getElementById('targetLanguage');
        
        if (source.value !== 'auto') {
            const temp = source.value;
            source.value = target.value;
            target.value = temp;
        }
    }
    
    updateStatus(message) {
        const statusElements = document.querySelectorAll('.status');
        statusElements.forEach(el => el.textContent = message);
    }
    
    showError(message) {
        const errorEl = document.getElementById('errorMessage');
        errorEl.textContent = message;
        errorEl.classList.remove('hidden');
        
        setTimeout(() => {
            errorEl.classList.add('hidden');
        }, 5000);
    }
}

// Initialize the application
document.addEventListener('DOMContentLoaded', () => {
    new RealTimeTranslator();
});
    '''

def get_inline_html():
    """Return full HTML with inline CSS and JS"""
    css = get_inline_css()
    js = get_inline_js()
    
    return f'''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Real-Time Translator</title>
    <style>{css}</style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Real-Time Translator</h1>
            <p>Translate speech, text and objects in real-time</p>
        </header>

        <main>
            <!-- Mode Toggle -->
            <div class="mode-selector">
                <button id="voiceMode" class="mode-btn active">Voice Mode</button>
                <button id="textMode" class="mode-btn">Text Mode</button>
                <button id="cameraMode" class="mode-btn">Camera Mode</button>
                <button id="ocrMode" class="mode-btn">📷 OCR Photo</button>
            </div>

            <!-- Language Selection with Swap -->
            <div class="language-selector">
                <div class="language-row">
                    <div class="language-item">
                        <label for="sourceLanguage">From:</label>
                        <select id="sourceLanguage">
                            <option value="auto">Auto Detect</option>
                            <option value="en">English</option>
                            <option value="es">Spanish</option>
                            <option value="fr">French</option>
                            <option value="de">German</option>
                            <option value="it">Italian</option>
                            <option value="pt">Portuguese</option>
                            <option value="ru">Russian</option>
                            <option value="ja">Japanese</option>
                            <option value="ko">Korean</option>
                            <option value="zh">Chinese</option>
                            <option value="ar">Arabic</option>
                            <option value="hi">Hindi</option>
                        </select>
                    </div>

                    <button id="swapLanguages" class="swap-btn" title="Swap Languages">⇄</button>

                    <div class="language-item">
                        <label for="targetLanguage">To:</label>
                        <select id="targetLanguage">
                            <option value="es">Spanish</option>
                            <option value="en">English</option>
                            <option value="fr">French</option>
                            <option value="de">German</option>
                            <option value="it">Italian</option>
                            <option value="pt">Portuguese</option>
                            <option value="ru">Russian</option>
                            <option value="ja">Japanese</option>
                            <option value="ko">Korean</option>
                            <option value="zh">Chinese</option>
                            <option value="ar">Arabic</option>
                            <option value="hi">Hindi</option>
                        </select>
                    </div>
                </div>
            </div>

            <!-- Voice Mode Interface -->
            <div id="voiceInterface" class="mode-interface">
                <div class="controls">
                    <button id="startListening" class="control-btn">Start Listening</button>
                    <button id="stopListening" class="control-btn" disabled>Stop Listening</button>
                </div>
                <div class="status" id="voiceStatus">Ready to listen</div>
                <div class="text-display">
                    <div class="original-text">
                        <h3>Original Text:</h3>
                        <p id="originalText">Speak something...</p>
                    </div>
                    <div class="translated-text">
                        <h3>Translation:</h3>
                        <p id="translatedText">Translation will appear here...</p>
                    </div>
                </div>
            </div>

            <!-- Text Mode Interface -->
            <div id="textInterface" class="mode-interface hidden">
                <div class="text-input-container">
                    <div class="input-section">
                        <h3>Enter Text to Translate:</h3>
                        <textarea
                            id="textInput"
                            placeholder="Type or paste text here..."
                            rows="5"
                        ></textarea>
                        <div class="text-controls">
                            <button id="translateText" class="control-btn">Translate</button>
                            <button id="clearText" class="control-btn">Clear</button>
                        </div>
                    </div>
                    <div class="output-section">
                        <h3>Translation:</h3>
                        <div id="textTranslationOutput" class="translation-output">
                            Translation will appear here...
                        </div>
                    </div>
                </div>
            </div>

            <!-- Camera Mode Interface -->
            <div id="cameraInterface" class="mode-interface hidden">
                <div class="controls">
                    <button id="startCamera" class="control-btn">Start Camera</button>
                    <button id="stopCamera" class="control-btn" disabled>Stop Camera</button>
                </div>
                <div class="status" id="cameraStatus">Ready to start camera</div>
                <div class="camera-container">
                    <video id="videoElement" autoplay muted playsinline></video>
                    <canvas id="detectionCanvas"></canvas>
                </div>
                <div class="detection-results">
                    <h3>Detected Objects:</h3>
                    <div id="detectedObjects">Point camera at objects to detect them...</div>
                </div>
            </div>

            <!-- OCR Mode Interface -->
            <div id="ocrInterface" class="mode-interface hidden">
                <div class="controls">
                    <button id="startOcrCamera" class="control-btn">Start Camera</button>
                    <button id="captureOcrPhoto" class="control-btn" disabled>📷 Capture Photo</button>
                    <button id="stopOcrCamera" class="control-btn" disabled>Stop Camera</button>
                </div>
                <div class="status" id="ocrStatus">Ready to start camera for OCR</div>
                <div class="camera-container">
                    <video id="ocrVideoElement" autoplay muted playsinline></video>
                </div>
                <div class="ocr-results">
                    <h3>OCR Results:</h3>
                    <div id="ocrOutput">Take a photo to extract text...</div>
                </div>
            </div>

            <!-- Error Messages -->
            <div id="errorMessage" class="error-message hidden"></div>
        </main>
    </div>

    <!-- TensorFlow.js and COCO-SSD Model -->
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.10.0/dist/tf.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.2/dist/coco-ssd.min.js"></script>

    <script>{js}</script>
</body>
</html>
    '''

if __name__ == '__main__':
    logger.info("="*50)
    logger.info("Real-Time Translator API v2.0 - Starting...")
    logger.info("="*50)

    try:
        test_result = translation_manager.translator.translate("Hello", dest='es')
        logger.info(f"✅ Translation service working: Hello -> {test_result.text}")
    except Exception as e:
        logger.error(f"❌ Translation service test failed: {e}")
        logger.warning("Server will start but translations may not work")

    logger.info("Configuration:")
    logger.info(f"  - Host: 0.0.0.0")
    logger.info(f"  - Port: {os.environ.get('PORT', 5000)}")
    logger.info(f"  - Debug: {Config.DEBUG}")
    logger.info(f"  - CORS: Enabled for all origins")
    logger.info("="*50)

    # Run application
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=Config.DEBUG,
        threaded=True
    )
