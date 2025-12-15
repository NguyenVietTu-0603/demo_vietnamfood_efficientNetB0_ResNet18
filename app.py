# app.py
import os
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from model_utils import load_both_models, predict_with_both_models

app = Flask(__name__)

# Cấu hình upload
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load cả 2 models một lần duy nhất khi khởi động server
print("🔄 Loading both models...")
resnet_model, mobilenet_model = load_both_models()
print("✅ Both models loaded successfully!")

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Kiểm tra file upload
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
            
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Dự đoán với cả 2 models
            results = predict_with_both_models(resnet_model, mobilenet_model, filepath)
            
            if results:
                # Chuyển hướng sang trang kết quả
                return render_template('result.html', 
                                       image_url=filepath, 
                                       food=results['best']['info'],
                                       confidence=round(results['best']['confidence']*100, 2),
                                       resnet_food=results['resnet']['info']['name'],
                                       resnet_confidence=round(results['resnet']['confidence']*100, 2),
                                       mobilenet_food=results['mobilenet']['info']['name'],
                                       mobilenet_confidence=round(results['mobilenet']['confidence']*100, 2))
            else:
                return redirect(request.url)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)