from flask import Flask, request, render_template, url_for
from ultralytics import YOLO
import os
from util import convert_dicom_to_png

app = Flask(__name__)

# Tải mô hình YOLO
model = YOLO('./yolov8/bestY8m.pt')  # Thay đổi đường dẫn tới file best.pt của bạn

# Thư mục lưu trữ hình ảnh tải lên
UPLOAD_FOLDER = 'static/uploads/'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'dicom' not in request.files and 'png' not in request.files:
        return "No file uploaded.", 400
    
    file = request.files['dicom'] if 'dicom' in request.files else request.files['png']
    if file.filename == '':
        return "No file selected.", 400
    
    # Kiểm tra phần mở rộng tệp để xử lý cho đúng
    if file.filename.lower().endswith(('.dicom', '.dcm')):
        # Lưu file DICOM tải lên
        dicom_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(dicom_path)

        try:
            # Chuyển đổi DICOM sang PNG
            output_dir = UPLOAD_FOLDER  # Thư mục lưu ảnh PNG
            png_filepath = convert_dicom_to_png(file.filename, output_dir)
        except Exception as e:
            return f"Error converting DICOM to PNG: {str(e)}", 500

    elif file.filename.lower().endswith('.png'):
        # Lưu tệp PNG tải lên
        png_filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(png_filepath)

    else:
        return "Invalid file type. Please upload a DICOM or PNG file.", 400

    try:
        # Phát hiện đối tượng bằng YOLOv8 với ngưỡng tự tin (confidence threshold)
        results = model.predict(png_filepath, conf=0.7)

        # Vẽ box và lưu kết quả
        result_filepath = os.path.join(UPLOAD_FOLDER, 'result_' + os.path.basename(png_filepath))
        results[0].save(result_filepath)

        # Tạo URL cho file kết quả
        result_url = url_for('static', filename='uploads/result_' + os.path.basename(png_filepath))
        return render_template('index.html', result=result_url)

    except Exception as e:
        return f"An error occurred: {str(e)}", 500

if __name__ == '__main__':
    app.run(debug=True)