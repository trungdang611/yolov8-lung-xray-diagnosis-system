from PIL import Image
import pydicom
import os
import numpy as np
from pydicom.pixel_data_handlers.util import apply_voi_lut

def read_xray(path, voi_lut=True, fix_monochrome=True):
    dicom = pydicom.dcmread(path)  # Đọc file DICOM
    
    # Áp dụng VOI LUT nếu có
    if voi_lut:
        data = apply_voi_lut(dicom.pixel_array, dicom)
    else:
        data = dicom.pixel_array
    
    # Xử lý hình ảnh monochrome
    if fix_monochrome and dicom.PhotometricInterpretation == "MONOCHROME1":
        data = np.amax(data) - data
    
    # Chuẩn hóa dữ liệu hình ảnh
    data = data - np.min(data)
    data = data / np.max(data)
    data = (data * 255).astype(np.uint8)
    
    return data

def convert_dicom_to_png(dicom_file, output_dir):
    # Kiểm tra và tạo thư mục nếu chưa có
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    dicom_path = os.path.join('static/uploads', dicom_file)  # Tạo đường dẫn đến file DICOM

    # Đọc file DICOM
    image = read_xray(dicom_path, voi_lut=True, fix_monochrome=True)

    # Chuyển đổi mảng NumPy thành ảnh PIL
    image = Image.fromarray(image)

    # Lưu ảnh dưới dạng PNG
    png_filename = os.path.splitext(dicom_file)[0] + '.png'  # Đổi đuôi thành .png
    png_path = os.path.join(output_dir, png_filename)  # Tạo đường dẫn file PNG
    image.save(png_path)

    return png_path  # Trả về đường dẫn file PNG đã lưu