import cv2
import os
import time
from pyzbar.pyzbar import decode
import re
from datetime import datetime

BASE_DIR = "qr_scanner_data"
SAVE_DIR = "qr_detecting_data"
CAPTURES_DIR = os.path.join(BASE_DIR, "captures")
USERS_DIR = os.path.join(SAVE_DIR, "captures")
CAMERA_INDEX = 0   

DATA_HEADER = "Dữ liệu mã QR:\n"
COOLDOWN_SECONDS = 3

def load_existing_data():
    
    print("Đang tải dữ liệu mã QR đã lưu...")
    existing_codes = set()
    
    if not os.path.exists(CAPTURES_DIR):
        print(f"Thư mục '{CAPTURES_DIR}' không tồn tại.")
        return existing_codes

    for root, dirs, files in os.walk(CAPTURES_DIR):
        for file in files:
            if file.endswith('_data.txt'):
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                        if DATA_HEADER in content:
                            data_index = content.find(DATA_HEADER) + len(DATA_HEADER)
                            qr_data = content[data_index:].strip()
                            if qr_data:
                                existing_codes.add(qr_data)
                except Exception as e:
                    print(f"Lỗi khi đọc file {filepath}: {e}")

    print(f"Đã tải xong. Tổng cộng {len(existing_codes)} mã QR DUY NHẤT đã được tìm thấy.")
    return existing_codes

def save_detecting_capture(frame, qr_data):
    try:
        timestamp = int(time.time())
        safe_data = qr_data.strip()
        folder_name = safe_data 
        
        if not folder_name:
            folder_name = "general_text_capture"

        target_dir = os.path.join(USERS_DIR, folder_name)
        os.makedirs(target_dir, exist_ok=True)

        base_name = str(timestamp)
        image_filepath = os.path.join(target_dir, f"{base_name}_detecting_capture.jpg")
        data_filepath = os.path.join(target_dir, f"{base_name}_detecting_data.txt")

        cv2.imwrite(image_filepath, frame)
        with open(data_filepath, 'w', encoding='utf-8') as f:
            f.write(f"Thoi gian phat hien trung lap: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Du lieu ma QR (Trung lap): \n{qr_data}\n")

            print(f" Da luu du lieu trung lap tai: {image_filepath}")
            return True
    except Exception as e:
        print(f"Khong the luu file trung lap")
        return False
        
def main():
    existing_codes = load_existing_data()
    
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print(f"Không thể mở camera ở chỉ mục {CAMERA_INDEX}.")
        cap.release()
        cap = cv2.VideoCapture(1)
        
        if not cap.isOpened():
            print("Không thể tìm thấy hoặc mở camera.")
            return
        else:
            print("Đã mở camera thành công.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    last_scan_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không thể lấy được khung hình.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        decoded_objects = decode(thresh)
        
        status_text = "Đang chờ mã QR..."
        status_color = (150, 150, 150) 

        if decoded_objects:
            
            obj = decoded_objects[0]
            qr_data = obj.data.decode('utf-8').strip()
            
            (x, y, w, h) = obj.rect
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3) 

            current_time = time.time()
            if current_time - last_scan_time > COOLDOWN_SECONDS:
                
                print("-" * 50)
                print(f"Mã được quét: {qr_data}...")
                
                if qr_data in existing_codes:
                    status_text = "MÃ TRÙNG LẶP! Đã có trong dữ liệu."
                    status_color = (0, 0, 255) 
                    print("KẾT QUẢ: Mã TRÙNG LẶP.")

                    if save_detecting_capture(frame, qr_data):
                        status_text = "Ma trung lap. Da luu anh chup"
                        status_color = (0,0,255)
                    else:
                        status_text = "Ma trung lap. Loi luu anh"
                        status_color = (0,165,255)
                else:
                    status_text = "MÃ MỚI! Không có trong dữ liệu đã lưu."
                    status_color = (0, 255, 0) 
                    print("KẾT QUẢ: Mã MỚI.")
                    
                print("-" * 50)
                last_scan_time = current_time 
            else:
                status_text = "Đang chờ..."
                
        cv2.putText(frame, status_text, (10, 50), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, status_color, 2)
        cv2.putText(frame, "Nhấn 'q' để thoát", (10, 470), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Bộ Kiểm Tra Mã QR", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()