import cv2
import os
import time
from pyzbar.pyzbar import decode
from datetime import datetime

BASE_DIR = "qr_scanner_data"
CAPTURES_DIR = os.path.join(BASE_DIR, "captures")
CAMERA_INDEX = 0  

VALID_TEXT = ("SPX", "VN")

def save_capture_data(frame, qr_data):
    try:
       
        timestamp = int(time.time())
        safe_data = qr_data.strip()
        folder_name = safe_data
        if not folder_name:
             folder_name = "general_text_capture"
        print_name = safe_data
              
        target_dir = os.path.join(CAPTURES_DIR, folder_name)
        os.makedirs(target_dir, exist_ok=True)
     
        base_name = str(timestamp)
        image_filepath = os.path.join(target_dir, f"{base_name}_capture.jpg")
        data_filepath = os.path.join(target_dir, f"{base_name}_data.txt")

        cv2.imwrite(image_filepath, frame)
        
        with open(data_filepath, 'w', encoding='utf-8') as f:
            f.write(f"Thời gian phát hiện: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Dữ liệu mã QR:\n{qr_data}\n")

        print("-" * 50)
        print(f" THÀNH CÔNG: Đã lưu dữ liệu vào thư mục: {folder_name}")
        print(f" Dữ liệu: {print_name}")
        print(f" Ảnh: {image_filepath}")
        print(f" File Dữ liệu:  {data_filepath}")
        print("-" * 50)
        return True

    except Exception as e:
        print(f" LỖI: Không thể lưu file. Lỗi: {e}")
        return False

def main():
    os.makedirs(CAPTURES_DIR, exist_ok=True)
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print(f"Không thể mở camera")
        cap.release()
        cap = cv2.VideoCapture(1)
        
        if not cap.isOpened():
            print("Không thể tìm thấy hoặc mở camera.")
            return
        else:
            print("Đã mở camera thành công")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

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
        
        for obj in decoded_objects:
            k = 5
            qr_data = obj.data.decode('utf-8')
            if qr_data.startswith(VALID_TEXT):  
               (x, y, w, h) = obj.rect
               cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
               display_text = f"{qr_data}"
               cv2.putText(frame, display_text, (x, y - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

               if save_capture_data(frame, qr_data):
                 cv2.putText(frame, f"Da luu du lieu. Doi {k} giay de tiep tuc", (10, 50), 
                 cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 0), 2)
                 cv2.imshow("QR Code Scanner", frame)
                 cv2.waitKey(k*1000)
            else:
                (x,y,w,h) = obj.rect
                cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255, 255),3)
                display_text = f"Ma Khong Hop Le: {qr_data}"
                cv2.putText(frame, display_text, (x,y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                
                cv2.putText(frame, " Khong luu ", (10,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                print(f" Bo Qua: Ma QR khong bat dau bang {VALID_TEXT}")
            break 
        cv2.imshow("QR Code Scanner", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()