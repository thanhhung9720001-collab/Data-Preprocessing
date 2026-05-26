# BÁO CÁO ASSIGNMENT GIAI ĐOẠN 1: TIỀN XỬ LÝ DỮ LIỆU PROPTECH
## Môn học: ITA105 - Tiền xử lý dữ liệu (FPT Polytechnic)

---

## 👥 Thông tin dự án
* **Sinh viên thực hiện:** Nguyễn Thành Hưng
* **Mã số sinh viên (MSSV):** PS47270
* **Giảng viên hướng dẫn:** Thầy Nguyễn Đỗ Anh Khoa
* **Ngày khởi tạo:** 25/03/2026
* **Bối cảnh:** Vai trò Data Scientist tại một startup PropTech chuyên phân tích thị trường bất động sản, dự đoán giá nhà tự động và tối ưu hóa các quyết định đầu tư/marketing.

---

## 📌 Tổng quan dự án
Mục tiêu cốt lõi của dự án trong Giai đoạn 1 là **Hiểu dữ liệu thực tế, phát hiện các lỗi sai lệch, làm sạch, chuẩn hóa, xử lý dữ liệu rời rạc và văn bản/hình ảnh/thời gian**. Toàn bộ quy trình được đóng gói thành một **Preprocessing Pipeline** tự động có khả năng mở rộng để liên tục xử lý dữ liệu cập nhật hàng tuần (nhập từ CSV, API, JSON...) với chất lượng nhất quán, phục vụ trực tiếp cho các mô hình học máy (Machine Learning) dự đoán giá nhà.

---

## 📂 Cơ cấu thư mục dự án
Dưới đây là sơ đồ và mô tả chi tiết các tệp tin trong kho lưu trữ:

```text
├── ASM_DataAnalyst_Proptech.ipynb        # Jupyter Notebook chính chứa mã nguồn phân tích & huấn luyện pipeline
├── proptech_preprocessing_pipeline.joblib # Pipeline tiền xử lý đã fit hoàn chỉnh, dùng để load nhanh khi sản xuất
├── proptech_new_weekly.csv               # Tập dữ liệu mẫu cập nhật hàng tuần dùng để kiểm thử tính nhất quán
├── README.md                             # Tài liệu hướng dẫn & mô tả dự án (Tệp tin này)
├── .gitignore                            # Khai báo các file loại trừ khỏi Git (bao gồm file dữ liệu thô > 1.5GB)
└── images/                               # Thư mục chứa tập ảnh nhà phố để trích xuất đặc trưng (10,000 ảnh)
```

> [!WARNING]
> Do giới hạn dung lượng tải lên của GitHub (tối đa 100MB cho mỗi tệp tin), tệp dữ liệu thô ban đầu **`proptech_raw_dataset.csv`** (dung lượng **~1.56 GB**) đã được cấu hình bỏ qua trong `.gitignore` để tránh lỗi khi đẩy (push) mã nguồn lên GitHub.

---

## 🛠️ Quy trình Tiền xử lý dữ liệu trong Pipeline
Quy trình được thiết kế dưới dạng luồng xử lý tự động thông qua thư viện `scikit-learn` kết hợp các Transformer tự định nghĩa:

### 1. Khám phá dữ liệu (Exploratory Data Analysis - EDA)
* **Thống kê mô tả:** Sử dụng các phép toán phân tích `describe()` và `info()` để xác định hình dạng dữ liệu (5,000 hàng quan sát đầu tiên, 10 cột thuộc tính gốc), tỉ lệ giá trị thiếu (missing values), và các bản ghi bị trùng lặp.
* **Trực quan hóa:** Vẽ phân phối của các biến số bằng biểu đồ tần suất (Histogram), hộp (Boxplot), và biểu đồ Violin để đánh giá độ lệch (skewness) cũng như độ phân tán của giá nhà, diện tích.

### 2. Làm sạch dữ liệu bẩn (Data Cleaning)
* **Xử lý giá trị trống (Missing Values):** 
  * Điền khuyết thuộc tính số (Numerical) bằng giá trị trung vị (`median`) để tránh ảnh hưởng bởi giá trị ngoại lai.
  * Điền khuyết thuộc tính phân loại (Categorical) bằng giá trị phổ biến nhất (`most_frequent`).
* **Sửa lỗi logic & Typo:**
  * Khắc phục lỗi giá nhà bị âm (giá trị phi thực tế) và số phòng bằng `0`.
  * Sửa lỗi chính tả trong thuộc tính tình trạng nhà (`condition`), đồng bộ hóa các từ như `"uesd"` thành `"used"`.
* **Trùng lặp:** Xử lý và loại bỏ các bản ghi trùng lặp thông tin để tránh thiên kiến cho mô hình.

### 3. Phát hiện và xử lý Outliers & Skewness
* **Phát hiện:** Áp dụng phương pháp khoảng tứ phân vị (IQR) và điểm tiêu chuẩn (Z-score) trên các cột `price` và `area`.
* **Xử lý:** Áp dụng chiến lược Capping (giới hạn trên/dưới) và biến đổi Logarithmic/PowerTransformer để phân phối các biến số tiệm cận phân phối chuẩn, giúp nâng cao độ chính xác của các thuật toán hồi quy tuyến tính.

### 4. Thiết kế các nhánh Preprocessing nhánh (ColumnTransformer)
Mỗi nhóm dữ liệu được xử lý qua một nhánh Pipeline riêng biệt:
* **Nhánh Số (Numerical):** Imputer (Median) ➡️ StandardScaler (Chuẩn hóa về phân phối chuẩn có trung bình = 0, độ lệch chuẩn = 1).
* **Nhánh Phân loại (Categorical):** Imputer (Most Frequent) ➡️ OneHotEncoder (Mã hóa One-hot nhãn quận huyện và tình trạng nhà, bỏ qua nhãn lạ khi test dữ liệu mới).
* **Nhánh Văn bản (Text):** Trích xuất mô tả chi tiết bất động sản (`description`). Tiến hành làm sạch tiếng Việt (loại bỏ ký tự đặc biệt, đưa về viết thường, xóa stop words) ➡️ TF-IDF Vectorizer (giới hạn 50 đặc trưng từ khóa quan trọng nhất).
* **Nhánh Thời gian (Datetime):** Trích xuất từ cột ngày giao dịch (`transaction_date`) thành các thuộc tính số cụ thể: Năm (Year), Tháng (Month), Ngày (Day), Ngày trong tuần (Day of Week) ➡️ Chuẩn hóa tỉ lệ.
* **Nhánh Hình ảnh (Image Path):** Phân tích tệp ảnh trong cột `image_path` để tạo ra 2 biến đặc trưng:
  1. `has_image`: Căn nhà có ảnh đính kèm hay không (0 hoặc 1).
  2. `image_count`: Số lượng ảnh đính kèm căn nhà đó.

### 5. Kỹ nghệ Đặc trưng (Feature Engineering)
Tích hợp lớp `FeatureEngineer` tự định nghĩa kế thừa từ `BaseEstimator` và `TransformerMixin` của Sklearn để tạo các chỉ số insight nghiệp vụ:
* **Đơn giá trên m² (`price_per_m2`):** Tỉ lệ giá nhà chia cho diện tích.
* **Mật độ số phòng trên diện tích (`rooms_per_m2`):** Số phòng chia cho diện tích.
* **Tuổi thọ ngôi nhà (`age`):** Lấy năm hiện tại trừ đi năm xây dựng (`built_year`).

---

## 📈 Kết quả đầu ra của Pipeline
* **Số chiều dữ liệu sau xử lý:** Từ **10 cột gốc**, dữ liệu sau khi đi qua pipeline tổng hợp được mở rộng và vector hóa thành **62 cột đặc trưng sạch**, sẵn sàng làm đầu vào cho các thuật toán học máy như Linear Regression, Random Forest hay Gradient Boosting.
* **Tính nhất quán (Consistency):** Pipeline đảm bảo tính đồng bộ về số chiều dữ liệu, phân phối và không phát sinh lỗi bất kể nguồn dữ liệu mới có bị thiếu hụt cột hay chứa giá trị khuyết.

---

## 🚀 Hướng dẫn cài đặt và sử dụng
### 📦 Yêu cầu môi trường
Cài đặt các thư viện cần thiết trước khi chạy dự án:
```bash
pip install numpy pandas scikit-learn joblib matplotlib seaborn
```

### 💻 Nạp và chạy kiểm thử Pipeline trên dữ liệu mới
Bạn có thể dễ dàng nạp lại pipeline đã huấn luyện để áp dụng cho dữ liệu hàng tuần mà không cần fit lại từ đầu:

```python
import joblib
import pandas as pd
import numpy as np

# 1. Load pipeline đã lưu
pipeline = joblib.load("proptech_preprocessing_pipeline.joblib")

# 2. Đọc file dữ liệu tuần mới
new_data = pd.read_csv("proptech_new_weekly.csv")

# 3. Chuẩn hóa cấu trúc cột đầu vào và chạy tiền xử lý
def prepare_new_data(df):
    df = df.copy()
    required_cols = [
        "price", "area", "num_rooms", "built_year",
        "condition", "district", "description", 
        "transaction_date", "image_path"
    ]
    for col in required_cols:
        if col not in df.columns:
            df[col] = np.nan if col in ["price", "area", "num_rooms", "built_year"] else ""
            
    # Tiền xử lý nhanh các chuỗi văn bản và tình trạng
    df["condition_cleaned"] = df["condition"].fillna("").astype(str).str.lower().replace({"uesd": "used"})
    
    # Giả sử hàm clean_text_vi đã được import từ notebook
    # df["description_cleaned_stopwords"] = df["description"].apply(clean_text_vi)
    df["description_cleaned_stopwords"] = df["description"].fillna("").astype(str)
    
    return df

prepared_df = prepare_new_data(new_data)
processed_features = pipeline.transform(prepared_df)

print("Kích thước dữ liệu đầu ra:", processed_features.shape) # Output sẽ có dạng (n_samples, 62)
```

---
*Chúc Thầy có trải nghiệm đánh giá tốt nhất về bài làm Assignment Giai đoạn 1 của em!*
