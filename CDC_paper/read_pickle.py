import pickle

# Đường dẫn đến file
file_path = "/Users/nguyenthihonganh/Documents/NCKH/YING MOI/experiments/2025-03-26_04-01/sensor_clusters.pickle"

# Đọc file pickle
with open(file_path, "rb") as f:
    data = pickle.load(f)

# Kiểm tra kiểu dữ liệu và nội dung
print(type(data))  # Kiểu dữ liệu
print(data)  # Nội dung file