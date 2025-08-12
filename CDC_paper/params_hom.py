import numpy as np
from sensor import Sensor

# Time horizon for optimization
time_horizon = int(5e2)                                 # Thời gian tối đa để thực hiện quyết định
window_length = int(5e1)                                # khoảng thời gian quyết định
window_num = int(time_horizon // window_length)         # time horizon = window_num * window_length

# System dynamics
T = .01                                                                     # sampling time
A = np.array([[1, T], [0, 1]])                                              # state dynamics
Q = 1e3*np.array([[0, 0], [0, T ** 2]])                                     # covariance of process noise

# Smart sensors
N = 20                                                                      # Số lượng cảm biến
num_clusters = 4                                                            # Số lượng cụm
cluster_head_ids = np.random.choice(N, num_clusters, replace=False)         # Chọn ngẫu nhiên các Cluster Head
C = np.array([1, 0])                                                        # state-to-output transformation
C = np.transpose(C[:, np.newaxis])                                        
V_raw = 10                                                                  # covariance of measurement noise of raw data 
V_proc = 1                                                                  # covariance of measurement noise of processed data
del_raw = int(100/25)                                                       # computation delay of raw measurements
del_proc = del_raw + 10                                                     # computation delay of processed measurements
comm_del_raw = 1                                                            # communication delay of raw measurements
comm_del_proc = 1                                                           # communication delay of processed measurements
enabled_at_start = False                                                    # sensor starts in processing mode

# Energy-related parameters
initial_energy = 1000           # Dung lượng pin ban đầu
energy_consumption_rates = {
    "raw": 2,                   # Tiêu thụ năng lượng khi gửi dữ liệu thô
    "processed": 1.5,           # Tiêu thụ năng lượng khi gửi dữ liệu xử lý
    "sleep": 0.1,               # Tiêu thụ năng lượng khi ngủ đông
    "cluster_head": 3           # Năng lượng tiêu thụ khi là Cluster Head
}

# Tạo các cảm biến với vai trò phù hợp
sensors = []
for i in range(N):
    role = 'cluster_head' if i in cluster_head_ids else 'node'
    sensor = Sensor(
        del_raw, V_raw, del_proc, V_proc, enabled_at_start, 
        C, comm_del_raw, comm_del_proc, initial_energy, 
        energy_consumption_rates, role=role
    )
    sensors.append(sensor)