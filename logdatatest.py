import numpy as np
import os

def generate_noisy_delay_dataset(n_sensors=20, t_max=100, save_path='delay_dataset.npy'):
    dataset = []

    for t in range(t_max):
        for sensor_id in range(n_sensors):
            # Giả lập delay có nhiễu
            noisy_raw = np.clip(np.random.normal(4, 0.5), 0, 10)
            noisy_proc = np.clip(np.random.normal(14, 0.8), 0, 20)
            noisy_comms = np.clip(np.random.normal(1, 0.2), 0, 5)

            # Sinh năng lượng ngẫu nhiên (giả lập hao hụt)
            energy = np.clip(np.random.normal(0.8, 0.1), 0, 1)  # giá trị từ 0 đến 1

            # Random chế độ: proc hoặc raw
            mode = np.random.choice(["proc", "raw"])



            # Chia sensor vào cụm đơn giản (4 cụm)
            cluster_id = sensor_id % 4

            entry = {
                "sensor_id": sensor_id,
                "time": t,
                "cluster_id": cluster_id,
                "delay_raw": noisy_raw,
                "delay_proc": noisy_proc,
                "delay_comms": noisy_comms,
                "energy": energy,
                "mode": mode,
            }

            dataset.append(entry)

    np.save(save_path, dataset)
    print(f"✅ Dataset saved to '{save_path}' with {len(dataset)} samples.")

if __name__ == "__main__":
    generate_noisy_delay_dataset()
