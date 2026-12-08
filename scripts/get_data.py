"""Download the CICIoT2023 CSV files (Kaggle mirror of the UNB release) and print the DATA_DIR to use.
The original data and licence: https://www.unb.ca/cic/datasets/iotdataset-2023.html"""
import os, kagglehub
path = kagglehub.dataset_download("madhavmalhotra/unb-cic-iot-dataset")
data_dir = os.path.join(path, "wataiData", "csv", "CICIoT2023")
print("CSV files:", len([f for f in os.listdir(data_dir) if f.endswith(".csv")]))
print("export DATA_DIR=" + data_dir)
