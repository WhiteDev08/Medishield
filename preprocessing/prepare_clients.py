import numpy as np
from preprocessing.data_utils import load_data, preprocess_images, non_iid_split_disjoint

images, labels = load_data(max_images_per_class=800)
images = preprocess_images(images)

clients = non_iid_split_disjoint(images, labels, num_clients=3)

for i, (x, y) in enumerate(clients, start=1):
    np.save(f"client{i}_images.npy", x)
    np.save(f"client{i}_labels.npy", y)
    print(f"Client {i} distribution:", dict(zip(*np.unique(y, return_counts=True))))
