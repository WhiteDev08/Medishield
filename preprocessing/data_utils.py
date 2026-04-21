import numpy as np
import os
import cv2


def add_gaussian_noise(img, std=0.05):
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    img = img.astype(np.float32)
    img = img / 255.0
    img += noise
    return np.clip(img, 0.0, 1.0)

def preprocess_images(images):
    processed = np.empty(
        (len(images), 224, 224, 3),
        dtype=np.float32
    )
    for i in range(len(images)):
        processed[i] = add_gaussian_noise(images[i])
    return processed
 

def non_iid_split_disjoint(images, labels, num_clients=3):
    """
    NON-IID + IMBALANCED + DISJOINT split
    No image is shared between clients
    """

    clients = []
    class0_idx = np.where(labels == 0)[0]  # benign
    class1_idx = np.where(labels == 1)[0]  # malignant

    np.random.shuffle(class0_idx)
    np.random.shuffle(class1_idx)

    # Define imbalance ratios per client
    ratios = [
        (0.8, 0.2),  # Client 1: mostly benign
        (0.2, 0.8),  # Client 2: mostly malignant
        (0.5, 0.5)   # Client 3: balanced
    ]

    start0 = start1 = 0

    for r0, r1 in ratios:
        n = len(labels) // num_clients
        n0 = int(n * r0)
        n1 = int(n * r1)

        idx0 = class0_idx[start0:start0 + n0]
        idx1 = class1_idx[start1:start1 + n1]

        start0 += n0
        start1 += n1

        idx = np.concatenate([idx0, idx1])
        np.random.shuffle(idx)

        clients.append((images[idx], labels[idx]))

    return clients


def load_data(
    base_dir="images/breast",
    img_size=224,
    max_images_per_class=3000
):
    images = []
    labels = []

    class_map = {
        "benign": 0,
        "malignant": 1
    }

    for class_name, label in class_map.items():
        class_dir = os.path.join(base_dir, class_name)

        count = 0
        for root, _, files in os.walk(class_dir):
            for file in files:
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    img_path = os.path.join(root, file)

                    img = cv2.imread(img_path)
                    if img is None:
                        continue

                    img = cv2.resize(img, (img_size, img_size))
                    images.append(img)
                    labels.append(label)

                    count += 1
                    if count >= max_images_per_class:
                        break
            if count >= max_images_per_class:
                break

    images = np.array(images)
    labels = np.array(labels)

    return images, labels

class FederatedClient:
    def __init__(self, client_id, images, labels):
        self.client_id = client_id
        self.images = images
        self.labels = labels

    def summary(self):
        unique, counts = np.unique(self.labels, return_counts=True)
        return dict(zip(unique, counts))
