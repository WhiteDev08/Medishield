import os
import shutil

# Path to BreakHis dataset root
SOURCE_ROOT = r"E:\Capstone\BreaKHis_v1\BreaKHis_v1\histology_slides\breast"

# Your project images directory
DEST_ROOT = r"E:\Capstone\MediShield\images"

benign_src = os.path.join(SOURCE_ROOT, "benign")
malignant_src = os.path.join(SOURCE_ROOT, "malignant")

benign_dest = os.path.join(DEST_ROOT, "benign")
malignant_dest = os.path.join(DEST_ROOT, "malignant")

os.makedirs(benign_dest, exist_ok=True)
os.makedirs(malignant_dest, exist_ok=True)

def copy_images(src_folder, dest_folder):
    for root, dirs, files in os.walk(src_folder):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                src_path = os.path.join(root, file)
                dest_path = os.path.join(dest_folder, file)
                shutil.copy2(src_path, dest_path)

print("Copying benign images...")
copy_images(benign_src, benign_dest)

print("Copying malignant images...")
copy_images(malignant_src, malignant_dest)

print("Done creating images directory.")