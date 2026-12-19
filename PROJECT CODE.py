import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
from skimage import io, color, filters, measure, morphology, transform

# --- Configuration ---
input_path_pattern = r"C:\Users\alita\OneDrive\Desktop\IMAGE PROCEESSING PROJECT\*.jpeg"
output_dir = r"C:\Users\alita\OneDrive\Desktop\IMAGE PROCEESSING PROJECT\processed_grains"
CAP_DIAMETER_MM = 30.0
os.makedirs(output_dir, exist_ok=True)

def process_image(file_path):
    img = io.imread(file_path)
    gray = color.rgb2gray(img)

    # --- Blue Cap Detection ---
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    blue_mask = (b > 100) & (r < 100) & (g < 120)
    blue_mask = morphology.remove_small_objects(blue_mask, min_size=500)

    cap_labels = measure.label(blue_mask)
    cap_props = measure.regionprops(cap_labels)

    if not cap_props:
        print(f"Cap not detected in {file_path}")
        return []

    cap = max(cap_props, key=lambda x: x.area)
    pixel_to_mm = CAP_DIAMETER_MM / cap.equivalent_diameter

    # --- Grain Segmentation ---
    thresh_val = filters.threshold_otsu(gray)
    binary = gray > (thresh_val * 1.2)
    binary[blue_mask] = 0
    binary = morphology.opening(binary, morphology.disk(2))

    label_image = measure.label(binary)
    grain_data = []
    base_name = os.path.basename(file_path).split('.')[0]

    for i, region in enumerate(measure.regionprops(label_image)):
        if region.area < 100:
            continue

        length_mm = region.major_axis_length * pixel_to_mm
        width_mm = region.minor_axis_length * pixel_to_mm

        angle_deg = np.degrees(region.orientation)
        minr, minc, maxr, maxc = region.bbox
        grain_crop = img[minr:maxr, minc:maxc]

        rotated_grain = transform.rotate(
            grain_crop,
            angle_deg,
            resize=True,
            preserve_range=True
        ).astype(np.uint8)

        grain_filename = f"{base_name}_grain_{i+1}.png"
        save_path = os.path.join(output_dir, grain_filename)
        io.imsave(save_path, rotated_grain)

        avg_r = np.mean(img[label_image == region.label, 0])
        avg_g = np.mean(img[label_image == region.label, 1])
        avg_b = np.mean(img[label_image == region.label, 2])

        grain_data.append({
            "filename": grain_filename,
            "length_mm": length_mm,
            "width_mm": width_mm,
            "aspect_ratio": length_mm / width_mm,
            "avg_red": avg_r,
            "avg_green": avg_g,
            "avg_blue": avg_b
        })

    return grain_data

# --- Main Execution ---
all_results = []
files = glob.glob(input_path_pattern)

if not files:
    print("❌ No images found. Check image extension (.jpeg).")

for f in files:
    print(f"Processing {os.path.basename(f)}...")
    all_results.extend(process_image(f))

print("Total grains detected:", len(all_results))

# --- Save CSV ---
df = pd.DataFrame(all_results)
df.to_csv(
    r"C:\Users\alita\OneDrive\Desktop\IMAGE PROCEESSING PROJECT\rice_analysis.csv",
    index=False
)

print("✅ DONE")
print("• Split images → processed_grains folder")
print("• CSV file → rice_analysis.csv")

