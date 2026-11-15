import cv2
import numpy as np
import math, os
from PIL import Image
import colorsys
from sklearn.cluster import KMeans
from collections import Counter

from .colors_mapp import BASE_COLORS

# Pre-compute the LAB values for the dictionary once when the script loads
BASE_COLORS_LAB = {}
for name, rgb in BASE_COLORS.items():
    # OpenCV expects a 3D array (image format) to convert color spaces
    rgb_arr = np.uint8([[[rgb[0], rgb[1], rgb[2]]]])
    lab_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)
    BASE_COLORS_LAB[name] = lab_arr[0][0]

def get_color_name_lab(r, g, b):
    # Convert the target K-Means cluster color to LAB space
    target_rgb = np.uint8([[[r, g, b]]])
    target_lab = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB)[0][0]
    
    min_dist = float('inf')
    best_name = "Unknown"
    
    # Calculate Euclidean distance in LAB space (Matches human perception)
    for name, lab_val in BASE_COLORS_LAB.items():
        # Use int32 to prevent numpy uint8 overflow/underflow wrapping during subtraction
        dist = np.linalg.norm(target_lab.astype(np.int32) - lab_val.astype(np.int32))
        if dist < min_dist:
            min_dist = dist
            best_name = name
            
    return best_name

def get_color_name_hsv(r, g, b):
    # Convert RGB (0-255) to HSV standard ranges (H: 0-360, S: 0-100, V: 0-100)
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    h, s, v = h * 360, s * 100, v * 100

    # 1. Pure Neutrals (Hard boundary: Saturation MUST be extremely low)
    if v < 15: return "Black"
    if s < 12 and v > 85: return "White"
    if s < 12: 
        if v < 40: return "Dark Gray"
        if v > 75: return "Light Gray / Silver"
        return "Gray"
    
    # 2. Dark & Earth Tones (Low Brightness: captures shadows, wood, dark clothing)
    if v < 55:
        if h < 15 or h >= 340: return "Maroon / Burgundy"
        if 15 <= h < 45: return "Brown / Chocolate"
        if 45 <= h < 80: return "Olive Green"
        if 80 <= h < 160: return "Forest / Dark Green"
        if 160 <= h < 200: return "Teal / Dark Cyan"
        if 200 <= h < 270: return "Navy Blue"
        if 270 <= h < 340: return "Deep Purple / Plum"

    # 3. Pastels & Pale Tones (Low Saturation, High Brightness: captures skies, skin, light fabrics)
    if s < 40 and v > 70:
        if h < 20 or h >= 330: return "Pastel Pink"
        if 20 <= h < 50: return "Peach / Beige"
        if 50 <= h < 80: return "Cream / Pale Yellow"
        if 80 <= h < 160: return "Mint Green"
        if 160 <= h < 260: return "Light Blue / Sky"
        if 260 <= h < 330: return "Lavender / Lilac"

    # 4. Standard / Vibrant Hues (The main color wheel fallback)
    if h < 15: return "Red"
    if h < 45: return "Orange"
    if h < 75: return "Yellow"
    if h < 105: return "Lime Green"
    if h < 165: return "Green"
    if h < 195: return "Cyan / Aqua"
    if h < 260: return "Blue"
    if h < 315: return "Purple"
    if h < 345: return "Pink / Magenta"
    
    return "Red" # 345-360 wraps back around to Red

def closest_color_name(rgb):
    # Calculates the Euclidean distance to find the nearest human-readable color name
    r, g, b = rgb
    min_dist = float('inf')
    best_name = "Unknown"
    for name, (cr, cg, cb) in BASE_COLORS.items():
        dist = math.sqrt((r - cr)**2 + (g - cg)**2 + (b - cb)**2)
        if dist < min_dist:
            min_dist = dist
            best_name = name
    return best_name

def get_visual_metadata(image_path_or_obj,
                        min_coverage_threshold=10.0, n_clusters=5):
    # 1. Load and prepare image (same as before)
    if isinstance(image_path_or_obj, str):
        img = Image.open(image_path_or_obj)
    else:
        img = image_path_or_obj
        
    img = img.convert("RGB")
    width, height = img.size

    # 2. Dimensions & Aspect Ratio
    if width > height: orientation = "Landscape"
    elif height > width: orientation = "Portrait"
    else: orientation = "Square"
    actual_ratio = width / height
    standard_ratios = {"16:9": 16/9, "16:10": 16/10, "4:3": 4/3, "3:2": 3/2, "21:9": 21/9, "1:1": 1.0, "9:16": 9/16, "10:16": 10/16, "3:4": 3/4, "2:3": 2/3}
    closest_ratio = min(standard_ratios.keys(), key=lambda k: abs(standard_ratios[k] - actual_ratio))

    # 3. Brightness & Saturation
    img_cv = np.array(img)[:, :, ::-1].copy()
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    brightness = round(float(np.mean(gray)), 2)
    hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
    saturation = round(float(np.mean(hsv[:, :, 1])), 2)

    # 4. Color Clustering
    max_dim = 150

    small_img = img.copy() 
    
    # .thumbnail preserves aspect ratio and fits the image within the given box
    small_img.thumbnail((max_dim, max_dim), 
                        # resample=Image.Resampling.BILINEAR,
                        resample = Image.Resampling.NEAREST
                        )
    pixels = np.array(small_img).reshape(-1, 3)

    # small_img = img.resize((100, 100), resample=Image.Resampling.BILINEAR)
    # pixels = np.array(small_img).reshape(-1, 3)
    
    # Use max_iter and tol to handle binary images gracefully
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(pixels)
    
    counts = Counter(labels)
    total_pixels = sum(counts.values())
    cluster_centers = kmeans.cluster_centers_

    # Deduplicate similar clusters (Solves the AMOLED problem)
    # We group by the human-readable color name so split blacks merge back into one
    # Map clusters to HSV-based names and deduplicate
    merged_colors = {}
    for cluster_idx, count in counts.items():
        rgb = cluster_centers[cluster_idx]

        name = get_color_name_hsv(rgb[0], rgb[1], rgb[2])
        # name = get_color_name_lab(rgb[0], rgb[1], rgb[2])

        coverage = (count / total_pixels) * 100
        
        if name in merged_colors:
            merged_colors[name]['coverage'] += coverage
        else:
            merged_colors[name] = {
                'hex': "#{:02x}{:02x}{:02x}".format(int(rgb[0]), int(rgb[1]), int(rgb[2])),
                'coverage': coverage
            }

    # Sort the merged colors by coverage descending
    sorted_merged = sorted(merged_colors.items(), key=lambda x: x[1]['coverage'], reverse=True)
    
    significant_color_count = sum(1 for name, data in sorted_merged if data['coverage'] >= min_coverage_threshold)

    # Pad with empty data if the image had fewer distinct colors than we asked for
    while len(sorted_merged) < 3:
        sorted_merged.append(("None", {'hex': None, 'coverage': 0.0}))

    colors = {
        "significant_color_count": significant_color_count,
        "major_color_name": sorted_merged[0][0],
        "major_color_hex": sorted_merged[0][1]['hex'],
        "major_coverage": round(sorted_merged[0][1]['coverage'], 1),
        
        "second_color_name": sorted_merged[1][0],
        "second_color_hex": sorted_merged[1][1]['hex'],
        "second_coverage": round(sorted_merged[1][1]['coverage'], 1),
        
        "minor_color_name": sorted_merged[2][0],
        "minor_color_hex": sorted_merged[2][1]['hex'],
        "minor_coverage": round(sorted_merged[2][1]['coverage'], 1)
    }
    
    if isinstance(image_path_or_obj, str):
        img.close()

    return {
        "dimensions": f"{width}x{height}",
        "orientation": orientation,
        "closest_aspect_ratio": closest_ratio,
        "brightness": brightness,
        "saturation": saturation,
        "colors": colors
    }

# EXAMPLE : 
if __name__ == "__main__":
    import os
    from dotenv import dotenv_values

    config = dotenv_values(".env") # RUN FROM PROJECT MAIN FOLDER
    image_dir = config['IMAGES']
    print(f"Image folder {image_dir}")


    _image = "sample35.jpg" # WIDE B/W WALLPAPER
    image_path = os.path.join(image_dir, _image)
    print(f"{image_path}\n{get_visual_metadata(image_path)}")

    _image = "sample34.jpg" # TALL B/W WALLPAPER
    image_path = os.path.join(image_dir, _image)
    print(f"{image_path}\n{get_visual_metadata(image_path)}")


    _image = "sample19.jpg" # WIDE PHOTO COLORFUL
    image_path = os.path.join(image_dir, _image)
    print(f"{image_path}\n{get_visual_metadata(image_path, min_coverage_threshold=25)}")

    
    _image = "sample13.jpg" # TALL IMAGE COLORFUL
    image_path = os.path.join(image_dir, _image)
    print(f"{image_path}\n{get_visual_metadata(image_path)}")

    _image = "sample11.jpg" # TALL IMAGE COLORFUL
    image_path = os.path.join(image_dir, _image)
    print(f"{image_path}\n{get_visual_metadata(image_path)}")
