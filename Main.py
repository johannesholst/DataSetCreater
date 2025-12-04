from PIL import Image
import os
from tqdm import tqdm
import shutil
import cv2
import numpy as np

# ----------------- Setup -----------------
script_dir = os.path.dirname(os.path.abspath(__file__))
input_folder = os.path.join(script_dir, "img")
output_folder = os.path.join(script_dir, "dataset")
bad_photos_folder = os.path.join(script_dir, "bad_photos")

os.makedirs(output_folder, exist_ok=True)
os.makedirs(bad_photos_folder, exist_ok=True)

MIN_SIZE = 512  # minimum dimension for usable images

# ----------------- Utility Functions -----------------
def clear_dataset_folder():
    print("\nClearing dataset folder...")
    for folder in [output_folder, bad_photos_folder]:
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}: {e}")
    print("Dataset folder cleared.\n")

def get_images():
    images = []
    for f in os.listdir(input_folder):
        full_path = os.path.join(input_folder, f)
        if os.path.isfile(full_path):
            try:
                with Image.open(full_path) as img:
                    img.verify()
                images.append(f)
            except Exception:
                pass
    return images

def handle_small_image(img_path):
    filename = os.path.basename(img_path)
    dest_path = os.path.join(bad_photos_folder, filename)
    shutil.copy2(img_path, dest_path)
    print(f"Image too small, copied to bad_photos: {filename}")

# ----------------- Cropping Functions -----------------
def crop_to_square_keep_content(img_pil, target_size=1024):
    w, h = img_pil.size
    square_size = min(w, h)
    left = (w - square_size) // 2
    top = (h - square_size) // 2
    right = left + square_size
    bottom = top + square_size
    cropped = img_pil.crop((left, top, right, bottom))
    return cropped.resize((target_size, target_size), Image.LANCZOS)

def detect_subject_center(img_pil):
    w, h = img_pil.size
    cx, cy = w // 2, h // 2
    try:
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        if hasattr(cv2.saliency, "StaticSaliencyFineGrained_create"):
            salience = cv2.saliency.StaticSaliencyFineGrained_create()
            ok, sal_map = salience.computeSaliency(img_cv)
            if ok and sal_map is not None:
                sal_map = (sal_map * 255).astype(np.uint8)
                _, thresh = cv2.threshold(sal_map, 128, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    c = max(contours, key=cv2.contourArea)
                    x, y, cw, ch = cv2.boundingRect(c)
                    cx = x + cw // 2
                    cy = y + ch // 2
    except Exception:
        cx, cy = w // 2, h // 2
    return int(cx), int(cy)

def crop_to_aspect_subject(img_pil, RES_TABLE):
    w, h = img_pil.size
    cx, cy = detect_subject_center(img_pil)

    best = None
    best_area = -1

    for key, (tw, th) in RES_TABLE.items():
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], int):
            rw, rh = key
            target_ar = rw / rh
        else:
            target_ar = tw / th

        if (w / h) >= target_ar:
            crop_h = h
            crop_w = int(round(h * target_ar))
        else:
            crop_w = w
            crop_h = int(round(w / target_ar))

        left = int(max(0, min(cx - crop_w // 2, w - crop_w)))
        top  = int(max(0, min(cy - crop_h // 2, h - crop_h)))
        right = left + crop_w
        bottom = top + crop_h

        area = crop_w * crop_h
        if area > best_area:
            best_area = area
            best = (left, top, right, bottom, tw, th)

    if best is None:
        return crop_to_square_keep_content(img_pil, target_size=1024)

    left, top, right, bottom, target_w, target_h = best
    cropped = img_pil.crop((left, top, right, bottom))
    return cropped.resize((target_w, target_h), Image.LANCZOS)

# ----------------- Resolution Presets -----------------
FLUX_RESOLUTIONS = {
    (1,1):(1024,1024),(4,3):(1152,896),(3,4):(896,1152),(16,9):(1344,768)
}
SDXL_RESOLUTIONS = {
    (1,1):(1024,1024),(3,2):(1536,1024),(2,3):(1024,1536),(3,4):(1024,1365),
    (4,3):(1365,1024),(16,9):(1536,864),(9,16):(864,1536)
}
WAN22_RESOLUTIONS = {
    (1,1):(1024,1024),(16,9):(1408,768),(9,16):(768,1408),(1280,720):(1280,720),
    (720,1280):(720,1280),(5,3):(1500,900)
}
SD15_RESOLUTIONS = {(1,1):(768,768),(3,4):(768,1024),(4,3):(1024,768)}
QWEN_VL_RESOLUTIONS = {(1,1):(448,448),(3,2):(448,298),(2,3):(298,448)}

# ----------------- File Saving -----------------
def save_image(base_name, img, index):
    img_path = os.path.join(output_folder, f"{base_name}({index}).png")
    img.save(img_path)
    return img_path

def save_txt(base_name, index, trigger_word):
    txt_path = os.path.join(output_folder, f"{base_name}({index}).txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(trigger_word)
    return txt_path

# ----------------- Image Processing -----------------
def process_images(base_name, include_txt, trigger_word, crop_mode, bucket=False):
    images = get_images()
    index_counter = 1

    for filename in tqdm(images, desc="Processing images", unit="image"):
        full_path = os.path.join(input_folder, filename)
        try:
            img = Image.open(full_path).convert("RGB")
        except:
            continue

        if img.width < MIN_SIZE or img.height < MIN_SIZE:
            handle_small_image(full_path)
            img.close()
            continue

        # choose resolution table
        if crop_mode=="flux": res_table=FLUX_RESOLUTIONS
        elif crop_mode=="sdxl": res_table=SDXL_RESOLUTIONS
        elif crop_mode=="wan22": res_table=WAN22_RESOLUTIONS
        elif crop_mode=="sd15": res_table=SD15_RESOLUTIONS
        elif crop_mode=="qwen": res_table=QWEN_VL_RESOLUTIONS
        else: res_table=None

        # decide if bucket variant per image
        res_list = [res_table] if res_table and not bucket else list(res_table.values()) if bucket else [None]

        for r in res_list:
            if r is None:
                out = img.copy()
            elif bucket:
                # use current bucket resolution
                tw, th = r
                # simulate cropping to aspect closest to bucket
                # find matching key in table
                key = next((k for k,v in res_table.items() if v==r), None)
                if key:
                    out = crop_to_aspect_subject(img, {key:r})
                else:
                    out = crop_to_square_keep_content(img, target_size=min(tw,th))
            else:
                out = crop_to_aspect_subject(img, res_table)

            # save original
            save_image(base_name, out, index_counter)
            if include_txt:
                save_txt(base_name, index_counter, trigger_word)
            index_counter +=1

            # save flipped version
            flipped = out.transpose(Image.FLIP_LEFT_RIGHT)
            save_image(base_name, flipped, index_counter)
            if include_txt:
                save_txt(base_name, index_counter, trigger_word)
            index_counter +=1

        img.close()

# ----------------- Menu -----------------
def menu():
    print("\n=== LoRA Dataset Tool ===")
    print("Every image will be converted and saved as png.")
    print("Images smaller than 512x512 will be copied to 'bad_photos'.")
    print("Choose an option:")
    print("1. Save originals + flipped + txt")
    print("2. Save originals + txt")
    print("3. Save originals + flipped")
    print("4. Save originals only")
    print("5. Save flipped only")
    print("6. Exit")
    choice = input("\nEnter selection: ").strip()
    return choice

def run_choice(choice):
    include_originals = choice in ["1","2","3","4"]
    include_flipped  = choice in ["1","3","5","6"]
    include_txt      = choice in ["1","2","6"]

    clear_dataset_folder()
    base_name = input("Enter base filename (default: img): ").strip() or "img"
    trigger_word = input("Enter trigger word (leave empty for blank txt): ").strip() if include_txt else ""

    print("\nSelect crop mode (highest-quality presets):")
    print("1) Square 1024x1024")
    print("2) FLUX")
    print("3) SDXL")
    print("4) WAN22")
    print("5) SD1.5")
    print("6) Qwen-VL")
    print("7) None")
    crop_choice = input("Select: ").strip()
    crop_map = {"1":"square","2":"flux","3":"sdxl","4":"wan22","5":"sd15","6":"qwen","7":"none"}
    crop_mode = crop_map.get(crop_choice,"square")

    bucket_choice = input("Use bucket variants (multiple resolutions per image)? (y/n): ").strip().lower()
    bucket = bucket_choice=="y"

    process_images(base_name, include_txt, trigger_word, crop_mode, bucket=bucket)
    print(f"\nDone! Saved to: {output_folder}")
    print(f"Any small images copied to: {bad_photos_folder}\n")

# ----------------- Main -----------------
def main():
    while True:
        choice = menu()
        if choice == "6":
            print("Exiting...")
            break
        run_choice(choice)
        input("Press Enter to return to the menu...")

if __name__=="__main__":
    main()
