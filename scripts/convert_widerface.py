#!/usr/bin/env python3
"""Convert WIDERFace annotations to SCRFD labelv2.txt format.

WIDERFace bbx_gt format:
    image_path
    num_boxes
    x1 y1 w h blur expression illumination invalid occlusion pose
    ...

SCRFD labelv2.txt format:
    # image_path width height
    x1 y1 x2 y2 [keypoints...]
    ...
"""
import os
import sys
from PIL import Image

def convert_widerface_to_labelv2(gt_file, img_root, output_file):
    """Convert WIDERFace ground truth to SCRFD labelv2 format."""
    with open(gt_file, 'r') as f:
        lines = f.readlines()
    
    idx = 0
    entries = []
    total_images = 0
    total_boxes = 0
    
    while idx < len(lines):
        # Image path
        img_path = lines[idx].strip()
        idx += 1
        
        # Number of bounding boxes
        num_boxes = int(lines[idx].strip())
        idx += 1
        
        # Get image dimensions
        full_img_path = os.path.join(img_root, img_path)
        if not os.path.exists(full_img_path):
            print(f"Warning: Image not found: {full_img_path}")
            idx += max(num_boxes, 1)
            continue
        
        try:
            img = Image.open(full_img_path)
            width, height = img.size
            img.close()
        except Exception as e:
            print(f"Warning: Cannot read image {full_img_path}: {e}")
            idx += max(num_boxes, 1)
            continue
        
        entry_lines = []
        entry_lines.append(f"# {img_path} {width} {height}")
        
        if num_boxes == 0:
            # Skip the "0 0 0 0 0 0 0 0 0 0" line for images with 0 faces
            idx += 1
            # Still write the entry with no boxes
            entries.append("\n".join(entry_lines))
            total_images += 1
            continue
        
        for _ in range(num_boxes):
            box_line = lines[idx].strip()
            idx += 1
            
            values = box_line.split()
            x1 = float(values[0])
            y1 = float(values[1])
            w = float(values[2])
            h = float(values[3])
            
            # Convert (x, y, w, h) to (x1, y1, x2, y2)
            x2 = x1 + w
            y2 = y1 + h
            
            # Check for invalid boxes
            if w <= 0 or h <= 0:
                # Mark as ignore (add flag)
                entry_lines.append(f"{x1} {y1} {x2} {y2} 1")
            else:
                # Check blur/invalid flags
                invalid = int(values[7]) if len(values) > 7 else 0
                if invalid == 1:
                    entry_lines.append(f"{x1} {y1} {x2} {y2} 1")
                else:
                    entry_lines.append(f"{x1} {y1} {x2} {y2} 0")
            
            total_boxes += 1
        
        entries.append("\n".join(entry_lines))
        total_images += 1
    
    with open(output_file, 'w') as f:
        f.write("\n".join(entries) + "\n")
    
    print(f"Converted: {total_images} images, {total_boxes} boxes -> {output_file}")

if __name__ == "__main__":
    data_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "retinaface")
    split_dir = os.path.join(data_root, "gt", "wider_face_split")
    
    # Convert train annotations
    print("Converting train annotations...")
    convert_widerface_to_labelv2(
        gt_file=os.path.join(split_dir, "wider_face_train_bbx_gt.txt"),
        img_root=os.path.join(data_root, "train", "images"),
        output_file=os.path.join(data_root, "train", "labelv2.txt")
    )
    
    # Convert val annotations
    print("Converting val annotations...")
    convert_widerface_to_labelv2(
        gt_file=os.path.join(split_dir, "wider_face_val_bbx_gt.txt"),
        img_root=os.path.join(data_root, "val", "images"),
        output_file=os.path.join(data_root, "val", "labelv2.txt")
    )
    
    print("Done!")
