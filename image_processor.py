#!/usr/bin/env python3
import os
import sys
import argparse
import torch
from pathlib import Path
from PIL import Image
from RealESRGAN import RealESRGAN
from dotenv import load_dotenv

# Load environment variables (only need remove.bg now)
load_dotenv()

class LocalImageProcessor:
    def __init__(self):
        self.remove_bg_api_key = os.getenv("REMOVE_BG_API_KEY")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Load model (Real-ESRGAN x4 is standard for 4K)
        self.upscaler = RealESRGAN(self.device, scale=4)
        self.upscaler.load_weights('weights/RealESRGAN_x4.pth', download=True)

    def remove_background(self, image_path, output_path):
        import requests
        print(f"🖼️  Removing background: {image_path}")
        with open(image_path, 'rb') as img_file:
            response = requests.post(
                'https://api.remove.bg/v1.0/removebg',
                files={'image_file': img_file},
                data={'size': 'auto'},
                headers={'X-Api-Key': self.remove_bg_api_key}
            )
        if response.status_code == 200:
            with open(output_path, 'wb') as f: f.write(response.content)
            return True
        return False

    def upscale_to_4k(self, image_path, output_path):
        print(f"🔍 Upscaling to 4K: {image_path}")
        img = Image.open(image_path).convert('RGB')
        
        # Calculate scale factor for 4K (3840px width)
        # Real-ESRGAN works best with integer scales (2, 4, 8)
        # We use the x4 model and then resize if a specific 4K width is required
        sr_img = self.upscaler.predict(img)
        
        # Ensure it's exactly 4K (3840px width)
        w, h = sr_img.size
        aspect_ratio = h / w
        final_img = sr_img.resize((3840, int(3840 * aspect_ratio)), Image.LANCZOS)
        
        final_img.save(output_path)
        print(f"✅ 4K Image saved: {output_path}")
        return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Input image")
    parser.add_argument("--bg-only", action="store_true")
    args = parser.parse_args()

    processor = LocalImageProcessor()
    path = Path(args.image)
    
    if args.bg_only:
        processor.remove_background(args.image, f"{path.stem}_nobg.png")
    else:
        # Full Process
        no_bg = f"{path.stem}_nobg.png"
        if processor.remove_background(args.image, no_bg):
            processor.upscale_to_4k(no_bg, f"{path.stem}_4k.png")

if __name__ == "__main__":
    main()