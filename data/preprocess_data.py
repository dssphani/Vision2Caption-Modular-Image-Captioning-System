import os
import pickle
import numpy as np
from tqdm import tqdm
from utils.image_utils import extract_features
from utils.tokenizer_utils import create_tokenizer

IMAGE_DIR = "data/images"
CAPTION_FILE = "data/captions.txt"

def load_captions():
    captions = {}
    with open(CAPTION_FILE, 'r') as f:
        for line in f:
            img, caption = line.strip().split('\t')
            img_id = img.split('.')[0]
            caption = "<start> " + caption + " <end>"
            captions.setdefault(img_id, []).append(caption)
    return captions

def main():
    captions = load_captions()
    tokenizer = create_tokenizer(captions)

    with open("data/tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    features = {}
    for img in tqdm(os.listdir(IMAGE_DIR)):
        img_id = img.split('.')[0]
        features[img_id] = extract_features(os.path.join(IMAGE_DIR, img))

    with open("data/features.pkl", "wb") as f:
        pickle.dump(features, f)

if __name__ == "__main__":
    main()
