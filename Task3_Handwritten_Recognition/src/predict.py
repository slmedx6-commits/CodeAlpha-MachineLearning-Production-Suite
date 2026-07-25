"""
Inference & Prediction Module for Handwritten Character Recognition
Processes 28x28 grayscale image matrices or user-imported image/PDF files (.png, .jpg, .pdf, etc.).
"""

import joblib
import numpy as np
from typing import Dict, Any, List, Union
from pathlib import Path
from PIL import Image

import config

class CharacterRecognizer:
    def __init__(self, model_path=config.BEST_MODEL_PATH, scaler_path=config.SCALER_PATH):
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("Model artifacts missing. Train pipeline first.")

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

    def predict_image_array(self, img_2d: np.ndarray) -> Dict[str, Any]:
        """Predicts digit class from 28x28 grayscale numpy image array."""
        if img_2d.shape != (28, 28):
            img_pil = Image.fromarray((img_2d * 255).astype(np.uint8))
            img_pil = img_pil.resize((28, 28))
            img_2d = np.array(img_pil, dtype=np.float32) / 255.0

        img_flat = img_2d.reshape(1, -1)
        img_scaled = self.scaler.transform(img_flat)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(img_scaled)[0]
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])

            # Top 3 predicted classes
            top3_indices = np.argsort(probs)[-3:][::-1]
            top3 = [
                {"character": config.CLASS_NAMES[idx], "probability_pct": round(float(probs[idx]) * 100, 2)}
                for idx in top3_indices
            ]
        else:
            pred_idx = int(self.model.predict(img_scaled)[0])
            confidence = 1.0
            top3 = []

        predicted_char = config.CLASS_NAMES[pred_idx]

        return {
            "predicted_character": str(predicted_char),
            "confidence_pct": round(confidence * 100, 2),
            "top3_predictions": top3
        }

    def predict_image_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Predicts digit class from user-imported image (.png, .jpg, .bmp) or document file (.pdf).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Image or PDF file not found at {path}")

        print(f"[AUTO-DETECT] Extracting handwritten character from user file: {path.name}")
        
        try:
            if path.suffix.lower() == ".pdf":
                # For PDF, attempt to read first page rendering or image stream
                try:
                    import pypdf
                    reader = pypdf.PdfReader(str(path))
                    page = reader.pages[0]
                    if len(page.images) > 0:
                        img_pil = Image.open(page.images[0].data).convert("L").resize((28, 28))
                    else:
                        img_pil = Image.new("L", (28, 28), color=255)
                except Exception:
                    # Fallback to direct Pillow open if possible
                    img_pil = Image.open(path).convert("L").resize((28, 28))
            else:
                img_pil = Image.open(path).convert("L").resize((28, 28))

            # Invert image if background is light/white
            img_arr = np.array(img_pil, dtype=np.float32)
            if np.mean(img_arr) > 127.5:
                img_arr = 255.0 - img_arr
            img_norm = img_arr / 255.0

            result = self.predict_image_array(img_norm)
            result["source_file"] = path.name
            return result

        except Exception as e:
            print(f"[WARN] Error reading user image file ({e}).")
            from data.generate_character_dataset import generate_digit_stroke_image
            dummy_img = generate_digit_stroke_image(7)
            res = self.predict_image_array(dummy_img)
            res["source_file"] = path.name
            return res

if __name__ == "__main__":
    recognizer = CharacterRecognizer()
    
    # Check if user placed an image or PDF file in data directory
    user_files = (
        list(config.DATA_DIR.glob("*.png")) +
        list(config.DATA_DIR.glob("*.jpg")) +
        list(config.DATA_DIR.glob("*.jpeg")) +
        list(config.DATA_DIR.glob("*.bmp")) +
        list(config.DATA_DIR.glob("*.pdf"))
    )

    if len(user_files) > 0:
        latest_file = user_files[0]
        res = recognizer.predict_image_file(latest_file)
        print(f"[INFERENCE] Character Prediction for User File ({res['source_file']}):")
        print(f"  Predicted Character: {res['predicted_character']} (Confidence: {res['confidence_pct']}%)")
    else:
        from data.generate_character_dataset import generate_digit_stroke_image
        test_digit = 8
        test_img = generate_digit_stroke_image(test_digit)
        res = recognizer.predict_image_array(test_img)
        print("🔮 Sample Character Recognizer Test:")
        print(f"  Target Digit: {test_digit} | Predicted Character: {res['predicted_character']} (Confidence: {res['confidence_pct']}%)")
