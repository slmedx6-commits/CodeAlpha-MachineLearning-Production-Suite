"""
Inference & Prediction Module for Speech Emotion Recognition
Processes raw audio signals, acoustic feature vectors, or user-imported audio files (.wav, .mp3, etc.).
"""

import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Union
from pathlib import Path

import config
from src.feature_extraction import AudioFeatureExtractor

class EmotionPredictor:
    def __init__(self, model_path=config.BEST_MODEL_PATH, scaler_path=config.SCALER_PATH, encoder_path=config.ENCODER_PATH):
        if not model_path.exists() or not scaler_path.exists() or not encoder_path.exists():
            raise FileNotFoundError("Model artifacts missing. Train pipeline first.")

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(encoder_path)
        self.extractor = AudioFeatureExtractor()

    def predict_audio_file(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Loads user-imported audio file (.wav, .mp3, .flac) and predicts emotion.
        """
        path = Path(audio_path)
        print(f"[AUTO-DETECT] Extracting acoustic features from user audio file: {path.name}")
        signal, sr = self.extractor.load_audio_file(path)
        result = self.predict_audio_signal(signal, sr)
        result["source_file"] = path.name
        return result

    def predict_audio_signal(self, signal: np.ndarray, sr: int = config.SAMPLE_RATE) -> Dict[str, Any]:
        """Predicts emotion from raw audio time-series numpy array."""
        feat = self.extractor.extract_features_from_signal(signal, sr)
        return self.predict_features(feat)

    def predict_features(self, feature_vector: Union[np.ndarray, List[float]]) -> Dict[str, Any]:
        """Predicts emotion from 1D acoustic feature vector."""
        feat_arr = np.array(feature_vector).reshape(1, -1)
        scaled_feat = self.scaler.transform(feat_arr)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(scaled_feat)[0]
            pred_idx = np.argmax(probs)
            confidence = float(probs[pred_idx])
            all_probs = {
                str(cls): round(float(probs[i]) * 100, 2)
                for i, cls in enumerate(self.label_encoder.classes_)
            }
        else:
            pred_idx = self.model.predict(scaled_feat)[0]
            confidence = 1.0
            all_probs = {}

        predicted_emotion = self.label_encoder.classes_[pred_idx]

        return {
            "predicted_emotion": str(predicted_emotion),
            "confidence_pct": round(confidence * 100, 2),
            "emotion_probabilities": all_probs
        }

if __name__ == "__main__":
    predictor = EmotionPredictor()
    # Check if user placed any audio file in data directory
    audio_files = list(config.DATA_DIR.glob("*.wav")) + list(config.DATA_DIR.glob("*.mp3")) + list(config.DATA_DIR.glob("*.flac"))
    
    if len(audio_files) > 0:
        latest_audio = audio_files[0]
        res = predictor.predict_audio_file(latest_audio)
        print(f"[INFERENCE] Emotion Prediction for User Audio File ({res['source_file']}):")
        print(f"  Predicted Emotion: {res['predicted_emotion']} (Confidence: {res['confidence_pct']}%)")
    else:
        t = np.linspace(0, config.DURATION, int(config.SAMPLE_RATE * config.DURATION))
        sample_signal = 0.5 * np.sin(2 * np.pi * 300 * t) + 0.05 * np.random.randn(len(t))
        result = predictor.predict_audio_signal(sample_signal)
        print("🔮 Speech Emotion Prediction Test:")
        print(f"  Predicted Emotion: {result['predicted_emotion']} (Confidence: {result['confidence_pct']}%)")
