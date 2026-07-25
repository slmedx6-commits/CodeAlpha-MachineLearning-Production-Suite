"""
Master Execution Entry Point for Task 2: Speech Emotion Recognition
Runs feature extraction, model tuning, evaluation, plot generation, and audio inference.
"""

import sys
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.data_preprocessing import load_speech_data, EmotionDataPreprocessor
from src.train_model import EmotionModelTrainer
from src.evaluate_model import EmotionEvaluator
from src.predict import EmotionPredictor

def main():
    print("==========================================================")
    print(" CODEALPHA TASK 2: SPEECH EMOTION RECOGNITION PIPELINE")
    print("==========================================================")

    # 1. Load Audio Feature Data
    df = load_speech_data(config.DATASET_PATH)
    print(f"[DATA] Speech Feature Dataset Loaded: {df.shape[0]} samples, {df.shape[1]} features/cols.")

    # 2. Preprocess & Stratified Split
    preprocessor = EmotionDataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform_data(df)

    # 3. Model Training & Cross Validation Tuning
    trainer = EmotionModelTrainer()
    tuning_results = trainer.train_and_tune(X_train, y_train)

    # 4. Evaluation & Diagnostic Figure Output
    evaluator = EmotionEvaluator(class_names=list(preprocessor.label_encoder.classes_))
    champion_model = trainer.best_model

    champion_metrics = evaluator.evaluate_model(
        champion_model, X_test, y_test, model_name=trainer.best_model_name
    )

    print("\n[PLOTS] Generating Publication Figures...")
    evaluator.plot_confusion_matrix(
        champion_model, X_test, y_test, save_path=config.PLOTS_DIR / "confusion_matrix.png"
    )
    evaluator.plot_per_emotion_f1(
        champion_metrics, save_path=config.PLOTS_DIR / "per_emotion_metrics.png"
    )

    evaluator.save_reports(champion_metrics, tuning_results, champion_model, X_test, y_test)

    # 5. Real-Time Audio Signal Inference Verification
    print("\n[INFERENCE] Testing Real-Time Audio Signal Emotion Inference...")
    predictor = EmotionPredictor()
    
    audio_files = list(config.DATA_DIR.glob("*.wav")) + list(config.DATA_DIR.glob("*.mp3")) + list(config.DATA_DIR.glob("*.flac"))
    if len(audio_files) > 0:
        latest_audio = audio_files[0]
        result = predictor.predict_audio_file(latest_audio)
        print(f"  User Audio File: {result['source_file']} -> Predicted Emotion: {result['predicted_emotion']} (Confidence: {result['confidence_pct']}%)")
    else:
        import numpy as np
        t = np.linspace(0, config.DURATION, int(config.SAMPLE_RATE * config.DURATION))
        test_signal = 0.8 * np.sin(2 * np.pi * 280 * t) + 0.1 * np.random.randn(len(t))
        result = predictor.predict_audio_signal(test_signal)
        print(f"  Sample Audio Signal -> Predicted Emotion: {result['predicted_emotion']} (Confidence: {result['confidence_pct']}%)")

    print("\n[SUCCESS] Task 2 Pipeline Execution Completed Successfully!")

if __name__ == "__main__":
    main()
