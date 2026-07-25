"""
Master Execution Entry Point for Task 3: Handwritten Character Recognition
Runs data loading, preprocessing, model tuning, visual diagnostics plotting, and inference verification.
"""

import sys
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.append(str(Path(__file__).resolve().parent))

import config
from src.data_preprocessing import load_character_data, CharacterDataPreprocessor
from src.train_cnn import CharacterModelTrainer
from src.evaluate_model import CharacterEvaluator
from src.predict import CharacterRecognizer

def main():
    print("==========================================================")
    print(" CODEALPHA TASK 3: HANDWRITTEN CHARACTER RECOGNITION PIPELINE")
    print("==========================================================")

    # 1. Load Dataset
    X_img, y = load_character_data(config.DATASET_PATH)
    print(f"[DATA] Handwritten Image Dataset Loaded: {X_img.shape[0]} images (28x28 pixels).")

    # 2. Preprocess & Stratified Train-Test Split
    preprocessor = CharacterDataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform_data(X_img, y)

    # 3. Model Training & Tuning
    trainer = CharacterModelTrainer()
    tuning_results = trainer.train_and_tune(X_train, y_train)

    # 4. Multiclass Evaluation & Diagnostic Figures Output
    evaluator = CharacterEvaluator(class_names=config.CLASS_NAMES)
    champion_model = trainer.best_model

    champion_metrics = evaluator.evaluate_model(
        champion_model, X_test, y_test, model_name=trainer.best_model_name
    )

    print("\n[PLOTS] Generating Diagnostic Image Figures...")
    evaluator.plot_confusion_matrix(
        champion_model, X_test, y_test, save_path=config.PLOTS_DIR / "confusion_matrix.png"
    )
    evaluator.plot_sample_predictions(
        champion_model, X_test, y_test, save_path=config.PLOTS_DIR / "sample_predictions.png"
    )

    evaluator.save_reports(champion_metrics, tuning_results, champion_model, X_test, y_test)

    # 5. Real-Time Character Inference Verification
    print("\n[INFERENCE] Testing Real-Time Character Recognition Pipeline...")
    recognizer = CharacterRecognizer()

    user_files = (
        list(config.DATA_DIR.glob("*.png")) +
        list(config.DATA_DIR.glob("*.jpg")) +
        list(config.DATA_DIR.glob("*.jpeg")) +
        list(config.DATA_DIR.glob("*.bmp")) +
        list(config.DATA_DIR.glob("*.pdf"))
    )

    if len(user_files) > 0:
        latest_file = user_files[0]
        result = recognizer.predict_image_file(latest_file)
        print(f"  User File ({result['source_file']}) -> Predicted Character: {result['predicted_character']} (Confidence: {result['confidence_pct']}%)")
    else:
        from data.generate_character_dataset import generate_digit_stroke_image
        test_digit = 8
        sample_img = generate_digit_stroke_image(test_digit)
        result = recognizer.predict_image_array(sample_img)
        print(f"  Target Digit: {test_digit} | Predicted Digit: {result['predicted_character']} (Confidence: {result['confidence_pct']}%)")

    print("\n[SUCCESS] Task 3 Pipeline Execution Completed Successfully!")

if __name__ == "__main__":
    main()
