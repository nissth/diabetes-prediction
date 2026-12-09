import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

class DiabetesModelTrainer:
    def __init__(self, csv_path: str, artifact_dir: str = "artifacts"):
        self.csv_path = csv_path
        self.artifact_dir = artifact_dir
        self.feature_columns = [
            "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
            "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
            "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
            "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
        ]
        self.scaler = StandardScaler()
        self.selector = SelectKBest(score_func=f_classif, k=20)
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            criterion="entropy",
            class_weight="balanced",
            random_state=0,
            n_jobs=-1
        )

    def load_and_split(self):
        datas = pd.read_csv(self.csv_path)
        definitive = datas[self.feature_columns]
        target = datas.iloc[:, 0]
        return train_test_split(
            definitive, target, test_size=0.33, random_state=0
        )

    def train(self):
        x_train, x_test, y_train, y_test = self.load_and_split()

        x_train_scaled = self.scaler.fit_transform(x_train)
        x_test_scaled = self.scaler.transform(x_test)

        x_train_selected = self.selector.fit_transform(x_train_scaled, y_train)
        x_test_selected = self.selector.transform(x_test_scaled)

        self.model.fit(x_train_selected, y_train)

        preds = self.model.predict(x_test_selected)

        # Confusion Matrix
        os.makedirs(self.artifact_dir, exist_ok=True)

        fig, ax = plt.subplots(figsize=(6, 5))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            preds,
            display_labels=["No Diabetes", "Diabetes"], cmap="Blues", values_format="d", ax=ax)
        plt.title("Confusion Matrix - Balanced Random Forest")
        plt.tight_layout()
        plt.savefig(os.path.join(self.artifact_dir, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
        plt.show(block=False)

        print(f"Accuracy : {accuracy_score(y_test, preds):.4f}")
        print(f"Precision: {precision_score(y_test, preds, pos_label=1):.4f}")
        print(f"Recall   : {recall_score(y_test, preds, pos_label=1):.4f}")
        print(f"F1-Score : {f1_score(y_test, preds, pos_label=1):.4f}")

    def save_artifacts(self):
        os.makedirs(self.artifact_dir, exist_ok=True)
        joblib.dump(self.scaler, os.path.join(self.artifact_dir, "scaler.joblib"))
        joblib.dump(self.selector, os.path.join(self.artifact_dir, "selector.joblib"))
        joblib.dump(self.model, os.path.join(self.artifact_dir, "diabetes_model.joblib"))
        print(f"Model ve ön işleme nesneleri '{self.artifact_dir}/' klasörüne kaydedildi.")


if __name__ == "__main__":
    trainer = DiabetesModelTrainer("diabetes_binary_health_indicators_BRFSS2015.csv")
    trainer.train()
    trainer.save_artifacts()
