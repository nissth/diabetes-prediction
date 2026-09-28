## Diabetes Prediction

A machine learning project that predicts diabetes risk using the **BRFSS 2015** health indicators dataset from the CDC.

## Dataset

- **File:** `diabetes_binary_health_indicators_BRFSS2015.csv`
- **Source:** [CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015](https://www.cdc.gov/brfss/)
- **Target column:** `Diabetes_binary` — binary classification (0 = No diabetes, 1 = Diabetes/Prediabetes)

## Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Data visualization |
| `scikit-learn` | ML models and train/test split |

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/diabetes-prediction.git
cd diabetes-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

- **Windows:**
  ```bash
  .venv\Scripts\activate
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the project

```bash
python main.py
```

##  License

This project is open source. Feel free to use and modify it.
