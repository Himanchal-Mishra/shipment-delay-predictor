# 🚚 Shipment Delay Predictor

An end-to-end machine learning project that predicts shipment delivery delays for e-commerce logistics operations using XGBoost and SHAP explainability.

The project combines:
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Machine Learning Modeling
- Explainable AI (SHAP)
- Interactive Streamlit Dashboard

to help supply chain teams proactively identify high-risk shipments and understand the operational drivers behind delivery delays.

---

# 📌 Problem Statement

E-commerce companies often face operational challenges due to delayed deliveries, leading to:
- Reduced customer satisfaction
- Increased return/refund costs
- Lower operational efficiency
- Loss of customer trust

This project aims to:
1. Predict whether a shipment will be delayed
2. Identify the major operational factors causing delays
3. Provide interpretable insights using SHAP explainability

---

# 📊 Dataset

- **Source:** Kaggle — E-Commerce Shipping Dataset
- **Records:** 10,999 shipments
- **Features:** 12 original features
- **Target Variable:** `Reached.on.Time_Y.N`
  - `1 = Delayed`
  - `0 = On Time`

### Target Distribution
- **Delayed Shipments:** ~60%
- **On-Time Deliveries:** ~40%

---

# 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Programming | Python |
| Data Processing | pandas, numpy |
| Visualization | matplotlib, seaborn, plotly |
| Machine Learning | scikit-learn, xgboost |
| Explainability | shap |
| Dashboard | streamlit |
| Model Serialization | joblib |

---

# ⚙️ Feature Engineering

Several engineered features were created to improve predictive performance and business interpretability.

### Engineered Features
- `Discount_to_Weight_Ratio`
- `Cost_per_Gram`
- `Weight_Bucket`
- `Discount_Category`
- `Customer_Value_Segment`
- `Shipment_Risk_Flag`

These features helped capture operational shipment patterns that were not directly visible in the raw dataset.

---

# 📁 Project Structure

```bash
shipment-delay-predictor/
│
├── data/
│   ├── ecommerce_shipping.csv              # Raw dataset but not included in the repo
│   └── processed_data.csv                  # Cleaned & feature-engineered dataset is included in the repo
│
├── notebooks/
│   ├── 01_EDA.ipynb                        # Exploratory Data Analysis
│   ├── 02_Feature_Engineering.ipynb        # Feature engineering & preprocessing
│   ├── 03_Model_Building.ipynb             # Model training & evaluation
│   └── 04_SHAP.ipynb                       # SHAP explainability analysis
│
├── screenshots/
│   ├── 01_overview_dashboard.png
│   ├── 02_eda_charts.png
│   ├── 03_predict_shipment.png
│   ├── 04_shap_insights.png
│   ├── shap_bar.png
│   ├── shap_beeswarm.png
│   └── shap_dependence.png
│
├── src/
│   ├── preprocess.py                       # Data preprocessing pipeline
│   ├── train.py                            # Model training script
│   ├── evaluate.py                         # Model evaluation metrics
│   └── predict.py                          # Prediction utility functions
│
├── models/
│   ├── xgb_model.pkl                       # Final XGBoost model
│   └── rf_model.pkl                        # Random Forest baseline model ( not included in the repo )
│
├── dashboard/
│   └── app.py                              # Streamlit dashboard application
│
├── requirements.txt                        # Project dependencies
├── README.md                               # Project documentation
└── .gitignore                              # Ignored files/folders
```

---

# 🔍 Exploratory Data Analysis (EDA)

Key findings from exploratory analysis:

### 1. Warehouse Performance
Warehouse Block B showed the highest delay percentage (~60.2%), while Block A showed the lowest (~58.6%). However, variation across warehouse blocks was relatively small, suggesting delays are broadly distributed across warehouse operations.

### 2. Shipment Mode Analysis
Flight, Road, and Ship shipment modes showed very similar delay percentages (~58.8%–60.2%), indicating shipment mode alone is not a major delay driver.

### 3. Weight-Based Delay Patterns
Packages within the 2k–4k gms range showed exceptionally high delay concentration, identifying this segment as a major operational risk zone.

Heavier shipments (>4kg) showed comparatively lower delay rates, suggesting possible prioritization or improved handling efficiency.

### 4. Correlation Insights
- `Discount_offered` showed the strongest positive relationship with delays
- `Weight_in_gms` showed a moderate negative relationship with delays
- `Customer_rating` showed minimal correlation with shipment performance

### 5. Customer Behavior
Prior purchase history did not show a stable trend with shipment delays, indicating that customer loyalty alone is not a strong predictor of delivery performance.

---

# 🤖 Machine Learning Models

Multiple machine learning models were trained and evaluated.

| Model | Accuracy | F1 Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | 62.6% | 0.678 | 0.618 |
| Random Forest | 65.6% | 0.679 | 0.668 |
| **XGBoost** | **68.0%** | **0.665** | **0.716** |

### Final Selected Model
✅ **XGBoost** was selected as the final production model due to its superior ROC-AUC performance and better handling of non-linear relationships.

---

# 🧠 SHAP Explainability Analysis

SHAP (SHapley Additive Explanations) was used to interpret model predictions and understand the operational drivers behind shipment delays.

### SHAP Insights
- Higher discounts significantly increased delay probability
- Mid-weight shipments contributed strongly to delays
- Shipment mode had relatively low predictive importance
- Engineered features such as `Cost_per_Gram` ranked among top contributors

SHAP analysis improves model transparency and enables supply chain managers to make data-driven operational decisions.

> Dataset is from Kaggle. Processed data and model are included in repo.
> Dashboard is ready to run directly!

---

# 📸 Dashboard Screenshots

## Overview Dashboard
![Overview](screenshots/01_overview_dashboard.png)

## EDA Charts
![EDA](screenshots/02_eda_charts.png)

## Predict Shipment Delay
![Predict](screenshots/03_predict_shipment.png)

## SHAP Explainability Dashboard
![SHAP](screenshots/04_shap_insights.png)

---

## 🚀 How to Run the Project

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/shipment-delay-predictor.git
cd shipment-delay-predictor
```

## 2. Create Virtual Environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### Mac / Linux
```bash
source venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Run Streamlit Dashboard

```bash
cd dashboard
streamlit run app.py
```

> **Note:** Dataset and models are included in the repo. 
> No additional setup needed — dashboard is ready to run!
---

# 💼 Business Impact

Developed an XGBoost-based shipment delay prediction system with SHAP explainability to identify high-risk shipments before dispatch.

The solution highlighted:
- Discount strategy
- Shipment weight
- Operational shipment patterns

as major contributors to delivery delays across 11K+ e-commerce orders.

This enables logistics teams to proactively monitor high-risk shipments and optimize supply chain operations.

---

# 📝 Resume Bullet

> Built an end-to-end shipment delay prediction system using XGBoost and SHAP explainability, achieving 0.716 ROC-AUC on 11K+ e-commerce shipments and deploying an interactive Streamlit dashboard to identify major operational delay drivers.

---

# 👨‍💻 Author

**Himanchal Mishra**

- 💼 LinkedIn: https://www.linkedin.com/in/himanchal-mishra/
- 🐙 GitHub: https://github.com/Himanchal-Mishra

---

# 📄 License

This project is licensed under the MIT License.

---

⭐ If you found this project useful, feel free to star the repository.
