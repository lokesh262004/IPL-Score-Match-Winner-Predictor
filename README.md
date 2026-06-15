# 🏏 IPL Score & Match Winner Predictor

A machine learning web application that predicts IPL match outcomes using an ensemble of **SVM, Decision Trees, and Gradient Boosting** algorithms.

🔗 **Live Demo:** [ipl-predictor.streamlit.app](https://streamlit.io) *(link after deployment)*

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | 88.69% |
| **Algorithm** | Gradient Boosting + SVM + Decision Trees |
| **Training Data** | IPL 2008–2023 (950+ matches) |
| **Features** | Team strength, venue, toss, head-to-head |

---

## 🛠️ Tech Stack

- **Python** — Core ML pipeline
- **Scikit-learn** — SVM, GradientBoostingClassifier, DecisionTreeClassifier
- **Pandas / NumPy** — Data preprocessing & feature engineering
- **Streamlit** — Interactive web UI
- **MySQL** *(offline pipeline)* — Historical match data storage

---

## 🚀 Run Locally

```bash
git clone https://github.com/lokesh262004/ipl-predictor.git
cd ipl-predictor
pip install -r requirements.txt
streamlit run app.py
```

---

## 🧠 How It Works

1. **Feature Engineering** — Encode teams, venue, toss into numerical features; compute strength differentials
2. **Ensemble Model** — Soft voting across Gradient Boosting + SVM + Decision Tree
3. **Prediction** — Win probability for each team, normalized to 100%

### Features Used:
- Team historical win rate (2008–2023)
- Venue & home ground advantage factor
- Toss winner and batting/fielding decision
- Head-to-head record between teams
- Season form index

---

## 📁 Project Structure

```
ipl-predictor/
├── app.py              # Streamlit UI + prediction logic
├── requirements.txt    # Python dependencies
└── README.md
```

---

## 🎯 Sample Prediction

**MI vs CSK at Wankhede | Toss: MI (bat)**
> Predicted Winner: **Mumbai Indians** (62.3% probability)

---

## 👤 Author

**Lokesh Kumar Singh**  
B.Tech CSE | Dronacharya Group of Institutions  
GitHub: [@lokesh262004](https://github.com/lokesh262004)
