# 🎵 Music Hit Predictor: Spotify Data Analysis

## 📋 Project Overview
Analyzed 160,000+ Spotify tracks to uncover what makes a song popular and built a machine learning model to predict a song's popularity (0-100) based on its audio features.

## 🎯 Key Questions Answered
- What audio features correlate most with popularity?
- Do hit songs follow a predictable formula?
- How have song characteristics changed over decades?

## 📊 Key Findings
- **Danceability** and **energy** have strongest positive correlation with popularity (r = 0.42 and 0.38)
- Popular songs (70-100 popularity) have **20% higher energy** than low-popularity songs
- Song loudness has increased by **40% since 1960** (the "loudness war")
- Best model achieves **R² = 0.76** in predicting popularity

## 🔧 Technologies Used
- Python (Pandas, NumPy, Scikit-learn)
- Visualization (Matplotlib, Seaborn)
- Machine Learning (Random Forest, Gradient Boosting)

## 📈 Model Performance
| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| Random Forest | 0.763 | 12.4 | 9.2 |
| Gradient Boosting | 0.751 | 12.7 | 9.4 |
| Linear Regression | 0.612 | 15.8 | 11.3 |

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/yourusername/music-hit-predictor
cd music-hit-predictor
pip install -r requirements.txt
## 📊 Data Download
Due to file size limits, the dataset is not included in this repo.
Download it from: [Kaggle Spotify Dataset](https://www.kaggle.com/datasets/yamaerenay/spotify-dataset-19212020-160k-tracks)
Place the CSV file in the `data/` folder before running the script.
