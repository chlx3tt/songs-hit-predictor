# Decoding Hit Songs.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("viridis")

########### Loading the Spotify dataset
print("LoadingSpotify Dataset 1921-2020, 600k+ Tracks ")
import os
dataset_path = 'data/tracks.csv'
df = pd.read_csv(dataset_path)

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}") ## this is the first 10 columns

########### Cleaning time!
print("Cleaning the dataset...")
print(f"Are there any missing values?\n{df.isnull().sum()}")
df_cleaned = df.dropna(subset=['popularity', 'duration_ms', 'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'])
print(f"Cleaned dataset shape: {df_cleaned.shape}")


########### Exploratory Data Analysis Time!
print("Creating visuals")
# Making images directory
os.makedirs('images', exist_ok=True)
# Popularity distribution
figure, axes = plt.subplots(2, 3, figsize=(15, 10))
figure.suptitle('Key Distributions', fontsize=16)

axes[0, 0].hist(df_cleaned['popularity'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Popularity Distribution')
axes[0, 0].set_xlabel('Popularity (0-100)')
axes[0, 0].set_ylabel('Count')

# Feature distributions
feature_cols = ['danceability', 'energy', 'valence', 'acousticness']
for idx, col in enumerate(feature_cols[:2]):
    if col in df_cleaned.columns:
        axes[0, idx+1].hist(df_cleaned[col], bins=30, edgecolor='black', alpha=0.7)
        axes[0, idx+1].set_title(f'{col.capitalize()} Distribution')
        axes[0, idx+1].set_xlabel(col)

# Correlation heatmap
numeric_cols = ['popularity', 'danceability', 'energy', 'loudness', 'valence', 
                'acousticness', 'instrumentalness', 'tempo']
available_cols = [col for col in numeric_cols if col in df_cleaned.columns]
corr_matrix = df_cleaned[available_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=axes[1, 1])
axes[1, 1].set_title('Feature Correlations')

# Popular vs unpopular comparison
df_cleaned['popularity_category'] = pd.cut(df_cleaned['popularity'], 
                                           bins=[0, 30, 70, 100], 
                                           labels=['Low', 'Medium', 'High'])
pop_features = ['danceability', 'energy', 'valence']
pop_available = [f for f in pop_features if f in df_cleaned.columns]
if pop_available:
    df_melt = df_cleaned.melt(id_vars=['popularity_category'], 
                            value_vars=pop_available,
                            var_name='Feature', value_name='Value')
    sns.boxplot(data=df_melt, x='Feature', y='Value', hue='popularity_category', ax=axes[1, 0])
    axes[1, 0].set_title('Features by Popularity Level')
    axes[1, 0].legend(loc='upper right')

# Trend over years
if 'year' in df_cleaned.columns:
    yearly_avg = df_cleaned.groupby('year')[['popularity', 'danceability', 'energy']].mean()
    yearly_avg.plot(ax=axes[1, 2])
    axes[1, 2].set_title('Trends Over Years')
    axes[1, 2].set_xlabel('Year')

plt.tight_layout()
plt.savefig('images/eda_overview.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. Advanced: Features vs Popularity scatter plots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('How Audio Features Affect Popularity', fontsize=16)

scatter_features = ['danceability', 'energy', 'valence', 'acousticness', 'loudness', 'tempo']
available_scatter = [f for f in scatter_features if f in df_cleaned.columns]

for idx, feature in enumerate(available_scatter[:6]):
    row, col = idx // 3, idx % 3
    sample_df = df_cleaned.sample(min(5000, len(df_cleaned)))  # Sample for performance
    axes[row, col].scatter(sample_df[feature], sample_df['popularity'], 
                          alpha=0.3, s=10, c=sample_df['energy'] if 'energy' in df_cleaned.columns else 'blue')
    axes[row, col].set_xlabel(feature)
    axes[row, col].set_ylabel('Popularity')
    # Add trend line
    z = np.polyfit(sample_df[feature], sample_df['popularity'], 1)
    p = np.poly1d(z)
    axes[row, col].plot(sample_df[feature].sort_values(), 
                       p(sample_df[feature].sort_values()), 
                       "r-", linewidth=2)

plt.tight_layout()
plt.savefig('images/features_vs_popularity.png', dpi=150, bbox_inches='tight')
plt.close()

########### Predictive Modeling Time!
print("Building popularity prediction models...")

# Prepare features for ML
feature_columns = ['danceability', 'energy', 'loudness', 'valence', 
                   'acousticness', 'instrumentalness', 'tempo']

# Add duration if available
if 'duration_min' in df_cleaned.columns:
    feature_columns.append('duration_min')

# Keep only available columns
feature_columns = [col for col in feature_columns if col in df_cleaned.columns]
print(f"Using features: {feature_columns}")

# Prepare X and y
X = df_cleaned[feature_columns].copy()
y = df_cleaned['popularity']

# Handle any remaining missing values
X = X.fillna(X.mean())

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train multiple models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
    
    results[name] = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'CV_R2_mean': cv_scores.mean(),
        'CV_R2_std': cv_scores.std(),
        'model': model
    }
    
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE: {mae:.2f}")
    print(f"  R² Score: {r2:.3f}")
    print(f"  Cross-validation R²: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")

########### Feature importance 
print("\n Calculating feature importance...")

best_model_name = max(results, key=lambda x: results[x]['R2'])
best_model = results[best_model_name]['model']

if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title(f'Feature Importance ({best_model_name})', fontsize=14)
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_columns[i] for i in indices], rotation=45)
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.tight_layout()
    plt.savefig('images/feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\nFeature importance ranking:")
    for i in range(len(importances)):
        print(f"  {i+1}. {feature_columns[indices[i]]}: {importances[indices[i]]:.3f}")

########### This is the predictor function for new songs
def predict_song_popularity(features_dict, model=best_model, scaler=scaler):
    """
    Predict popularity for a new song
    
    Parameters:
    features_dict: dict with feature names and values
    Example:
    {
        'danceability': 0.75,
        'energy': 0.82,
        'loudness': -5.5,
        'valence': 0.65,
        'acousticness': 0.25,
        'instrumentalness': 0.01,
        'tempo': 120,
        'duration_min': 3.5
    }
    """
    # Create dataframe with required features
    input_df = pd.DataFrame([features_dict])
    
    # Ensure all required features exist
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = X[col].mean()  # Use mean value if missing
    
    # Select and order features
    input_df = input_df[feature_columns]
    
    # Scale
    input_scaled = scaler.transform(input_df)
    
    # Predict
    popularity = model.predict(input_scaled)[0]
    
    # Clip to 0-100 range
    popularity = max(0, min(100, popularity))
    
    return popularity

# Predicting popularity using sample songs
print("\n Exercise: Predicting popularity for sample songs...")

# Example 1: A dance-pop hit
example_song1 = {
    'danceability': 0.85,
    'energy': 0.90,
    'loudness': -3.5,
    'valence': 0.80,
    'acousticness': 0.10,
    'instrumentalness': 0.05,
    'tempo': 128,
    'duration_min': 3.2
}
pred1 = predict_song_popularity(example_song1)
print(f"\n Pop song (high energy, danceable):")
print(f"   Predicted popularity: {pred1:.1f}/100")

# Example 2: A classical/acoustic piece
example_song2 = {
    'danceability': 0.25,
    'energy': 0.30,
    'loudness': -15.0,
    'valence': 0.40,
    'acousticness': 0.95,
    'instrumentalness': 0.90,
    'tempo': 80,
    'duration_min': 4.5
}
pred2 = predict_song_popularity(example_song2)
print(f"\n Classical song (acoustic, low energy):")
print(f"   Predicted popularity: {pred2:.1f}/100")

########### Summary of findings
print("\n" + "="*50)
print(" Summary of Findings ")
print("="*50)
print(f"\n Data Analysis Complete!")
print(f"   - Analyzed {len(df_cleaned):,} songs")
print(f"   - Features used: {len(feature_columns)}")

print(f"\n Best Prediction Model: {best_model_name}")
print(f"   - R² Score: {results[best_model_name]['R2']:.3f}")
print(f"   - RMSE: {results[best_model_name]['RMSE']:.2f} points")

if 'feature_importances_' in dir(best_model):
    top_feature = feature_columns[indices[0]]
    print(f"\n Most Important Feature: {top_feature}")

print(f"\n Visualizations saved to 'images/' folder")
print("\n You can now use predict_song_popularity() for new songs!")

# Optional: Save the model for later use
import joblib
joblib.dump(best_model, 'music_popularity_model.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')
print("\n Model saved as 'music_popularity_model.pkl'")


