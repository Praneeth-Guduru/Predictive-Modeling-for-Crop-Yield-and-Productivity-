from flask import Flask, render_template, request, jsonify, session, send_file, redirect
import pandas as pd
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import joblib
from database import db
from functools import wraps
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

# Dataset paths
RAW_DATASET_PATH = "crop_yield_india.csv"  # Download from Kaggle and rename to this
PROCESSED_DATASET_PATH = "processed_crop_data.csv"
MODELS_PATH = "trained_models.pkl"

# =====================================================
# DATASET PROCESSING FOR REAL DATA
# =====================================================
def process_real_dataset():
    """
    Process the Crop Yield in Indian States dataset from Kaggle
    Dataset: https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset
    """
    try:
        print("📊 Loading real crop yield dataset from Kaggle...")
        
        # Read the raw dataset
        df_raw = pd.read_csv(RAW_DATASET_PATH)
        
        print(f"✅ Loaded {len(df_raw)} records")
        print(f"📋 Columns: {df_raw.columns.tolist()}")
        
        # Clean column names (remove extra spaces and standardize)
        df_raw.columns = df_raw.columns.str.strip().str.replace(' ', '_')
        
        # Standardize column names (handle different possible variations)
        column_mapping = {
            'crop': 'Crop',
            'state': 'State',
            'year': 'Year',
            'season': 'Season',
            'area': 'Area',
            'production': 'Production',
            'yield': 'Yield',
            'crop_year': 'Year',
            'state_name': 'State'
        }
        
        # Rename columns to standard format
        df_raw.rename(columns=lambda x: column_mapping.get(x.lower(), x), inplace=True)
        
        # Filter for specific crops that match your UI
        main_crops = ['Rice', 'Wheat', 'Cotton', 'Bajra', 'Maize', 'Sugarcane', 
                      'Jowar', 'Ragi', 'Cotton(lint)', 'Paddy']
        
        # ✅ MODIFIED: Updated Crop Mapping to keep Maize, Sugarcane, Bajra separate
        crop_mapping = {
            'Rice': 'Rice',
            'Paddy': 'Rice',
            'Wheat': 'Wheat',
            'Cotton': 'Cotton',
            'Cotton(lint)': 'Cotton',
            'Sugarcane': 'Sugarcane', # Kept separate
            'Maize': 'Maize',         # Kept separate
            'Bajra': 'Bajra',         # Kept separate
            'Jowar': 'Wheat',         # Maps to Wheat (similar)
            'Ragi': 'Rice'            # Maps to Rice (similar)
        }
        
        # Check which column contains crop info
        crop_col = None
        for col in ['Crop', 'crop_name', 'Crop_Name']:
            if col in df_raw.columns:
                crop_col = col
                break
        
        if crop_col is None:
            raise ValueError("Could not find crop column in dataset")
        
        # Filter for crops we can map
        df_filtered = df_raw[df_raw[crop_col].isin(main_crops)].copy()
        
        if len(df_filtered) == 0:
            # Try case-insensitive matching
            df_raw[crop_col] = df_raw[crop_col].str.strip().str.title()
            df_filtered = df_raw[df_raw[crop_col].isin(main_crops)].copy()
        
        # Map crop names to your categories
        df_filtered['Crop_Type'] = df_filtered[crop_col].map(crop_mapping)
        df_filtered = df_filtered.dropna(subset=['Crop_Type'])
        
        # Handle Season column
        season_col = None
        for col in ['Season', 'season', 'Cropping_Season']:
            if col in df_filtered.columns:
                season_col = col
                break
        
        if season_col:
            season_mapping = {
                'Kharif': 'Kharif',
                'Rabi': 'Rabi',
                'Zaid': 'Zaid',
                'Summer': 'Zaid',
                'Winter': 'Rabi',
                'Monsoon': 'Kharif',
                'Whole Year': 'Zaid',
                'Annual': 'Zaid',
                'Autumn': 'Kharif'
            }
            
            df_filtered['Season'] = df_filtered[season_col].map(season_mapping)
            df_filtered = df_filtered.dropna(subset=['Season'])
        else:
            df_filtered['Season'] = np.random.choice(['Kharif', 'Rabi', 'Zaid'], len(df_filtered))
        
        # Check if Yield column exists
        yield_col = None
        for col in ['Yield', 'yield', 'Yield_tons_per_hectare', 'crop_yield']:
            if col in df_filtered.columns:
                yield_col = col
                break
        
        if yield_col:
            df_filtered['Yield'] = pd.to_numeric(df_filtered[yield_col], errors='coerce')
        else:
            # Calculate Yield if Area and Production columns exist
            area_col = 'Area' if 'Area' in df_filtered.columns else 'area'
            prod_col = 'Production' if 'Production' in df_filtered.columns else 'production'
            
            if area_col in df_filtered.columns and prod_col in df_filtered.columns:
                df_filtered['Yield'] = pd.to_numeric(df_filtered[prod_col], errors='coerce') / pd.to_numeric(df_filtered[area_col], errors='coerce')
            else:
                raise ValueError("Could not find or calculate Yield")
        
        # Remove invalid values
        df_filtered = df_filtered.replace([np.inf, -np.inf], np.nan)
        df_filtered = df_filtered.dropna(subset=['Yield'])
        df_filtered = df_filtered[df_filtered['Yield'] > 0]
        
        # Remove outliers using IQR method
        Q1 = df_filtered['Yield'].quantile(0.25)
        Q3 = df_filtered['Yield'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        df_filtered = df_filtered[
            (df_filtered['Yield'] >= lower_bound) & 
            (df_filtered['Yield'] <= upper_bound)
        ]
        
        # Create features
        np.random.seed(42)
        n = len(df_filtered)
        
        # Get area if available, otherwise create it
        if 'Area' in df_filtered.columns:
            df_filtered['Farm_Area'] = pd.to_numeric(df_filtered['Area'], errors='coerce') / 100
            df_filtered['Farm_Area'] = df_filtered['Farm_Area'].clip(1, 50)
        else:
            df_filtered['Farm_Area'] = np.random.uniform(1, 50, n)
        
        # ✅ MODIFIED: Updated Feature Logic for new crops
        def assign_features(row):
            crop = row['Crop_Type']
            season = row['Season']
            
            # Fertilizer usage (kg)
            fert_base = {
                'Rice': 300, 
                'Wheat': 250, 
                'Cotton': 350,
                'Maize': 200,       # New
                'Sugarcane': 400,   # New
                'Bajra': 150        # New
            }
            fertilizer = fert_base.get(crop, 250) + np.random.uniform(-50, 100)
            
            # Pesticide usage (kg)
            pest_base = {
                'Rice': 15, 'Wheat': 10, 'Cotton': 30,
                'Maize': 10, 'Sugarcane': 20, 'Bajra': 5 # New
            }
            pesticide = pest_base.get(crop, 15) + np.random.uniform(-5, 10)
            
            # Water usage (liters)
            water_base = {
                'Rice': 7000, 
                'Wheat': 4000, 
                'Cotton': 5000,
                'Maize': 4500,      # New
                'Sugarcane': 12000, # New
                'Bajra': 2000       # New
            }
            season_factor = {'Kharif': 1.2, 'Rabi': 0.8, 'Zaid': 1.0}
            water = water_base.get(crop, 5000) * season_factor.get(season, 1.0)
            water += np.random.uniform(-1000, 2000)
            
            return pd.Series({
                'Fertilizer_Used': max(50, min(500, fertilizer)),
                'Pesticide_Used': max(5, min(50, pesticide)),
                'Water_Usage': max(1000, min(10000, water))
            })
        
        features = df_filtered.apply(assign_features, axis=1)
        df_filtered = pd.concat([df_filtered, features], axis=1)
        
        # Add Irrigation and Soil Type
        irrigation_choices = ['Drip', 'Manual', 'Flood']
        df_filtered['Irrigation_Type'] = np.random.choice(irrigation_choices, n, p=[0.3, 0.4, 0.3])
        
        soil_choices = ['Loamy', 'Sandy', 'Clay']
        df_filtered['Soil_Type'] = np.random.choice(soil_choices, n, p=[0.4, 0.3, 0.3])
        
        # Select final columns
        final_df = df_filtered[[
            'Farm_Area', 'Fertilizer_Used', 'Pesticide_Used', 'Water_Usage',
            'Crop_Type', 'Irrigation_Type', 'Soil_Type', 'Season', 'Yield'
        ]].copy()
        
        final_df = final_df.dropna()
        
        # Normalize Yield if necessary (simple scaling logic)
        if final_df['Yield'].max() > 100:
            final_df['Yield'] = final_df['Yield'] / 100
        
        if final_df['Yield'].max() < 1:
            final_df['Yield'] = final_df['Yield'] * 10
        
        # Save processed data
        final_df.to_csv(PROCESSED_DATASET_PATH, index=False)
        print(f"✅ Successfully processed {len(final_df)} records")
        
        return final_df
        
    except FileNotFoundError:
        print(f"\n⚠️ Real dataset not found at: {RAW_DATASET_PATH}")
        return generate_synthetic_dataset()
        
    except Exception as e:
        print(f"\n❌ Error processing real dataset: {e}")
        import traceback
        traceback.print_exc()
        return generate_synthetic_dataset()

# =====================================================
# SYNTHETIC DATASET (FALLBACK)
# =====================================================
def generate_synthetic_dataset(n=500):
    """Generate synthetic dataset as fallback"""
    print("🎲 Generating synthetic dataset...")
    
    np.random.seed(42)
    # ✅ MODIFIED: Added new crops to synthetic generator
    data = pd.DataFrame({
        "Farm_Area": np.random.uniform(1, 50, n),
        "Fertilizer_Used": np.random.uniform(50, 500, n),
        "Pesticide_Used": np.random.uniform(5, 50, n),
        "Water_Usage": np.random.uniform(1000, 10000, n),
        "Crop_Type": np.random.choice(["Wheat", "Rice", "Cotton", "Maize", "Sugarcane", "Bajra"], n),
        "Irrigation_Type": np.random.choice(["Drip", "Manual", "Flood"], n),
        "Soil_Type": np.random.choice(["Loamy", "Sandy", "Clay"], n),
        "Season": np.random.choice(["Kharif", "Rabi", "Zaid"], n)
    })
    
    base = (
        0.1 * data["Farm_Area"]
        + 0.015 * data["Fertilizer_Used"]
        + 0.0005 * data["Water_Usage"]
        - 0.05 * data["Pesticide_Used"]
    )
    
    # ✅ MODIFIED: Added yield logic for new crops
    data["Yield"] = (
        base
        + data["Crop_Type"].map({
            "Wheat": 2.5, "Rice": 3.0, "Cotton": 2.0,
            "Maize": 3.5, "Sugarcane": 8.0, "Bajra": 1.5
        })
        + data["Irrigation_Type"].map({"Drip": 1.5, "Manual": 1.0, "Flood": 0.8})
        + data["Soil_Type"].map({"Loamy": 1.4, "Clay": 1.1, "Sandy": 0.9})
        + np.random.normal(0, 1, n)
    )
    
    data.to_csv(PROCESSED_DATASET_PATH, index=False)
    return data

# =====================================================
# LOAD DATASET
# =====================================================
print("\n" + "="*60)
print("🌾 CROP YIELD PREDICTION SYSTEM - INITIALIZING")
print("="*60 + "\n")

if os.path.exists(PROCESSED_DATASET_PATH):
    print(f"📂 Loading existing processed dataset: {PROCESSED_DATASET_PATH}")
    df = pd.read_csv(PROCESSED_DATASET_PATH)
    print(f"✅ Loaded {len(df)} records\n")
else:
    print("📊 No processed dataset found. Processing raw data...")
    df = process_real_dataset()

# Create raw copy for display (fallback)
df_raw = df.copy()
for col in ["Farm_Area", "Fertilizer_Used", "Pesticide_Used", "Water_Usage", "Yield"]:
    df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
df_raw.dropna(inplace=True)

# Encoding categorical variables
print("🔄 Encoding categorical variables...")
encoders = {}
for col in ["Crop_Type", "Irrigation_Type", "Soil_Type", "Season"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
    print(f"   ✓ {col}: {list(le.classes_)}")

X = df.drop("Yield", axis=1)
y = df["Yield"]

print(f"\n✅ Dataset ready!")
print(f"📊 Features shape: {X.shape}")
print(f"🎯 Target shape: {y.shape}")
print("="*60 + "\n")

# =====================================================
# MODEL TRAINING
# =====================================================
def train_models(test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=100, learning_rate=0.1, depth=5, verbose=False, random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            "model": model,
            "r2": float(r2_score(y_test, preds)),
            "mae": float(mean_absolute_error(y_test, preds)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds)))
        }
    
    joblib.dump({
        'results': results,
        'X_test': X_test,
        'y_test': y_test
    }, MODELS_PATH)
    
    return results, X_test, y_test

# =====================================================
# DECORATORS
# =====================================================
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({'success': False, 'message': 'Login required'}), 401
        return f(*args, **kwargs)
    return decorated_function

# =====================================================
# ROUTES
# =====================================================
@app.route('/')
def index():
    return render_template('landing.html')

@app.route('/auth')
def auth():
    if 'user_id' in session:
        return render_template('dashboard.html', username=session.get('username'))
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect('/')
    return render_template('dashboard.html', username=session.get('username'))

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    
    success, user_id = db.authenticate_user(username, password)
    if success:
        session['user_id'] = user_id
        session['username'] = username
        return jsonify({'success': True, 'username': username})
    return jsonify({'success': False, 'message': 'Invalid credentials'}), 401

@app.route('/register', methods=['POST'])
def register():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    email = data.get('email', '')
    
    success, message = db.register_user(username, password, email)
    return jsonify({'success': success, 'message': message})

@app.route('/logout')
def logout():
    session.clear()
    return jsonify({'success': True})

@app.route('/train-models', methods=['POST'])
@login_required
def train_models_route():
    data = request.json
    test_size = data.get('test_size', 0.2)
    
    try:
        results, X_test, y_test = train_models(test_size)
        
        eval_data = {
            name: {'r2': info['r2'], 'mae': info['mae'], 'rmse': info['rmse']}
            for name, info in results.items()
        }
        
        return jsonify({
            'success': True,
            'results': eval_data
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        data = request.json
        
        if not os.path.exists(MODELS_PATH):
            return jsonify({'success': False, 'message': 'Models not trained yet'}), 400
        
        saved_data = joblib.load(MODELS_PATH)
        results = saved_data['results']
        
        input_df = pd.DataFrame([{
            "Farm_Area": float(data['farm_area']),
            "Fertilizer_Used": float(data['fertilizer']),
            "Pesticide_Used": float(data['pesticide']),
            "Water_Usage": float(data['water']),
            "Crop_Type": encoders["Crop_Type"].transform([data['crop']])[0],
            "Irrigation_Type": encoders["Irrigation_Type"].transform([data['irrigation']])[0],
            "Soil_Type": encoders["Soil_Type"].transform([data['soil']])[0],
            "Season": encoders["Season"].transform([data['season']])[0]
        }])
        
        input_df = input_df[X.columns].astype(X.dtypes)
        
        predictions = {}
        for name, info in results.items():
            pred = info['model'].predict(input_df)
            predictions[name] = float(pred[0])
        
        avg_pred = np.mean(list(predictions.values()))
        predictions['average'] = float(avg_pred)
        
        if data.get('save', False):
            db.save_prediction(
                session['user_id'],
                {
                    'farm_area': data['farm_area'],
                    'fertilizer': data['fertilizer'],
                    'pesticide': data['pesticide'],
                    'water': data['water'],
                    'crop': data['crop'],
                    'irrigation': data['irrigation'],
                    'soil': data['soil'],
                    'season': data['season']
                },
                predictions
            )
        
        return jsonify({
            'success': True,
            'predictions': predictions
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/get-predictions')
@login_required
def get_predictions():
    history = db.get_user_predictions(session['user_id'])
    return jsonify({'success': True, 'predictions': history})

@app.route('/get-dataset')
def get_dataset():
    """
    Modified to serve the REAL raw dataset (with State/Year columns) 
    for the display, while keeping the hybrid data for training.
    """
    try:
        # Check if the real raw file exists
        if os.path.exists(RAW_DATASET_PATH):
            # Read the original Kaggle CSV just for display purposes
            real_display_df = pd.read_csv(RAW_DATASET_PATH)
            
            # Optional: handle NaN values for cleaner JSON display
            real_display_df = real_display_df.fillna('')
            
            # Return the first 100 rows of the REAL data
            data = real_display_df.head(100).to_dict('records')
            return jsonify({'success': True, 'data': data})
            
        else:
            # Fallback: If raw file missing, show the processed data
            return jsonify({'success': True, 'data': df_raw.head(100).to_dict('records')})
            
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/get-dataset-stats')
def get_dataset_stats():
    """Get statistics about the dataset"""
    try:
        stats = {
            'total_records': int(len(df_raw)),
            'crop_types': int(len(df_raw['Crop_Type'].unique())),
            'yield_range': f"{df_raw['Yield'].min():.1f} - {df_raw['Yield'].max():.1f}",
            'data_source': 'Real' if os.path.exists(RAW_DATASET_PATH) else 'Synthetic'
        }
        return jsonify({'success': True, 'stats': stats})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/download-dataset')
def download_dataset():
    return send_file(
        PROCESSED_DATASET_PATH,
        mimetype='text/csv',
        as_attachment=True,
        download_name='processed_crop_data.csv'
    )

@app.route('/download-predictions')
@login_required
def download_predictions():
    history = db.get_user_predictions(session['user_id'])
    if history:
        df_pred = pd.DataFrame(history)
        output = io.BytesIO()
        df_pred.to_csv(output, index=False)
        output.seek(0)
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'{session["username"]}_predictions.csv'
        )
    return jsonify({'success': False, 'message': 'No predictions found'}), 404

@app.route('/get-charts')
@login_required
def get_charts():
    try:
        charts = {}
        
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=df_raw, x="Crop_Type", y="Yield", ax=ax)
        ax.set_title("Yield by Crop Type")
        ax.set_ylabel("Yield (tons)")
        charts['crop_yield'] = fig_to_base64(fig)
        plt.close()
        
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=df_raw, x="Soil_Type", y="Yield", ax=ax)
        ax.set_title("Yield Distribution by Soil Type")
        ax.set_ylabel("Yield (tons)")
        charts['soil_yield'] = fig_to_base64(fig)
        plt.close()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            df_raw[["Farm_Area", "Fertilizer_Used", "Pesticide_Used", "Water_Usage", "Yield"]].corr(),
            annot=True, cmap="coolwarm", ax=ax, fmt='.2f'
        )
        ax.set_title("Feature Correlation")
        charts['correlation'] = fig_to_base64(fig)
        plt.close()
        
        return jsonify({'success': True, 'charts': charts})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/get-actual-vs-predicted')
@login_required
def get_actual_vs_predicted():
    try:
        if not os.path.exists(MODELS_PATH):
            return jsonify({'success': False, 'message': 'Models not trained yet'}), 400
        
        saved_data = joblib.load(MODELS_PATH)
        results = saved_data['results']
        X_test = saved_data['X_test']
        y_test = saved_data['y_test']
        
        predictions_data = {}
        for name, info in results.items():
            preds = info['model'].predict(X_test)
            predictions_data[name] = preds.tolist()
        
        return jsonify({
            'success': True,
            'actual': y_test.tolist(),
            'predictions': predictions_data
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode()
    return f'data:image/png;base64,{img_str}'

if __name__ == '__main__':
    app.run(debug=True)