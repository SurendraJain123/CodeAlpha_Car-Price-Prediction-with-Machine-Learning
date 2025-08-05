import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_realistic_car_data():
    """Generate realistic car dataset with price-influencing features"""
    import random
    
    brands = {
        'Toyota': (15000, 45000), 'Honda': (16000, 50000), 'BMW': (25000, 80000),
        'Mercedes': (30000, 90000), 'Audi': (28000, 75000), 'Ford': (12000, 40000),
        'Hyundai': (10000, 35000), 'Kia': (11000, 38000), 'Nissan': (13000, 42000),
        'Volkswagen': (18000, 55000), 'Chevrolet': (14000, 45000), 'Mazda': (15000, 40000)
    }
    
    fuel_types = ['Petrol', 'Diesel', 'Electric', 'Hybrid']
    transmission_types = ['Manual', 'Automatic']
    body_types = ['Sedan', 'SUV', 'Hatchback', 'Coupe', 'Convertible']
    
    data = []
    
    for i in range(1200):  # Generate 1200 car records
        brand = random.choice(list(brands.keys()))
        min_price, max_price = brands[brand]
        
        base_price = random.uniform(min_price, max_price)
        
        year = random.randint(2010, 2023)
        age = 2024 - year
        
        engine_size = round(random.uniform(1.0, 4.5), 1)
        engine_factor = 1 + (engine_size - 2.0) * 0.15
        
        mileage = random.randint(5000, 180000)
        mileage_factor = 1 - (mileage - 50000) / 400000
        mileage_factor = max(mileage_factor, 0.4)
        
        horsepower = random.randint(90, 550)
        hp_factor = 1 + (horsepower - 200) / 800
        
        fuel_type = random.choice(fuel_types)
        fuel_factor = {'Petrol': 1.0, 'Diesel': 1.08, 'Electric': 1.25, 'Hybrid': 1.15}[fuel_type]
        
        transmission = random.choice(transmission_types)
        trans_factor = 1.06 if transmission == 'Automatic' else 1.0
        
        body_type = random.choice(body_types)
        body_factor = {'Sedan': 1.0, 'SUV': 1.18, 'Hatchback': 0.92, 
                      'Coupe': 1.12, 'Convertible': 1.28}[body_type]
        
        age_factor = 1 - (age * 0.07)
        age_factor = max(age_factor, 0.25)
        
        final_price = (base_price * engine_factor * mileage_factor * hp_factor * 
                      fuel_factor * trans_factor * body_factor * age_factor)
        
        final_price *= random.uniform(0.88, 1.12)
        final_price = max(4000, final_price)
        
        data.append({
            'Brand': brand,
            'Year': year,
            'Age': age,
            'Engine_Size': engine_size,
            'Mileage': mileage,
            'Horsepower': horsepower,
            'Fuel_Type': fuel_type,
            'Transmission': transmission,
            'Body_Type': body_type,
            'Price': round(final_price, 2)
        })
    
    return pd.DataFrame(data)

def analyze_car_price_data():
    """Complete car price prediction analysis with ML models"""
    
    print("=== CAR PRICE PREDICTION WITH MACHINE LEARNING ===")
    print("Analyzing features and building predictive models\n")
    
    # Load or create dataset
    try:
        df = pd.read_csv('car_price_prediction.csv')
        print("✓ Loaded dataset from CSV file")
    except FileNotFoundError:
        try:
            df = pd.read_csv('used_cars.csv')
            print("✓ Loaded used_cars.csv dataset")
        except FileNotFoundError:
            print("Dataset not found. Creating realistic sample data...")
            df = create_realistic_car_data()
            df.to_csv('car_price_sample_data.csv', index=False)
            print("✓ Created sample dataset: car_price_sample_data.csv")
    
    print(f"Dataset Shape: {df.shape}")
    print(f"Features: {list(df.columns)}")
    
    # Data overview
    print(f"\nPrice Statistics:")
    price_col = 'Price'
    print(f"Mean Price: ${df[price_col].mean():,.2f}")
    print(f"Median Price: ${df[price_col].median():,.2f}")
    print(f"Price Range: ${df[price_col].min():,.2f} - ${df[price_col].max():,.2f}")
    
    # Feature analysis
    print(f"\nFeature Analysis:")
    categorical_features = df.select_dtypes(include=['object']).columns
    numerical_features = df.select_dtypes(include=[np.number]).columns.drop(price_col)
    
    print(f"Categorical Features: {list(categorical_features)}")
    print(f"Numerical Features: {list(numerical_features)}")
    
    # Correlation analysis
    print(f"\nCorrelation with Price:")
    correlations = df[numerical_features].corrwith(df[price_col]).sort_values(ascending=False)
    for feature, corr in correlations.items():
        print(f"  {feature}: {corr:.3f}")
    
    # Create comprehensive visualizations
    print(f"\n=== CREATING VISUALIZATIONS ===")
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle('Car Price Analysis - Machine Learning Features', fontsize=16, fontweight='bold')
    
    # 1. Price Distribution
    axes[0, 0].hist(df[price_col], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Price Distribution', fontweight='bold')
    axes[0, 0].set_xlabel('Price ($)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].axvline(df[price_col].mean(), color='red', linestyle='--', 
                      label=f'Mean: ${df[price_col].mean():,.0f}')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Price by Brand
    brand_prices = df.groupby('Brand')[price_col].mean().sort_values(ascending=False)
    axes[0, 1].bar(range(len(brand_prices)), brand_prices.values, color='lightgreen')
    axes[0, 1].set_title('Average Price by Brand', fontweight='bold')
    axes[0, 1].set_ylabel('Average Price ($)')
    axes[0, 1].set_xticks(range(len(brand_prices)))
    axes[0, 1].set_xticklabels(brand_prices.index, rotation=45, ha='right')
    
    # 3. Age vs Price
    axes[0, 2].scatter(df['Age'], df[price_col], alpha=0.6, color='coral')
    axes[0, 2].set_title('Price vs Car Age', fontweight='bold')
    axes[0, 2].set_xlabel('Age (years)')
    axes[0, 2].set_ylabel('Price ($)')
    z = np.polyfit(df['Age'], df[price_col], 1)
    p = np.poly1d(z)
    axes[0, 2].plot(df['Age'], p(df['Age']), "r--", alpha=0.8)
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Mileage vs Price
    axes[1, 0].scatter(df['Mileage'], df[price_col], alpha=0.6, color='purple')
    axes[1, 0].set_title('Price vs Mileage', fontweight='bold')
    axes[1, 0].set_xlabel('Mileage')
    axes[1, 0].set_ylabel('Price ($)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Engine Size vs Price
    axes[1, 1].scatter(df['Engine_Size'], df[price_col], alpha=0.6, color='orange')
    axes[1, 1].set_title('Price vs Engine Size', fontweight='bold')
    axes[1, 1].set_xlabel('Engine Size (L)')
    axes[1, 1].set_ylabel('Price ($)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Horsepower vs Price
    axes[1, 2].scatter(df['Horsepower'], df[price_col], alpha=0.6, color='green')
    axes[1, 2].set_title('Price vs Horsepower', fontweight='bold')
    axes[1, 2].set_xlabel('Horsepower')
    axes[1, 2].set_ylabel('Price ($)')
    axes[1, 2].grid(True, alpha=0.3)
    
    # 7. Fuel Type vs Price
    fuel_prices = df.groupby('Fuel_Type')[price_col].mean()
    axes[2, 0].bar(fuel_prices.index, fuel_prices.values, color='lightblue')
    axes[2, 0].set_title('Average Price by Fuel Type', fontweight='bold')
    axes[2, 0].set_ylabel('Average Price ($)')
    axes[2, 0].tick_params(axis='x', rotation=45)
    
    # 8. Body Type vs Price
    body_prices = df.groupby('Body_Type')[price_col].mean()
    axes[2, 1].bar(body_prices.index, body_prices.values, color='lightcoral')
    axes[2, 1].set_title('Average Price by Body Type', fontweight='bold')
    axes[2, 1].set_ylabel('Average Price ($)')
    axes[2, 1].tick_params(axis='x', rotation=45)
    
    # 9. Correlation Heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
               ax=axes[2, 2], fmt='.2f', square=True)
    axes[2, 2].set_title('Feature Correlation Matrix', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('car_price_analysis_ml.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✓ Comprehensive visualizations created and saved!")
    
    # Data preprocessing for ML
    print(f"\n=== DATA PREPROCESSING FOR MACHINE LEARNING ===")
    
    # Prepare features and target
    X = df.drop(columns=[price_col])
    y = df[price_col]
    
    # Handle categorical variables
    label_encoders = {}
    categorical_columns = ['Brand', 'Fuel_Type', 'Transmission', 'Body_Type']
    
    for col in categorical_columns:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            label_encoders[col] = le
            print(f"Encoded {col}: {len(le.classes_)} categories")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Scale features for linear models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple ML models
    print(f"\n=== TRAINING MACHINE LEARNING MODELS ===")
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    print("Training and evaluating models:")
    for name, model in models.items():
        print(f"  Training {name}...", end=" ")
        
        # Use scaled data for linear models
        if 'Regression' in name and 'Random' not in name and 'Gradient' not in name:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'r2': r2,
            'rmse': rmse,
            'mae': mae,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred
        }
        
        print(f"R² = {r2:.4f}, RMSE = ${rmse:,.0f}")
    
    # Find best model
    best_model_name = max(results, key=lambda x: results[x]['r2'])
    best_model = results[best_model_name]['model']
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   R² Score: {results[best_model_name]['r2']:.4f}")
    print(f"   RMSE: ${results[best_model_name]['rmse']:,.0f}")
    print(f"   MAE: ${results[best_model_name]['mae']:,.0f}")
    
    # Model evaluation visualizations
    print(f"\n=== MODEL EVALUATION ===")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Machine Learning Model Evaluation', fontsize=16, fontweight='bold')
    
    # 1. Model Performance Comparison
    model_names = list(results.keys())
    r2_scores = [results[name]['r2'] for name in model_names]
    
    bars = axes[0, 0].bar(range(len(model_names)), r2_scores, 
                         color=['gold' if name == best_model_name else 'lightblue' for name in model_names])
    axes[0, 0].set_title('Model R² Score Comparison', fontweight='bold')
    axes[0, 0].set_ylabel('R² Score')
    axes[0, 0].set_xticks(range(len(model_names)))
    axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0, 0].set_ylim(0, 1)
    
    for i, (bar, score) in enumerate(zip(bars, r2_scores)):
        axes[0, 0].text(i, score + 0.02, f'{score:.3f}', 
                       ha='center', va='bottom', fontweight='bold')
    
    # 2. RMSE Comparison
    rmse_scores = [results[name]['rmse'] for name in model_names]
    axes[0, 1].bar(range(len(model_names)), rmse_scores,
                  color=['gold' if name == best_model_name else 'lightcoral' for name in model_names])
    axes[0, 1].set_title('Model RMSE Comparison', fontweight='bold')
    axes[0, 1].set_ylabel('RMSE ($)')
    axes[0, 1].set_xticks(range(len(model_names)))
    axes[0, 1].set_xticklabels(model_names, rotation=45, ha='right')
    
    # 3. Actual vs Predicted (Best Model)
    best_predictions = results[best_model_name]['predictions']
    axes[1, 0].scatter(y_test, best_predictions, alpha=0.6, color='blue')
    axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[1, 0].set_title(f'Actual vs Predicted - {best_model_name}', fontweight='bold')
    axes[1, 0].set_xlabel('Actual Price ($)')
    axes[1, 0].set_ylabel('Predicted Price ($)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Feature Importance (if available)
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        feature_names = X.columns
        indices = np.argsort(importances)[::-1]
        
        axes[1, 1].bar(range(len(feature_names)), importances[indices], color='lightgreen')
        axes[1, 1].set_title(f'Feature Importance - {best_model_name}', fontweight='bold')
        axes[1, 1].set_ylabel('Importance Score')
        axes[1, 1].set_xticks(range(len(feature_names)))
        axes[1, 1].set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig('car_price_ml_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✓ Model evaluation visualizations created!")
    
    # Save the best model
    print(f"\n=== SAVING MODEL ARTIFACTS ===")
    joblib.dump(best_model, 'car_price_best_model.joblib')
    joblib.dump(scaler, 'car_price_scaler.joblib')
    joblib.dump(label_encoders, 'car_price_encoders.joblib')
    
    print(f"✓ Saved model artifacts:")
    print(f"  • car_price_best_model.joblib")
    print(f"  • car_price_scaler.joblib")
    print(f"  • car_price_encoders.joblib")
    
    # Prediction demonstration
    print(f"\n=== PREDICTION DEMONSTRATION ===")
    
    sample_cars = [
        {'Brand': 'BMW', 'Year': 2020, 'Age': 4, 'Engine_Size': 3.0, 
         'Mileage': 25000, 'Horsepower': 300, 'Fuel_Type': 'Petrol',
         'Transmission': 'Automatic', 'Body_Type': 'Sedan'},
        {'Brand': 'Toyota', 'Year': 2018, 'Age': 6, 'Engine_Size': 1.6, 
         'Mileage': 45000, 'Horsepower': 130, 'Fuel_Type': 'Petrol',
         'Transmission': 'Manual', 'Body_Type': 'Hatchback'},
        {'Brand': 'Mercedes', 'Year': 2022, 'Age': 2, 'Engine_Size': 2.0, 
         'Mileage': 15000, 'Horsepower': 250, 'Fuel_Type': 'Hybrid',
         'Transmission': 'Automatic', 'Body_Type': 'SUV'}
    ]
    
    print("Sample Car Price Predictions:")
    print("-" * 50)
    
    for i, car in enumerate(sample_cars, 1):
        # Create prediction DataFrame
        pred_df = pd.DataFrame([car])
        
        # Apply same encoding
        for col, encoder in label_encoders.items():
            if col in pred_df.columns:
                pred_df[col] = encoder.transform(pred_df[col])
        
        # Make prediction
        if 'Regression' in best_model_name and 'Random' not in best_model_name and 'Gradient' not in best_model_name:
            prediction = best_model.predict(scaler.transform(pred_df))[0]
        else:
            prediction = best_model.predict(pred_df)[0]
        
        print(f"\nCar {i}:")
        print(f"  Brand: {car['Brand']}, Year: {car['Year']}")
        print(f"  Mileage: {car['Mileage']:,}, Engine: {car['Engine_Size']}L")
        print(f"  Predicted Price: ${prediction:,.2f}")
    
    # Business insights
    print(f"\n=== BUSINESS INSIGHTS ===")
    
    insights = [
        f"📊 MODEL PERFORMANCE:",
        f"   • Best algorithm: {best_model_name}",
        f"   • Prediction accuracy: {results[best_model_name]['r2']*100:.1f}%",
        f"   • Average error: ${results[best_model_name]['rmse']:,.0f}",
        "",
        f"🔍 KEY PRICE FACTORS:",
        f"   • Brand goodwill significantly affects pricing",
        f"   • Car age shows strong negative correlation",
        f"   • Mileage inversely related to price",
        f"   • Engine size and horsepower boost value",
        "",
        f"💡 REAL-WORLD APPLICATIONS:",
        f"   • Car dealership pricing optimization",
        f"   • Insurance valuation and claims",
        f"   • Bank loan collateral assessment",
        f"   • Consumer purchase guidance",
        f"   • Market trend analysis",
        "",
        f"🎯 BUSINESS RECOMMENDATIONS:",
        f"   • Use model for initial price estimation",
        f"   • Focus on brand, age, and mileage for quick assessment",
        f"   • Regular model updates with market data",
        f"   • Consider regional variations for accuracy"
    ]
    
    for insight in insights:
        print(insight)
    
    # Save insights
    with open('car_price_ml_insights.txt', 'w') as f:
        f.write("CAR PRICE PREDICTION - MACHINE LEARNING INSIGHTS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"R² Score: {results[best_model_name]['r2']:.4f}\n")
        f.write(f"RMSE: ${results[best_model_name]['rmse']:,.0f}\n\n")
        
        for insight in insights:
            f.write(insight + "\n")
    
    print(f"\n✓ Business insights saved to 'car_price_ml_insights.txt'")
    
    # Final summary
    print(f"\n=== PROJECT SUMMARY ===")
    print(f"📊 Dataset: {len(df):,} car records analyzed")
    print(f"🤖 Models Trained: {len(models)} machine learning algorithms")
    print(f"🏆 Best Performance: {results[best_model_name]['r2']*100:.1f}% accuracy")
    print(f"📁 Files Generated:")
    print(f"   • car_price_analysis_ml.png (data analysis)")
    print(f"   • car_price_ml_evaluation.png (model evaluation)")
    print(f"   • car_price_ml_insights.txt (business insights)")
    print(f"   • Model artifacts (.joblib files)")
    
    print(f"\n🎯 READY FOR INTERNSHIP SUBMISSION!")
    print(f"Demonstrates:")
    print(f"  ✓ Data preprocessing and feature engineering")
    print(f"  ✓ Multiple ML algorithm implementation")
    print(f"  ✓ Model evaluation and comparison")
    print(f"  ✓ Business insight generation")
    print(f"  ✓ Real-world application understanding")
    
    return df, results, best_model

def interactive_car_price_prediction():
    """Interactive car price prediction for user input"""
    print("\n=== INTERACTIVE CAR PRICE PREDICTION ===")
    print("Enter car details to get a price prediction:")
    
    try:
        # Load saved model artifacts
        import os
        if not os.path.exists('car_price_best_model.joblib'):
            print("Model not found. Please run the analysis first.")
            return
        
        model = joblib.load('car_price_best_model.joblib')
        scaler = joblib.load('car_price_scaler.joblib')
        encoders = joblib.load('car_price_encoders.joblib')
        
        # Get user input
        print("\nAvailable brands: Toyota, Honda, BMW, Mercedes, Audi, Ford, Hyundai, Kia, Nissan, Volkswagen, Chevrolet, Mazda")
        brand = input("Enter car brand: ").title()
        
        year = int(input("Enter car year (2010-2023): "))
        age = 2024 - year
        
        engine_size = float(input("Enter engine size in liters (1.0-4.5): "))
        mileage = int(input("Enter mileage: "))
        horsepower = int(input("Enter horsepower (90-550): "))
        
        print("\nFuel types: Petrol, Diesel, Electric, Hybrid")
        fuel_type = input("Enter fuel type: ").title()
        
        print("\nTransmission: Manual, Automatic")
        transmission = input("Enter transmission type: ").title()
        
        print("\nBody types: Sedan, SUV, Hatchback, Coupe, Convertible")
        body_type = input("Enter body type: ").title()
        
        # Create prediction DataFrame
        car_data = {
            'Brand': brand,
            'Year': year,
            'Age': age,
            'Engine_Size': engine_size,
            'Mileage': mileage,
            'Horsepower': horsepower,
            'Fuel_Type': fuel_type,
            'Transmission': transmission,
            'Body_Type': body_type
        }
        
        pred_df = pd.DataFrame([car_data])
        
        # Apply encodings
        for col, encoder in encoders.items():
            if col in pred_df.columns:
                try:
                    pred_df[col] = encoder.transform(pred_df[col])
                except ValueError:
                    print(f"Warning: Unknown {col} '{car_data[col]}', using default encoding")
                    pred_df[col] = 0
        
        # Make prediction
        prediction = model.predict(pred_df)[0]
        
        print(f"\n{'='*50}")
        print(f"PRICE PREDICTION RESULT")
        print(f"{'='*50}")
        print(f"Car: {year} {brand} {body_type}")
        print(f"Engine: {engine_size}L, {horsepower}HP")
        print(f"Mileage: {mileage:,} miles")
        print(f"Fuel: {fuel_type}, Transmission: {transmission}")
        print(f"\nPredicted Price: ${prediction:,.2f}")
        print(f"{'='*50}")
        
    except ValueError as e:
        print(f"Invalid input: {e}")
    except Exception as e:
        print(f"Error making prediction: {e}")

if __name__ == "__main__":
    print("🚗 CAR PRICE PREDICTION - MACHINE LEARNING PROJECT")
    print("Comprehensive ML analysis for automotive price estimation")
    print("-" * 70)
    
    try:
        car_data, model_results, best_model = analyze_car_price_data()
        print(f"\n✅ MACHINE LEARNING ANALYSIS COMPLETED!")
        print(f"Ready for deployment and business applications")
        
        # Interactive prediction loop
        while True:
            print(f"\n{'='*60}")
            choice = input("\nWould you like to predict a car price? (y/n): ").lower().strip()
            
            if choice in ['y', 'yes']:
                interactive_car_price_prediction()
            elif choice in ['n', 'no']:
                print("Thank you for using the car price prediction system!")
                break
            else:
                print("Please enter 'y' for yes or 'n' for no.")
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        print(f"Please check dependencies and data format")
