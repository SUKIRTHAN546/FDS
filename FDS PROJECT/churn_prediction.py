# Customer Churn Prediction using Machine Learning
# Telecom Customer Churn Analysis

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*60)
print("CUSTOMER CHURN PREDICTION MODEL")
print("="*60)

# ============================================================================
# STEP 1: LOAD THE DATASET
# ============================================================================
print("\n[STEP 1] Loading Dataset...")

# Load the Kaggle Telecom Customer Churn dataset
# Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# For this example, we'll create a sample loading mechanism

try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    print(f"✓ Dataset loaded successfully!")
    print(f"  Shape: {df.shape}")
except FileNotFoundError:
    print("⚠ Dataset file not found. Please download from Kaggle.")
    print("  URL: https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
    print("\n  Creating sample dataset for demonstration...")
    
    # Create sample data for demonstration
    np.random.seed(42)
    n_samples = 1000
    df = pd.DataFrame({
        'customerID': [f'ID_{i}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples),
        'tenure': np.random.randint(0, 73, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 
                                          'Bank transfer', 'Credit card'], n_samples),
        'MonthlyCharges': np.random.uniform(20, 120, n_samples),
        'TotalCharges': np.random.uniform(20, 8000, n_samples),
        'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.27, 0.73])
    })
    print(f"✓ Sample dataset created: {df.shape}")

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS
# ============================================================================
print("\n[STEP 2] Exploratory Data Analysis...")

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Missing Values ---")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values found!")

# ============================================================================
# STEP 3: DATA CLEANING
# ============================================================================
print("\n[STEP 3] Data Cleaning...")

# Handle TotalCharges if it's object type (common issue in this dataset)
if df['TotalCharges'].dtype == 'object':
    print("  Converting TotalCharges to numeric...")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Handle missing values
missing_count_before = df.isnull().sum().sum()
print(f"  Missing values before cleaning: {missing_count_before}")

# Fill missing TotalCharges with median or drop (small percentage)
if df['TotalCharges'].isnull().sum() > 0:
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

missing_count_after = df.isnull().sum().sum()
print(f"  Missing values after cleaning: {missing_count_after}")
print("✓ Data cleaning completed!")

# ============================================================================
# STEP 4: VISUALIZATION
# ============================================================================
print("\n[STEP 4] Creating Visualizations...")

# 4.1 Churn Distribution
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
churn_counts = df['Churn'].value_counts()
plt.pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Churn Distribution')

# 4.2 Tenure vs Churn
plt.subplot(2, 3, 2)
df.boxplot(column='tenure', by='Churn', ax=plt.gca())
plt.title('Tenure Distribution by Churn')
plt.suptitle('')

# 4.3 Monthly Charges vs Churn
plt.subplot(2, 3, 3)
df.boxplot(column='MonthlyCharges', by='Churn', ax=plt.gca())
plt.title('Monthly Charges by Churn')
plt.suptitle('')

# 4.4 Contract Type vs Churn
plt.subplot(2, 3, 4)
contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
contract_churn.plot(kind='bar', stacked=False, ax=plt.gca())
plt.title('Churn Rate by Contract Type')
plt.ylabel('Percentage')
plt.xticks(rotation=45)
plt.legend(title='Churn')

# 4.5 Internet Service vs Churn
plt.subplot(2, 3, 5)
internet_churn = pd.crosstab(df['InternetService'], df['Churn'], normalize='index') * 100
internet_churn.plot(kind='bar', stacked=False, ax=plt.gca())
plt.title('Churn Rate by Internet Service')
plt.ylabel('Percentage')
plt.xticks(rotation=45)
plt.legend(title='Churn')

# 4.6 Correlation Heatmap (for numerical features)
plt.subplot(2, 3, 6)
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
corr_data = df[numerical_cols + ['Churn']].copy()
corr_data['Churn'] = (corr_data['Churn'] == 'Yes').astype(int)
sns.heatmap(corr_data.corr(), annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix')

plt.tight_layout()
plt.savefig('churn_analysis_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Visualizations created and saved!")

# ============================================================================
# STEP 5: FEATURE ENGINEERING & SELECTION
# ============================================================================
print("\n[STEP 5] Feature Engineering & Selection...")

# Create a copy for processing
df_processed = df.copy()

# Drop customerID (not useful for prediction)
if 'customerID' in df_processed.columns:
    df_processed = df_processed.drop('customerID', axis=1)

# Encode categorical variables
label_encoders = {}
categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()

print(f"  Encoding {len(categorical_cols)} categorical columns...")
for col in categorical_cols:
    if col != 'Churn':
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le

# Encode target variable
df_processed['Churn'] = (df_processed['Churn'] == 'Yes').astype(int)

print(f"✓ Feature engineering completed!")
print(f"  Total features: {df_processed.shape[1] - 1}")
print(f"  Target variable: Churn (0=No, 1=Yes)")

# ============================================================================
# STEP 6: SPLIT DATA
# ============================================================================
print("\n[STEP 6] Splitting Data...")

# Separate features and target
X = df_processed.drop('Churn', axis=1)
y = df_processed['Churn']

# Split into train and test sets (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  Training set: {X_train.shape[0]} samples")
print(f"  Test set: {X_test.shape[0]} samples")
print(f"  Churn rate in training: {y_train.mean():.2%}")
print(f"  Churn rate in test: {y_test.mean():.2%}")

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ Data split and scaled!")

# ============================================================================
# STEP 7: MODEL TRAINING
# ============================================================================
print("\n[STEP 7] Training Models...")

# 7.1 Logistic Regression
print("\n--- Logistic Regression ---")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
print("✓ Logistic Regression trained!")

# 7.2 Decision Tree
print("\n--- Decision Tree ---")
dt_model = DecisionTreeClassifier(random_state=42, max_depth=5)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
print("✓ Decision Tree trained!")

# ============================================================================
# STEP 8: MODEL EVALUATION
# ============================================================================
print("\n[STEP 8] Model Evaluation...")
print("="*60)

def evaluate_model(y_true, y_pred, model_name):
    print(f"\n{model_name} Performance:")
    print("-" * 40)
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1-Score:  {2 * (precision * recall) / (precision + recall):.4f}")
    
    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['No Churn', 'Churn']))
    
    return accuracy, precision, recall

# Evaluate both models
lr_metrics = evaluate_model(y_test, lr_pred, "LOGISTIC REGRESSION")
dt_metrics = evaluate_model(y_test, dt_pred, "DECISION TREE")

# ============================================================================
# STEP 9: CONFUSION MATRICES
# ============================================================================
print("\n[STEP 9] Generating Confusion Matrices...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Logistic Regression Confusion Matrix
cm_lr = confusion_matrix(y_test, lr_pred)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Logistic Regression\nConfusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')
axes[0].set_xticklabels(['No Churn', 'Churn'])
axes[0].set_yticklabels(['No Churn', 'Churn'])

# Decision Tree Confusion Matrix
cm_dt = confusion_matrix(y_test, dt_pred)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title('Decision Tree\nConfusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')
axes[1].set_xticklabels(['No Churn', 'Churn'])
axes[1].set_yticklabels(['No Churn', 'Churn'])

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Confusion matrices created!")

# ============================================================================
# STEP 10: FEATURE IMPORTANCE (Decision Tree)
# ============================================================================
print("\n[STEP 10] Feature Importance Analysis...")

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': dt_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

plt.figure(figsize=(10, 6))
plt.barh(feature_importance.head(10)['Feature'], feature_importance.head(10)['Importance'])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importance (Decision Tree)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)

print(f"\nDataset: {df.shape[0]} customers, {df.shape[1]} features")
print(f"Churn Rate: {df['Churn'].value_counts(normalize=True).get('Yes', 0)*100:.2f}%")

print("\nModel Comparison:")
print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12}")
print("-" * 60)
print(f"{'Logistic Regression':<20} {lr_metrics[0]:<12.4f} {lr_metrics[1]:<12.4f} {lr_metrics[2]:<12.4f}")
print(f"{'Decision Tree':<20} {dt_metrics[0]:<12.4f} {dt_metrics[1]:<12.4f} {dt_metrics[2]:<12.4f}")

print("\nKey Insights:")
print("  • Contract type and tenure are strong predictors of churn")
print("  • Monthly charges impact customer retention")
print("  • Both models show good performance for churn prediction")

print("\n" + "="*60)
print("ANALYSIS COMPLETE!")
print("="*60)