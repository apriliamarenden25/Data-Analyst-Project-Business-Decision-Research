# =========================================================
# RETAIL CUSTOMER CHURN ANALYSIS & PREDICTION
# DQLAB SPORT CENTER
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)

plt.style.use('dark_background')
sns.set_style('whitegrid')

df = pd.read_csv(
    'https://dqlabcdn.xeratic.com/dqlab-dataset/data_retail.csv',
    sep=';'
)

print('=' * 60)
print('DATASET OVERVIEW')
print('=' * 60)

print(df.head())
print('\nDataset Shape :', df.shape)

def preprocessing_data(dataframe):

    df = dataframe.copy()

    df['First_Transaction'] = pd.to_datetime(
        df['First_Transaction'] / 1000,
        unit='s'
    )

    df['Last_Transaction'] = pd.to_datetime(
        df['Last_Transaction'] / 1000,
        unit='s'
    )

    df['Year_First_Transaction'] = (
        df['First_Transaction'].dt.year
    )

    df['Year_Last_Transaction'] = (
        df['Last_Transaction'].dt.year
    )

    df['is_churn'] = np.where(
        df['Last_Transaction'] <= '2018-08-01',
        1,
        0
    )

    df['Year_Diff'] = (
        df['Year_Last_Transaction']
        - df['Year_First_Transaction']
    )

    unused_columns = ['no', 'Row_Num']

    for col in unused_columns:
        if col in df.columns:
            del df[col]

    return df

df = preprocessing_data(df)

print('\n')
print('=' * 60)
print('DATA AFTER PREPROCESSING')
print('=' * 60)

print(df.head())
print(df.info())

print('\n')
print('=' * 60)
print('EXPLORATORY DATA ANALYSIS')
print('=' * 60)

# CUSTOMER ACQUISITION
customer_acquisition = (
    df.groupby('Year_First_Transaction')['Customer_ID']
    .count()
    .reset_index()
)

plt.figure(figsize=(10,6))

ax = sns.barplot(
    data=customer_acquisition,
    x='Year_First_Transaction',
    y='Customer_ID'
)

"""
for p in ax.patches:
    ax.annotate(
        f'{int(p.get_height())}',
        (
            p.get_x() + p.get_width()/2,
            p.get_height()
        ),
        ha='center',
        va='bottom',
        fontsize=10
    )
"""

plt.title(
    'Customer Acquisition Per Year',
    fontsize=16,
    fontweight='bold'
)

plt.savefig(
    'customer_acquisition_per_year.png',
    dpi=300,
    bbox_inches='tight'
)

plt.xlabel('Year')
plt.ylabel('Number of Customers')

plt.tight_layout()
plt.show()


# TRANSACTION TREND
transaction_trend = (
    df.groupby('Year_First_Transaction')['Count_Transaction']
    .sum()
    .reset_index()
)

plt.figure(figsize=(10,6))

sns.lineplot(
    data=transaction_trend,
    x='Year_First_Transaction',
    y='Count_Transaction',
    marker='o',
    linewidth=3
)

plt.title(
    'Transaction Trend Per Year',
    fontsize=16,
    fontweight='bold'
)

plt.savefig(
    'transaction_trend_per_year.png',
    dpi=300,
    bbox_inches='tight'
)

plt.xlabel('Year')
plt.ylabel('Total Transactions')

plt.tight_layout()
plt.show()


# AVERAGE TRANSACTION AMOUNT
avg_transaction = (
    df.groupby(
        ['Product', 'Year_First_Transaction']
    )['Average_Transaction_Amount']
    .mean()
    .reset_index()
)

plt.figure(figsize=(12,6))

sns.lineplot(
    data=avg_transaction,
    x='Year_First_Transaction',
    y='Average_Transaction_Amount',
    hue='Product',
    marker='o'
)

plt.title(
    'Average Transaction Amount by Product',
    fontsize=16,
    fontweight='bold'
)

plt.savefig(
    'avg_transaction_amount_by_product.png',
    dpi=300,
    bbox_inches='tight'
)

plt.xlabel('Year')
plt.ylabel('Average Transaction Amount')

plt.tight_layout()
plt.show()


# CHURN DISTRIBUTION
plt.figure(figsize=(7,7))

churn_counts = df['is_churn'].value_counts()

plt.pie(
    churn_counts,
    labels=['Active Customer', 'Churn Customer'],
    autopct='%1.1f%%',
    startangle=90
)

plt.title(
    'Customer Churn Distribution',
    fontsize=16,
    fontweight='bold'
)

plt.savefig(
    'churn_distribution.png',
    dpi=300,
    bbox_inches='tight'
)

plt.tight_layout()
plt.show()


# CHURN BY PRODUCT
product_churn = pd.crosstab(
    df['Product'],
    df['is_churn']
)

product_churn.plot(
    kind='bar',
    stacked=True,
    figsize=(10,6)
)

plt.title(
    'Customer Churn by Product',
    fontsize=16,
    fontweight='bold'
)

plt.savefig(
    'churn_by_product.png',
    dpi=300,
    bbox_inches='tight'
)

plt.xlabel('Product')
plt.ylabel('Number of Customers')

plt.tight_layout()
plt.show()


# FEATURE ENGINEERING
feature_columns = [
    'Average_Transaction_Amount',
    'Count_Transaction',
    'Year_Diff'
]

X = df[feature_columns]
y = df['is_churn']


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# FEATURE SCALING
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# LOGISTIC REGRESSION MODEL
print('\n')
print('=' * 60)
print('LOGISTIC REGRESSION MODEL')
print('=' * 60)

logreg = LogisticRegression()

logreg.fit(X_train_scaled, y_train)

y_pred_logreg = logreg.predict(X_test_scaled)


# EVALUATION
print('\nAccuracy :',
      accuracy_score(y_test, y_pred_logreg))

print('Precision:',
      precision_score(y_test, y_pred_logreg))

print('Recall   :',
      recall_score(y_test, y_pred_logreg))

print('\nClassification Report')
print(classification_report(y_test, y_pred_logreg))


# CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred_logreg)

fig, ax = plt.subplots(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='viridis',
    ax=ax
)

ax.set_title(
    'Confusion Matrix - Logistic Regression',
    fontsize=15,
    fontweight='bold'
)

ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')

plt.tight_layout()

plt.savefig(
    'confusion_matrix.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show(block=True)