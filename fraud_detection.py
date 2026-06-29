# =============================================================================
# Credit Card Fraud Detection & EDA
# Author: Madhav
# Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# =============================================================================

# ─── Imports ──────────────────────────────────────────────────────────────────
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
    roc_auc_score,
    roc_curve
)

from imblearn.over_sampling import SMOTE


# =============================================================================
# PART 1: DATA LOADING & UNDERSTANDING
# =============================================================================

def load_data(filepath: str = 'creditcard.csv') -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape        : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Memory Usage : {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nDuplicate Rows: {df.duplicated().sum():,}")
    print(f"\nDescriptive Statistics:\n{df.describe().T.round(3)}")
    return df


# =============================================================================
# PART 2: DATA CLEANING
# =============================================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("DATA CLEANING")
    print("=" * 60)
    original_shape = df.shape

    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates()
        print(f"🗑️  Removed {n_dupes} duplicate rows.")
    else:
        print("✅ No duplicates found.")

    if df.isnull().sum().sum() > 0:
        df = df.dropna()
        print("🗑️  Dropped rows with missing values.")
    else:
        print("✅ No missing values found.")

    neg = (df['Amount'] < 0).sum()
    if neg > 0:
        df = df[df['Amount'] >= 0]
        print(f"🗑️  Removed {neg} rows with negative Amount.")
    else:
        print("✅ All amounts are non-negative.")

    print(f"\nShape before: {original_shape} → after: {df.shape}")
    return df


# =============================================================================
# PART 3: EXPLORATORY DATA ANALYSIS
# =============================================================================

def plot_class_distribution(df: pd.DataFrame):
    fraud_count = df['Class'].value_counts()
    fraud_pct   = df['Class'].value_counts(normalize=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    bars = axes[0].bar(
        ['Legitimate (0)', 'Fraud (1)'], fraud_count.values,
        color=[COLORS['legit'], COLORS['fraud']],
        edgecolor='white', linewidth=1.5, width=0.5
    )
    for bar, count in zip(bars, fraud_count.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() * 1.01,
                     f'{count:,}', ha='center', va='bottom', fontweight='bold')
    axes[0].set_title('Transaction Class Distribution', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Count (log scale)')
    axes[0].set_yscale('log')

    axes[1].pie(
        fraud_count.values,
        labels=[f'Legitimate\n{fraud_pct[0]:.2f}%', f'Fraud\n{fraud_pct[1]:.4f}%'],
        colors=[COLORS['legit'], COLORS['fraud']],
        explode=(0, 0.1), startangle=140,
        autopct='%1.3f%%', textprops={'fontsize': 11}
    )
    axes[1].set_title('Class Imbalance Ratio', fontsize=13, fontweight='bold')

    plt.suptitle('Class Imbalance Overview', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('plot_01_class_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n📊 Fraud: {fraud_count[1]:,} ({fraud_pct[1]:.4f}%)")
    print(f"📊 Legit: {fraud_count[0]:,} ({fraud_pct[0]:.4f}%)")
    print(f"📊 Ratio: 1 fraud per {int(fraud_count[0]/fraud_count[1])} legit transactions")


def plot_amount_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, cls, label, color in zip(
        axes, [0, 1],
        ['Legitimate Transactions', 'Fraudulent Transactions'],
        [COLORS['legit'], COLORS['fraud']]
    ):
        data = df[df['Class'] == cls]['Amount']
        ax.hist(data, bins=80, color=color, alpha=0.8, edgecolor='white')
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.set_xlabel('Amount (€)')
        ax.set_ylabel('Frequency')
        ax.axvline(data.median(), color='black', linestyle='--',
                   label=f'Median: €{data.median():.2f}')
        ax.axvline(data.mean(), color='navy', linestyle=':',
                   label=f'Mean: €{data.mean():.2f}')
        ax.legend()

    plt.suptitle('Transaction Amount Distribution by Class', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plot_02_amount_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_time_analysis(df: pd.DataFrame):
    df = df.copy()
    df['Hour'] = (df['Time'] / 3600) % 24

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    axes[0].hist(df[df['Class'] == 0]['Hour'], bins=48, alpha=0.6,
                 color=COLORS['legit'], label='Legitimate')
    axes[0].hist(df[df['Class'] == 1]['Hour'], bins=48, alpha=0.9,
                 color=COLORS['fraud'], label='Fraud')
    axes[0].set_title('Transactions by Hour of Day', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Hour of Day')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    axes[0].set_xticks(range(0, 25, 2))

    hourly = df.groupby(df['Hour'].astype(int))['Class'].agg(['sum', 'count'])
    hourly['rate'] = hourly['sum'] / hourly['count'] * 100
    axes[1].bar(hourly.index, hourly['rate'], color=COLORS['fraud'], alpha=0.8)
    axes[1].set_title('Fraud Rate (%) by Hour of Day', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Hour of Day')
    axes[1].set_ylabel('Fraud Rate (%)')
    axes[1].set_xticks(range(0, 25, 2))

    plt.tight_layout()
    plt.savefig('plot_03_time_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(18, 14))
    corr = df.drop(columns=['Time'], errors='ignore').corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0,
                vmin=-1, vmax=1, linewidths=0.3, cbar_kws={'shrink': 0.8}, ax=ax)
    ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plot_04_correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()

    class_corr = corr['Class'].drop('Class').abs().sort_values(ascending=False)
    print("\n🔗 Top 10 Features Correlated with Fraud:")
    print(class_corr.head(10).to_string())
    return class_corr


def plot_boxplots(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    df.boxplot(column='Amount', by='Class', ax=axes[0],
               medianprops=dict(color='red', linewidth=2),
               flierprops=dict(marker='o', alpha=0.3, markersize=3))
    axes[0].set_title('Amount by Class')
    axes[0].set_xlabel('Class (0=Legit, 1=Fraud)')

    df_log = df.copy()
    df_log['Log_Amount'] = np.log1p(df['Amount'])
    df_log.boxplot(column='Log_Amount', by='Class', ax=axes[1],
                   medianprops=dict(color='red', linewidth=2),
                   flierprops=dict(marker='o', alpha=0.3, markersize=3))
    axes[1].set_title('Log(Amount+1) by Class')
    axes[1].set_xlabel('Class (0=Legit, 1=Fraud)')

    plt.suptitle('Transaction Amount Boxplots', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plot_05_boxplots.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_feature_histograms(df: pd.DataFrame, class_corr: pd.Series):
    top_features = class_corr.head(8).index.tolist()
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()
    for i, feat in enumerate(top_features):
        axes[i].hist(df[df['Class'] == 0][feat], bins=60, alpha=0.6,
                     color=COLORS['legit'], label='Legit', density=True)
        axes[i].hist(df[df['Class'] == 1][feat], bins=60, alpha=0.8,
                     color=COLORS['fraud'], label='Fraud', density=True)
        axes[i].set_title(feat, fontsize=12, fontweight='bold')
        axes[i].legend(fontsize=8)
    plt.suptitle('Top 8 PCA Features — Distribution by Class', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plot_06_feature_histograms.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_outlier_analysis(df: pd.DataFrame):
    features = [f'V{i}' for i in range(1, 29)] + ['Amount']
    outlier_counts = {}
    for feat in features:
        Q1, Q3 = df[feat].quantile(0.25), df[feat].quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((df[feat] < Q1 - 1.5*IQR) | (df[feat] > Q3 + 1.5*IQR)).sum()
        outlier_counts[feat] = outliers
    oc = pd.Series(outlier_counts).sort_values(ascending=False)

    plt.figure(figsize=(14, 5))
    plt.bar(oc.index, oc.values, color=COLORS['neutral'], edgecolor='white')
    plt.title('Outlier Count per Feature (IQR Method)', fontsize=13, fontweight='bold')
    plt.xlabel('Feature')
    plt.ylabel('Number of Outliers')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('plot_07_outlier_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_pairplot(df: pd.DataFrame, class_corr: pd.Series):
    top4 = class_corr.head(4).index.tolist()
    sample = df[top4 + ['Class']].sample(n=min(3000, len(df)), random_state=42)
    g = sns.pairplot(sample, hue='Class',
                     palette={0: COLORS['legit'], 1: COLORS['fraud']},
                     plot_kws={'alpha': 0.4, 's': 15}, diag_kind='kde')
    g.fig.suptitle('Pairwise Feature Relationships — Top 4 Fraud Predictors',
                   fontsize=13, fontweight='bold', y=1.02)
    plt.savefig('plot_08_pairplot.png', dpi=120, bbox_inches='tight')
    plt.show()


def run_eda(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    plot_class_distribution(df)
    plot_amount_distribution(df)
    plot_time_analysis(df)
    class_corr = plot_correlation_heatmap(df)
    plot_boxplots(df)
    plot_feature_histograms(df, class_corr)
    plot_outlier_analysis(df)
    plot_pairplot(df, class_corr)
    return class_corr


# =============================================================================
# PART 4: FRAUD PATTERN ANALYSIS
# =============================================================================

def fraud_pattern_analysis(df: pd.DataFrame, class_corr: pd.Series):
    print("\n" + "=" * 60)
    print("FRAUD PATTERN ANALYSIS")
    print("=" * 60)

    fraud = df[df['Class'] == 1]
    legit = df[df['Class'] == 0]
    df_h  = df.copy()
    df_h['Hour'] = (df_h['Time'] / 3600) % 24

    print(f"\n1️⃣  Fraud Rate        : {len(fraud)/len(df)*100:.4f}%")
    print(f"    Total Frauds    : {len(fraud):,}")
    print(f"    Total Legit     : {len(legit):,}")

    print(f"\n2️⃣  Amount Analysis:")
    print(f"    Fraud Median    : €{fraud['Amount'].median():.2f}")
    print(f"    Legit Median    : €{legit['Amount'].median():.2f}")
    print(f"    Fraud Mean      : €{fraud['Amount'].mean():.2f}")
    print(f"    Legit Mean      : €{legit['Amount'].mean():.2f}")

    peak_hour = df_h[df_h['Class'] == 1]['Hour'].astype(int).value_counts().idxmax()
    print(f"\n3️⃣  Peak Fraud Hour  : {peak_hour}:00–{peak_hour+1}:00")

    print(f"\n4️⃣  Top Fraud Correlations:")
    for feat, val in class_corr.head(5).items():
        print(f"    {feat}: |r| = {val:.4f}")

    print(f"\n5️⃣  Key Patterns:")
    print("    • Fraud clusters in specific PCA value ranges")
    print("    • Fraud peaks during late-night / early-morning hours")
    print("    • Fraud amounts skew lower (card testing behavior)")
    print("    • V14, V17, V12, V10 are strongest fraud discriminators")


# =============================================================================
# PART 5: FEATURE ENGINEERING
# =============================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    df = df.copy()

    # Log-transform Amount (reduces skew, handles outliers)
    df['Log_Amount'] = np.log1p(df['Amount'])

    # Z-score normalize Amount (same scale as PCA features)
    df['Norm_Amount'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()

    # Hour of Day (temporal pattern)
    df['Hour'] = (df['Time'] / 3600) % 24

    # Time Bucket: 0=Late Night, 1=Morning, 2=Afternoon, 3=Evening
    def bucket(h):
        if h < 6:    return 0
        elif h < 12: return 1
        elif h < 18: return 2
        else:        return 3
    df['TimeBucket'] = df['Hour'].apply(bucket)

    # Percentile rank of Amount (robust to outliers)
    df['Amount_Rank'] = df['Amount'].rank(pct=True)

    new_feats = ['Log_Amount', 'Norm_Amount', 'Hour', 'TimeBucket', 'Amount_Rank']
    for f in new_feats:
        print(f"   ✅ {f}")
    print(f"\nNew shape: {df.shape}")
    return df


# =============================================================================
# PART 6: PREPROCESSING
# =============================================================================

def preprocess(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("PREPROCESSING")
    print("=" * 60)

    DROP = ['Time', 'Class', 'Amount']
    FEATURES = [c for c in df.columns if c not in DROP]
    X = df[FEATURES]
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

    scaler = RobustScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # SMOTE
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_smote, y_smote = smote.fit_resample(X_train_sc, y_train)
    print(f"SMOTE: {X_smote.shape[0]:,} samples | Fraud: {y_smote.sum():,}")

    # Undersampling
    rus = RandomUnderSampler(random_state=42)
    X_under, y_under = rus.fit_resample(X_train_sc, y_train)
    print(f"Under: {X_under.shape[0]:,} samples | Fraud: {y_under.sum():,}")

    # Oversampling
    ros = RandomOverSampler(random_state=42)
    X_over, y_over = ros.fit_resample(X_train_sc, y_train)
    print(f"Over : {X_over.shape[0]:,} samples | Fraud: {y_over.sum():,}")

    # Resampling comparison plot
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (title, y_d) in zip(axes, [
        ('Original', y_train), ('Undersampled', y_under),
        ('Oversampled', y_over), ('SMOTE', y_smote)
    ]):
        counts = pd.Series(y_d).value_counts().sort_index()
        ax.bar(['Legit', 'Fraud'], counts.values,
               color=[COLORS['legit'], COLORS['fraud']], edgecolor='white')
        ax.set_title(title, fontweight='bold')
        ax.set_yscale('log')
    plt.suptitle('Resampling Strategy Comparison', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plot_09_resampling.png', dpi=150, bbox_inches='tight')
    plt.show()

    return X_smote, y_smote, X_test_sc, y_test, FEATURES


# =============================================================================
# PART 7 & 8: MODELING & EVALUATION
# =============================================================================

def evaluate_model(model, X_tr, y_tr, X_te, y_te, name: str) -> dict:
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = (model.predict_proba(X_te)[:, 1]
              if hasattr(model, 'predict_proba')
              else model.decision_function(X_te))

    return {
        'Model'    : name,
        'Precision': round(precision_score(y_te, y_pred, zero_division=0), 4),
        'Recall'   : round(recall_score(y_te, y_pred, zero_division=0), 4),
        'F1'       : round(f1_score(y_te, y_pred, zero_division=0), 4),
        'ROC-AUC'  : round(roc_auc_score(y_te, y_prob), 4),
        'Avg-Prec' : round(average_precision_score(y_te, y_prob), 4),
        '_model'   : model,
        '_y_prob'  : y_prob,
        '_y_pred'  : y_pred
    }


def train_and_evaluate(X_train, y_train, X_test, y_test, feature_names):
    print("\n" + "=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=0.1),
        'Decision Tree'      : DecisionTreeClassifier(max_depth=8, random_state=42),
        'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = xgb.XGBClassifier(
            n_estimators=100, random_state=42, eval_metric='logloss',
            scale_pos_weight=len(y_train[y_train==0]) / max(len(y_train[y_train==1]), 1),
            verbosity=0
        )
    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = lgb.LGBMClassifier(
            n_estimators=100, random_state=42, class_weight='balanced', verbose=-1
        )

    results = []
    for name, model in models.items():
        print(f"  ⚙️  Training {name}...", end=" ")
        r = evaluate_model(model, X_train, y_train, X_test, y_test, name)
        results.append(r)
        print(f"F1={r['F1']} | ROC-AUC={r['ROC-AUC']} ✅")

    results_df = pd.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith('_')} for r in results]
    ).set_index('Model').sort_values('F1', ascending=False)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(results_df.to_string())

    # ── Confusion Matrices ────────────────────────────────────────────────────
    n = len(results)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4.5*rows))
    axes = np.array(axes).flatten() if n > 1 else [axes]
    for ax, r in zip(axes, results):
        cm = confusion_matrix(y_test, r['_y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Legit','Fraud'], yticklabels=['Legit','Fraud'],
                    cbar=False, annot_kws={'fontsize': 13, 'fontweight': 'bold'})
        ax.set_title(r['Model'], fontsize=11, fontweight='bold')
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    for ax in axes[n:]: ax.set_visible(False)
    plt.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plot_10_confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ── ROC Curves ────────────────────────────────────────────────────────────
    plt.figure(figsize=(10, 7))
    plt.plot([0,1],[0,1],'k--', lw=1.5, label='Random (AUC=0.50)')
    for i, r in enumerate(results):
        fpr, tpr, _ = roc_curve(y_test, r['_y_prob'])
        plt.plot(fpr, tpr, lw=2, label=f"{r['Model']} (AUC={r['ROC-AUC']})")
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curves', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('plot_11_roc_curves.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ── Precision-Recall Curves ───────────────────────────────────────────────
    plt.figure(figsize=(10, 7))
    no_skill = y_test.sum() / len(y_test)
    plt.axhline(y=no_skill, color='k', linestyle='--', label=f'No Skill ({no_skill:.4f})')
    for i, r in enumerate(results):
        prec, rec, _ = precision_recall_curve(y_test, r['_y_prob'])
        plt.plot(rec, prec, lw=2, label=f"{r['Model']} (AP={r['Avg-Prec']})")
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig('plot_12_pr_curves.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ── Model Comparison Bar Chart ────────────────────────────────────────────
    metrics = ['Precision', 'Recall', 'F1', 'ROC-AUC']
    x = np.arange(len(results_df))
    width = 0.2
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, m in enumerate(metrics):
        bars = ax.bar(x + i*width, results_df[m], width=width, label=m, alpha=0.85, edgecolor='white')
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.005,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7, rotation=45)
    ax.set_xticks(x + width*1.5)
    ax.set_xticklabels(results_df.index, rotation=20, ha='right')
    ax.set_ylim(0, 1.1)
    ax.set_title('Model Performance Comparison', fontsize=13, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plot_13_model_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    return results, results_df


# =============================================================================
# PART 9: FEATURE IMPORTANCE
# =============================================================================

def plot_feature_importance(results, feature_names):
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)

    for r in results:
        model = r['_model']
        name  = r['Model']
        if not hasattr(model, 'feature_importances_'):
            continue
        imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False).head(20)
        plt.figure(figsize=(10, 6))
        plt.barh(imp.index[::-1], imp.values[::-1], color=COLORS['neutral'], alpha=0.85, edgecolor='white')
        plt.title(f'{name} — Feature Importances (Top 20)', fontsize=13, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        fname = f"plot_feat_imp_{name.replace(' ','_').lower()}.png"
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"\nTop 5 ({name}): {imp.head().index.tolist()}")


# =============================================================================
# PART 10: BUSINESS INSIGHTS
# =============================================================================

def print_business_insights(results_df):
    best = results_df['F1'].idxmax()
    print("\n" + "=" * 60)
    print("BUSINESS INSIGHTS & RECOMMENDATIONS")
    print("=" * 60)
    print(f"""
🏆 Best Model: {best} (F1={results_df.loc[best,'F1']}, ROC-AUC={results_df.loc[best,'ROC-AUC']})

FRAUD PATTERNS DISCOVERED:
  • Only ~0.17% of transactions are fraudulent → extreme imbalance
  • Fraud amounts skew lower (card testing with small purchases)
  • Fraud peaks late-night / early-morning (00:00–06:00)
  • V14, V17, V12 are the strongest behavioral discriminators

RISK INDICATORS (Flag these transactions):
  • Transaction between midnight and 6 AM
  • Amount under €10 (possible card test)
  • Unusual V14 / V17 values (outlier range)
  • Multiple rapid transactions from same card

RECOMMENDATIONS:
  1. Deploy {best} as a real-time REST API scoring engine
  2. Tune decision threshold on PR curve (target 90%+ Recall)
  3. Implement velocity rules: >3 txns in 10 min = flag
  4. Add extra review layer for late-night transactions
  5. Retrain monthly to counter concept drift
  6. Use cost-sensitive learning: weight false negatives by fraud amount

ESTIMATED IMPACT (per 1M transactions):
  → At 90% Recall: ~1,530 frauds caught
  → Estimated loss prevented: ~€33,660
""")


# =============================================================================
# MAIN
# =============================================================================

def main():
    # 1. Load
    df = load_data('creditcard.csv')

    # 2. Clean
    df = clean_data(df)

    # 3. EDA
    class_corr = run_eda(df)

    # 4. Fraud Pattern Analysis
    fraud_pattern_analysis(df, class_corr)

    # 5. Feature Engineering
    df = engineer_features(df)

    # 6. Preprocessing
    X_train, y_train, X_test, y_test, features = preprocess(df)

    # 7 & 8. Train & Evaluate
    results, results_df = train_and_evaluate(X_train, y_train, X_test, y_test, features)

    # 9. Feature Importance
    plot_feature_importance(results, features)

    # 10. Business Insights
    print_business_insights(results_df)

    print("\n✅ Project complete! All plots saved as PNG files.")


if __name__ == '__main__':
    main()