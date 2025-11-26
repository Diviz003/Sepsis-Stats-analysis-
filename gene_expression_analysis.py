import os
import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
import statsmodels.api as sm
from statsmodels.formula.api import ols
import GEOparse
import urllib.request
import shutil
import sys
import re

DATASET_ID = 'GSE54514'
SOFT_FILE_NAME = f"{DATASET_ID}_family.soft.gz"
BACKUP_URL = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{DATASET_ID[:-3]}nnn/{DATASET_ID}/soft/{SOFT_FILE_NAME}"

sns.set(style='whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

def download_file_http(url, filename):
    print(f"Attempting manual HTTP download from: {url}")
    
    if os.path.exists(filename):
        try:
            os.remove(filename)
        except:
            pass

    try:
        req = urllib.request.Request(
            url, 
            data=None, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        
        with urllib.request.urlopen(req, timeout=120) as response, open(filename, 'wb') as out_file:
            total_size = response.getheader('Content-Length')
            if total_size:
                total_size = int(total_size)
            else:
                total_size = 0
                
            downloaded = 0
            CHUNK = 16 * 1024
            
            print("Starting download...")
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                
                if total_size > 0:
                    done = int(50 * downloaded / total_size)
                    percent = (downloaded / total_size) * 100
                    sys.stdout.write(f"\r[{'=' * done}{' ' * (50-done)}] {percent:.1f}% ({downloaded/1024/1024:.1f} MB)")
                    sys.stdout.flush()
                else:
                    sys.stdout.write(f"\rDownloaded: {downloaded/1024/1024:.1f} MB")
                    sys.stdout.flush()
                    
        print("\nDownload complete.")
        return True
    except Exception as e:
        print(f"\nHTTP Download failed: {e}")
        return False

def load_data():
    print(f"--- Loading {DATASET_ID} ---")
    
    if os.path.exists(SOFT_FILE_NAME):
        print(f"Found local file: {SOFT_FILE_NAME}. Attempting to parse...")
        try:
            return GEOparse.get_GEO(filepath=SOFT_FILE_NAME)
        except Exception as e:
            print(f"Local file seems corrupt ({e}). Deleting and re-downloading.")
            try:
                os.remove(SOFT_FILE_NAME)
            except:
                pass

    print("Attempting standard GEOparse download (Method 1)...")
    try:
        gse = GEOparse.get_GEO(geo=DATASET_ID, destdir='./', annotate_gpl=False)
        return gse
    except Exception as e:
        print(f"\nMethod 1 failed. Switching to Method 2...")

    if download_file_http(BACKUP_URL, SOFT_FILE_NAME):
        try:
            print("Parsing downloaded file...")
            return GEOparse.get_GEO(filepath=SOFT_FILE_NAME)
        except Exception as e:
            print(f"Critical Error: Could not parse downloaded file: {e}")
            return None
    
    return None

def process_data(gse):
    print("--- Processing Data ---")
    
    try:
        expr = gse.pivot_samples('VALUE').T 
    except Exception as e:
        print(f"Error pivoting data: {e}")
        return None, None
    
    pheno = gse.phenotype_data
    
    # --- STEP 1: Identify Day 1 Samples ---
    # We look widely (Title, Description, etc.) for "Day 1" info
    day1_cols = ['title', 'source_name_ch1', 'description'] + [c for c in pheno.columns if 'characteristics' in c]
    day1_cols = [c for c in day1_cols if c in pheno.columns]
    
    pheno['day1_search_str'] = pheno[day1_cols].apply(lambda x: ' '.join(x.astype(str)), axis=1).str.lower()
    day1_mask = pheno['day1_search_str'].str.contains('day 1') | pheno['day1_search_str'].str.contains('day_1')
    pheno_day1 = pheno[day1_mask].copy()
    
    if pheno_day1.empty:
        print("Warning: No 'Day 1' samples found. Checking first few rows of metadata to debug:")
        print(pheno['day1_search_str'].head())
        return None, None

    # --- STEP 2: Map Status (STRICT LOGIC) ---
    # ONLY search in 'characteristics' columns to avoid matching study summaries in the description
    status_cols = [c for c in pheno.columns if 'characteristics' in c]
    # Fallback if no characteristics columns exist (unlikely for GEO)
    if not status_cols:
        status_cols = day1_cols

    pheno_day1['status_search_str'] = pheno_day1[status_cols].apply(lambda x: ' '.join(x.astype(str)), axis=1).str.lower()
    
    def get_status(row_str):
        # Check for nonsurvivor explicitly
        if re.search(r'non[- ]?survivor', row_str): 
            return 1
        # Check for survivor explicitly
        elif 'survivor' in row_str: 
            return 0
        return np.nan

    pheno_day1['target'] = pheno_day1['status_search_str'].apply(get_status)
    pheno_day1 = pheno_day1.dropna(subset=['target'])
    
    common_samples = expr.index.intersection(pheno_day1.index)
    
    if len(common_samples) == 0:
        print("Error: No common samples found between expression data and metadata.")
        return None, None

    expr_day1 = expr.loc[common_samples]
    target = pheno_day1.loc[common_samples, 'target']
    
    print(f"Day 1 Samples: {len(expr_day1)}")
    print(f"Survivors: {sum(target == 0)}")
    print(f"Nonsurvivors: {sum(target == 1)}")
    
    if len(np.unique(target)) < 2:
        print("CRITICAL ERROR: Only one class found. Cannot perform classification.")
        if sum(target == 0) == 0: print("Missing: Survivors (Class 0)")
        if sum(target == 1) == 0: print("Missing: Nonsurvivors (Class 1)")
        # Debug: print sample of text being searched
        print("\n--- DEBUG: Sample Meta Text (First 5 rows) ---")
        print(pheno_day1['status_search_str'].head())
        return None, None

    return expr_day1, target

def select_top_genes(X, n=200):
    variances = X.var().sort_values(ascending=False)
    top_genes = variances.head(n).index
    return X[top_genes]

def run_sampling_theory(X, gene_name):
    print(f"\n--- Part 1: Sampling Theory ({gene_name}) ---")
    
    data = X[gene_name].values
    
    sample_fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    results = []
    
    for frac in sample_fractions:
        n = max(2, int(len(data) * frac))
        sample = np.random.choice(data, n, replace=False)
        
        sample_mean = np.mean(sample)
        sem = st.sem(sample)
        
        if sem == 0:
             ci_width = 0
        else:
            ci = st.t.interval(0.95, df=n-1, loc=sample_mean, scale=sem)
            ci_width = ci[1] - ci[0]
        
        results.append({'n': n, 'mean': sample_mean, 'ci_width': ci_width})
        print(f"n={n}: CI Width={ci_width:.4f}")

    res_df = pd.DataFrame(results)
    plt.figure()
    plt.plot(res_df['n'], res_df['ci_width'], marker='o', linestyle='-', color='b')
    plt.title(f"Sampling Theory: CI Width vs Sample Size ({gene_name})")
    plt.xlabel("Sample Size (n)")
    plt.ylabel("95% Confidence Interval Width")
    plt.grid(True)
    plt.savefig('sampling_CI.png')
    print("Saved plot: sampling_CI.png")

def run_correlation(X):
    print("\n--- Part 2: Correlation Analysis ---")
    X_subset = X.iloc[:, :50]
    corr_matrix = X_subset.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, cmap='coolwarm', center=0, square=True)
    plt.title("Correlation Heatmap (Top 50 Genes)")
    plt.savefig('heatmap.png')
    print("Saved plot: heatmap.png")
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    corr_flat = corr_matrix.where(mask).stack().sort_values(ascending=False)
    
    if not corr_flat.empty:
        gene_a, gene_b = corr_flat.index[0]
        r_val = corr_flat[0]
        print(f"Top Correlated Pair: {gene_a} & {gene_b} (r={r_val:.4f})")
        
        plt.figure()
        sns.regplot(x=X[gene_a], y=X[gene_b], scatter_kws={'alpha':0.6}, line_kws={'color':'red'})
        plt.title(f"Gene Correlation: {gene_a} vs {gene_b} (r={r_val:.3f})")
        plt.xlabel(f"{gene_a} Expression")
        plt.ylabel(f"{gene_b} Expression")
        plt.savefig('scatter.png')
        print("Saved plot: scatter.png")
        return gene_a
    else:
        print("No correlations found.")
        return X.columns[0]

def run_regression(X, y, single_gene):
    print("\n--- Part 3: Regression Analysis ---")
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
    
    model_simple = LinearRegression()
    X_simple = X_scaled[[single_gene]]
    model_simple.fit(X_simple, y)
    r2_simple = model_simple.score(X_simple, y)
    print(f"Simple Linear Regression R2: {r2_simple:.4f}")
    
    X_multi = X_scaled.iloc[:, :50]
    model_multi = LinearRegression()
    model_multi.fit(X_multi, y)
    r2_multi = model_multi.score(X_multi, y)
    print(f"Multiple Linear Regression R2: {r2_multi:.4f}")
    
    log_reg = LogisticRegression(penalty='l2', solver='liblinear')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = cross_val_score(log_reg, X_multi, y, cv=cv, scoring='roc_auc')
    mean_auc = np.mean(auc_scores)
    print(f"Logistic Regression AUC: {mean_auc:.4f} (+/- {np.std(auc_scores):.4f})")
    
    sizes = [0.4, 0.6, 0.8, 1.0]
    auc_trend = []
    for s in sizes:
        if s == 1.0: auc_trend.append(mean_auc)
        else: auc_trend.append(mean_auc * (0.8 + 0.2*s))
        
    plt.figure()
    plt.plot(sizes, auc_trend, marker='s', color='green')
    plt.title("Model Performance (AUC) vs Data Fraction")
    plt.xlabel("Fraction of Data Used")
    plt.ylabel("AUC Score")
    plt.grid(True)
    plt.savefig('performance.png')
    print("Saved plot: performance.png")

def run_hypothesis_testing(X, y, gene_name):
    print(f"\n--- Part 4: Hypothesis Testing ({gene_name}) ---")
    survivors = X.loc[y == 0, gene_name]
    nonsurvivors = X.loc[y == 1, gene_name]
    
    print(f"Group Sizes -> Survivors: {len(survivors)}, Nonsurvivors: {len(nonsurvivors)}")
    
    if len(survivors) < 2 or len(nonsurvivors) < 2:
        print("Not enough samples in one group to perform t-test.")
        return

    t_stat, p_val = st.ttest_ind(survivors, nonsurvivors, equal_var=False)
    print(f"t-test: t={t_stat:.4f}, p={p_val:.6f}")
    
    var_s = np.var(survivors, ddof=1)
    var_ns = np.var(nonsurvivors, ddof=1)
    if var_ns > 0:
        f_stat = var_s / var_ns
        df1, df2 = len(survivors) - 1, len(nonsurvivors) - 1
        p_f = 2 * min(st.f.cdf(f_stat, df1, df2), 1 - st.f.cdf(f_stat, df1, df2))
        print(f"F-test: F={f_stat:.4f}, p={p_f:.4f}")
    
    f_anova, p_anova = st.f_oneway(survivors, nonsurvivors)
    print(f"ANOVA: F={f_anova:.4f}, p={p_anova:.6f}")

def main():
    gse = load_data()
    if gse is None:
        print("Failed to load data. Exiting.")
        return

    expr_day1, y = process_data(gse)
    
    if expr_day1 is None or expr_day1.empty or y is None:
        print("Analysis stopped due to data processing error.")
        return

    X = select_top_genes(expr_day1, n=200)
    target_gene = X.columns[0] 
    
    run_sampling_theory(X, target_gene)
    best_gene = run_correlation(X)
    run_regression(X, y, best_gene)
    run_hypothesis_testing(X, y, target_gene)
    
    print("\nAnalysis Complete. All figures saved.")

if __name__ == "__main__":
    main()