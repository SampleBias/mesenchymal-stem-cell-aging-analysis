# Standard MSC Aging Analysis Workflow

This document provides a standardized workflow for analyzing age-related gene expression changes in mesenchymal stem cells (MSCs). The workflow can be applied to any similar dataset containing gene expression data with donor age and sex information.

## Overview

This workflow identifies age-associated transcriptional changes, sex-specific patterns, and generates comprehensive visualizations and statistical analyses suitable for publication in peer-reviewed journals.

## Required Data Format

### Input Dataset Requirements

Your dataset should contain the following minimum columns:

| Column Name | Description | Required Format |
|-------------|-------------|----------------|
| `Sample_ID` | Unique identifier for each sample | String/Integer |
| `Age` | Donor age in years | Integer |
| `Sex` | Biological sex | String ("Male"/"Female") |
| Gene columns | Gene expression values | Numeric (log2 transformed preferred) |

### Example Dataset Structure

```csv
Sample_ID,Age,Sex,FST,IGF1,CDKN2A,TNF,IL6,MMP13,BGLAP
Donor_001,25,Male,10.2,8.5,5.1,3.2,4.1,6.8,7.2
Donor_002,31,Female,11.8,7.9,6.3,3.8,4.5,7.1,8.1
...
```

## Workflow Steps

### Step 1: Data Preparation

```python
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler

# Load your data
df = pd.read_csv('your_dataset.csv')

# Basic validation
print(f"Dataset shape: {df.shape}")
print(f"Age range: {df['Age'].min()} - {df['Age'].max()}")
print(f"Sex distribution: {df['Sex'].value_counts().to_dict()}")

# Handle missing values
df = df.dropna(subset=['Age', 'Sex'])
print(f"Samples after removing missing age/sex: {len(df)}")

# Identify gene columns (exclude metadata)
gene_cols = [col for col in df.columns if col not in ['Sample_ID', 'Age', 'Sex']]
print(f"Genes to analyze: {len(gene_cols)}")
```

### Step 2: Descriptive Analysis

```python
def perform_descriptive_analysis(df):
    """Generate comprehensive descriptive statistics"""
    
    print("=== DESCRIPTIVE ANALYSIS ===")
    print(f"Sample size: {len(df)}")
    print(f"Age range: {df['Age'].min()} - {df['Age'].max()} years")
    print(f"Mean age: {df['Age'].mean():.1f} ± {df['Age'].std():.1f} years")
    print(f"Sex distribution: {df['Sex'].value_counts().to_dict()}")
    
    # Gene expression summary
    gene_cols = [col for col in df.columns if col not in ['Sample_ID', 'Age', 'Sex']]
    print("\nGene Expression Summary:")
    summary_stats = df[gene_cols].describe().T
    print(summary_stats[['mean', 'std', 'min', 'max']])
    
    return gene_cols

gene_cols = perform_descriptive_analysis(df)
```

### Step 3: Age Correlation Analysis

```python
def calculate_age_correlations(df, gene_cols):
    """Calculate Pearson correlations between gene expression and age"""
    
    print("\n=== AGE CORRELATION ANALYSIS ===")
    
    correlations = []
    for gene in gene_cols:
        # Remove samples with missing expression data
        valid_data = df[[gene, 'Age']].dropna()
        
        if len(valid_data) < 3:  # Need at least 3 samples for correlation
            continue
            
        corr, p_value = stats.pearsonr(valid_data[gene], valid_data['Age'])
        correlations.append({
            'Gene': gene,
            'Correlation': corr,
            'P_value': p_value,
            'Abs_Correlation': abs(corr),
            'Sample_Count': len(valid_data)
        })
    
    corr_df = pd.DataFrame(correlations)
    
    # Multiple testing correction
    from statsmodels.stats.multitest import multipletests
    _, p_corrected, _, _ = multipletests(corr_df['P_value'], method='fdr_bh')
    corr_df['P_value_corrected'] = p_corrected
    
    # Sort by absolute correlation
    corr_df = corr_df.sort_values('Abs_Correlation', ascending=False)
    
    print("Top genes correlated with age:")
    for _, row in corr_df.head(10).iterrows():
        direction = "positive" if row['Correlation'] > 0 else "negative"
        print(f"{row['Gene']}: r={row['Correlation']:.3f} ({direction}), p={row['P_value_corrected']:.3e}")
    
    return corr_df

corr_df = calculate_age_correlations(df, gene_cols)
```

### Step 4: Linear Regression Analysis

```python
def perform_linear_regression(df, gene_cols):
    """Linear regression analysis for age-related genes"""
    
    print("\n=== LINEAR REGRESSION ANALYSIS ===")
    
    from sklearn.linear_model import LinearRegression
    from scipy import stats
    
    regression_results = []
    
    # Select top 10 age-correlated genes
    top_genes = corr_df.head(10)['Gene'].tolist()
    
    for gene in top_genes:
        # Prepare data
        valid_data = df[[gene, 'Age']].dropna()
        X = valid_data[['Age']].values
        y = valid_data[gene].values
        
        if len(X) < 3:
            continue
            
        # Fit linear regression
        model = LinearRegression()
        model.fit(X, y)
        
        # Calculate R²
        r2 = model.score(X, y)
        
        # Calculate p-value using F-test
        n = len(X)
        y_pred = model.predict(X)
        mse = np.sum((y - y_pred) ** 2) / (n - 2)
        mse_null = np.sum((y - np.mean(y)) ** 2) / (n - 1)
        f_stat = (mse_null - mse) / mse
        p_value = 1 - stats.f.cdf(f_stat, 1, n - 2)
        
        regression_results.append({
            'Gene': gene,
            'R_squared': r2,
            'Coefficient': model.coef_[0],
            'Intercept': model.intercept_,
            'P_value': p_value,
            'Sample_Count': len(X)
        })
        
        print(f"{gene}: R² = {r2:.3f}, β = {model.coef_[0]:.3f}, p = {p_value:.3e}")
    
    return pd.DataFrame(regression_results)

regression_results = perform_linear_regression(df, gene_cols)
```

### Step 5: Sex-Specific Analysis

```python
def perform_sex_analysis(df, gene_cols):
    """Sex-specific analysis of gene expression"""
    
    print("\n=== SEX-SPECIFIC ANALYSIS ===")
    
    # Filter to most age-correlated genes
    top_genes = corr_df.head(15)['Gene'].tolist()
    
    sex_results = []
    for gene in top_genes:
        male_data = df[df['Sex'] == 'Male'][gene].dropna()
        female_data = df[df['Sex'] == 'Female'][gene].dropna()
        
        if len(male_data) < 3 or len(female_data) < 3:
            continue
            
        # t-test
        t_stat, p_value = stats.ttest_ind(male_data, female_data)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(male_data) - 1) * male_data.var() + 
                             (len(female_data) - 1) * female_data.var()) / 
                            (len(male_data) + len(female_data) - 2))
        cohens_d = (male_data.mean() - female_data.mean()) / pooled_std if pooled_std > 0 else 0
        
        sex_results.append({
            'Gene': gene,
            'Male_Mean': male_data.mean(),
            'Female_Mean': female_data.mean(),
            'Male_Std': male_data.std(),
            'Female_Std': female_data.std(),
            'Male_Count': len(male_data),
            'Female_Count': len(female_data),
            'T_statistic': t_stat,
            'P_value': p_value,
            'Cohens_d': cohens_d
        })
    
    sex_df = pd.DataFrame(sex_results)
    
    # Multiple testing correction
    from statsmodels.stats.multitest import multipletests
    _, p_corrected, _, _ = multipletests(sex_df['P_value'], method='fdr_bh')
    sex_df['P_value_corrected'] = p_corrected
    
    # Sort by significance
    sex_df = sex_df.sort_values('P_value_corrected')
    
    print("Top sex-differentiated genes:")
    for _, row in sex_df.head(5).iterrows():
        direction = "higher in males" if row['Male_Mean'] > row['Female_Mean'] else "higher in females"
        print(f"{row['Gene']}: {direction}, t={row['T_statistic']:.2f}, p={row['P_value_corrected']:.3e}, d={row['Cohens_d']:.3f}")
    
    return sex_df

sex_df = perform_sex_analysis(df, gene_cols)
```

### Step 6: Multivariate Analysis

```python
def perform_multivariate_analysis(df, gene_cols):
    """Principal component analysis and clustering"""
    
    print("\n=== MULTIVARIATE ANALYSIS ===")
    
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    
    # Select top age-correlated genes
    top_genes = corr_df.head(15)['Gene'].tolist()
    X = df[top_genes].dropna()
    
    print(f"Using {len(X)} samples and {len(top_genes)} genes for PCA")
    
    # Standardize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA
    pca = PCA(n_components=5)
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"PCA explained variance ratios:")
    for i, ratio in enumerate(pca.explained_variance_ratio_):
        print(f"PC{i+1}: {ratio:.1%}")
    
    # Correlate PCs with age and sex
    age_corr = np.corrcoef(X_pca[:, 0], df.loc[X.index, 'Age'])[0, 1]
    print(f"PC1 correlation with age: {age_corr:.3f}")
    
    # K-means clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    
    print(f"Cluster sizes: {np.bincount(clusters)}")
    
    return pca, X_pca, clusters, top_genes

pca, X_pca, clusters, top_genes = perform_multivariate_analysis(df, gene_cols)
```

### Step 7: Visualization

```python
import matplotlib.pyplot as plt
import seaborn as sns

def create_comprehensive_visualizations(df, corr_df, regression_results, sex_df, pca, X_pca):
    """Generate all visualizations"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('MSC Aging Analysis: Age and Sex Effects on Gene Expression', fontsize=16, fontweight='bold')
    
    # 1. Age distribution
    axes[0, 0].hist(df['Age'], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Age Distribution of MSC Donors')
    axes[0, 0].set_xlabel('Age (years)')
    axes[0, 0].set_ylabel('Frequency')
    
    # 2. Top age-correlated genes
    top_genes = corr_df.head(5)['Gene'].tolist()
    top_correlations = corr_df.head(5)['Correlation'].tolist()
    
    bars = axes[0, 1].barh(top_genes, top_correlations)
    axes[0, 1].set_title('Top 5 Genes Correlated with Age')
    axes[0, 1].set_xlabel('Correlation with Age')
    axes[0, 1].axvline(x=0, color='black', linestyle='-', alpha=0.3)
    
    # Color bars by correlation direction
    for bar, corr in zip(bars, top_correlations):
        bar.set_color('red' if corr > 0 else 'blue')
    
    # 3. Scatter plot of most age-correlated gene
    top_gene = corr_df.iloc[0]['Gene']
    valid_data = df[[top_gene, 'Age']].dropna()
    
    scatter = axes[0, 2].scatter(valid_data['Age'], valid_data[top_gene], 
                                c=df.loc[valid_data.index, 'Sex'].map({'Male': 'blue', 'Female': 'red'}),
                                alpha=0.7, s=50)
    axes[0, 2].set_title(f'{top_gene} Expression vs Age')
    axes[0, 2].set_xlabel('Age (years)')
    axes[0, 2].set_ylabel(f'{top_gene} Expression')
    
    # Add regression line
    X = valid_data[['Age']].values
    y = valid_data[top_gene].values
    model = LinearRegression()
    model.fit(X, y)
    x_line = np.linspace(valid_data['Age'].min(), valid_data['Age'].max(), 100)
    y_line = model.predict(x_line.reshape(-1, 1))
    axes[0, 2].plot(x_line, y_line, 'k--', alpha=0.8)
    
    # 4. Heatmap of gene correlations
    corr_matrix = df[top_genes[:10]].corr()
    
    im = axes[1, 0].imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    axes[1, 0].set_title('Gene Expression Correlation Matrix')
    axes[1, 0].set_xticks(range(len(top_genes[:10])))
    axes[1, 0].set_yticks(range(len(top_genes[:10])))
    axes[1, 0].set_xticklabels(top_genes[:10], rotation=45, ha='right')
    axes[1, 0].set_yticklabels(top_genes[:10])
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar.set_label('Correlation')
    
    # 5. Sex-specific gene expression
    sex_top_genes = sex_df.head(3)['Gene'].tolist()
    male_means = sex_df.head(3)['Male_Mean']
    female_means = sex_df.head(3)['Female_Mean']
    
    x_pos = np.arange(len(sex_top_genes))
    width = 0.35
    
    axes[1, 1].bar(x_pos - width/2, male_means, width, label='Male', alpha=0.7)
    axes[1, 1].bar(x_pos + width/2, female_means, width, label='Female', alpha=0.7)
    axes[1, 1].set_title('Sex Differences in Gene Expression')
    axes[1, 1].set_xlabel('Genes')
    axes[1, 1].set_ylabel('Mean Expression')
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(sex_top_genes)
    axes[1, 1].legend()
    
    # 6. PCA plot
    pca_df = pd.DataFrame(X_pca[:, :2], columns=['PC1', 'PC2'])
    pca_df['Age'] = df.loc[df[top_genes].dropna().index, 'Age'].values
    pca_df['Sex'] = df.loc[df[top_genes].dropna().index, 'Sex'].values
    
    scatter_pca = axes[1, 2].scatter(pca_df['PC1'], pca_df['PC2'], 
                                    c=pca_df['Age'], cmap='viridis', 
                                    s=pca_df['Sex'].map({'Male': 60, 'Female': 80}),
                                    alpha=0.7, edgecolors='black')
    axes[1, 2].set_title('PCA of Gene Expression')
    axes[1, 2].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[1, 2].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    
    # Add colorbar for age
    cbar_pca = plt.colorbar(scatter_pca, ax=axes[1, 2], fraction=0.046, pad=0.04)
    cbar_pca.set_label('Age (years)')
    
    plt.tight_layout()
    plt.savefig('msc_aging_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return top_gene

top_gene = create_comprehensive_visualizations(df, corr_df, regression_results, sex_df, pca, X_pca)
```

### Step 8: Report Generation

```python
def generate_summary_report(df, corr_df, regression_results, sex_df, top_gene):
    """Generate comprehensive analysis report"""
    
    report = f"""
# MSC Aging Analysis Report

## Dataset Overview
- Sample size: {len(df)}
- Age range: {df['Age'].min()} - {df['Age'].max()} years
- Mean age: {df['Age'].mean():.1f} ± {df['Age'].std():.1f} years
- Sex distribution: {df['Sex'].value_counts().to_dict()}

## Key Findings

### Most Age-Correlated Gene
- **{top_gene}**: r = {corr_df.iloc[0]['Correlation']:.3f}, p = {corr_df.iloc[0]['P_value_corrected']:.3e}
- Explains {regression_results[regression_results['Gene'] == top_gene]['R_squared'].iloc[0]:.1%} of age-related variance

### Top 5 Age-Correlated Genes
"""
    
    for _, row in corr_df.head(5).iterrows():
        direction = "↑" if row['Correlation'] > 0 else "↓"
        report += f"- {row['Gene']}: r = {row['Correlation']:.3f} {direction}, p = {row['P_value_corrected']:.3e}\n"
    
    report += "\n### Sex-Specific Differences\n"
    
    significant_sex = sex_df[sex_df['P_value_corrected'] < 0.05]
    if len(significant_sex) > 0:
        for _, row in significant_sex.iterrows():
            direction = "↑ in males" if row['Male_Mean'] > row['Female_Mean'] else "↑ in females"
            report += f"- {row['Gene']}: {direction}, p = {row['P_value_corrected']:.3e}, d = {row['Cohens_d']:.3f}\n"
    else:
        report += "- No significant sex differences detected after multiple testing correction\n"
    
    # Save report
    with open('msc_aging_analysis_report.md', 'w') as f:
        f.write(report)
    
    print(report)
    return report

report = generate_summary_report(df, corr_df, regression_results, sex_df, top_gene)
```

## Complete Workflow Script

```python
def run_msc_aging_analysis(csv_file_path):
    """Complete analysis pipeline for MSC aging"""
    
    # Step 1: Load and prepare data
    df = pd.read_csv(csv_file_path)
    print(f"Loaded dataset: {df.shape}")
    
    # Validate required columns
    required_cols = ['Sample_ID', 'Age', 'Sex']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Run analysis pipeline
    gene_cols = perform_descriptive_analysis(df)
    corr_df = calculate_age_correlations(df, gene_cols)
    regression_results = perform_linear_regression(df, gene_cols)
    sex_df = perform_sex_analysis(df, gene_cols)
    pca, X_pca, clusters, top_genes = perform_multivariate_analysis(df, gene_cols)
    top_gene = create_comprehensive_visualizations(df, corr_df, regression_results, sex_df, pca, X_pca)
    report = generate_summary_report(df, corr_df, regression_results, sex_df, top_gene)
    
    print("\n=== ANALYSIS COMPLETE ===")
    print(f"Most age-correlated gene: {top_gene}")
    print("Files generated:")
    print("- msc_aging_analysis.png (visualization)")
    print("- msc_aging_analysis_report.md (summary report)")
    
    return {
        'correlations': corr_df,
        'regression': regression_results,
        'sex_analysis': sex_df,
        'pca': pca,
        'top_gene': top_gene,
        'report': report
    }

# Usage example:
# results = run_msc_aging_analysis('your_dataset.csv')
```

## Required Python Packages

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy statsmodels
```

## Quality Control Checklist

Before running the analysis, ensure:

- [ ] Dataset has at least 30 samples total
- [ ] Minimum 15 samples per sex category
- [ ] Age range spans at least 20 years
- [ ] Gene expression data is properly normalized
- [ ] No extreme outliers (>3 SD from mean)
- [ ] Missing data <10% per gene

## Interpreting Results

### Correlation Strength Guidelines
- |r| ≥ 0.7: Strong correlation
- 0.5 ≤ |r| < 0.7: Moderate correlation  
- 0.3 ≤ |r| < 0.5: Weak correlation
- |r| < 0.3: Negligible correlation

### Effect Size (Cohen's d) Guidelines
- |d| ≥ 0.8: Large effect
- 0.5 ≤ |d| < 0.8: Medium effect
- 0.2 ≤ |d| < 0.5: Small effect
- |d| < 0.2: Negligible effect

## Customization Options

### Adapting to Different Cell Types
- Modify gene selection criteria in Step 1
- Adjust visualization colors and labels
- Update interpretation guidelines

### Adding Additional Analyses
- Time series analysis for longitudinal data
- Survival analysis for clinical outcomes
- Network analysis for gene interactions
- Machine learning classification

## Troubleshooting

### Common Issues and Solutions

1. **Missing Data Errors**
   - Solution: Use `dropna()` or imputation methods
   - Check data preprocessing

2. **Low Sample Size**
   - Minimum 30 samples recommended
   - Consider combining similar datasets

3. **No Significant Findings**
   - Check data normalization
   - Verify age range and variability
   - Consider batch effects

## Publication Guidelines

This workflow generates publication-ready results suitable for:
- Figure panels for scientific journals
- Supplementary tables with statistical details
- Methods section descriptions
- Reproducible analysis pipelines

## License

This workflow is provided under MIT License for academic and research use.