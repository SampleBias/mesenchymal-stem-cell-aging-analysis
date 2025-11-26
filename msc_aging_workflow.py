#!/usr/bin/env python3
"""
Standard MSC Aging Analysis Workflow
Adaptable analysis pipeline for mesenchymal stem cell aging studies

Usage:
    python msc_aging_workflow.py path/to/your/dataset.csv
"""

import sys
import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import warnings
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

class MSCAgingAnalyzer:
    """Standardized MSC aging analysis workflow"""
    
    def __init__(self, data_path, output_dir=None):
        self.data_path = data_path
        self.output_dir = output_dir or 'msc_aging_results'
        self.df = None
        self.gene_cols = []
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_and_validate_data(self):
        """Load dataset and validate required columns"""
        print("=== LOADING AND VALIDATING DATA ===")
        
        # Load data
        try:
            self.df = pd.read_csv(self.data_path)
        except Exception as e:
            raise ValueError(f"Error loading data: {e}")
        
        print(f"Dataset loaded: {self.df.shape}")
        
        # Validate required columns
        required_cols = ['Sample_ID', 'Age', 'Sex']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Basic data cleaning
        self.df = self.df.dropna(subset=['Age', 'Sex'])
        print(f"Samples after removing missing age/sex: {len(self.df)}")
        
        # Validate data ranges
        if len(self.df) < 30:
            print("WARNING: Sample size < 30, results may not be robust")
        
        if self.df['Age'].max() - self.df['Age'].min() < 20:
            print("WARNING: Age range < 20 years, limited ability to detect age effects")
        
        # Identify gene columns
        self.gene_cols = [col for col in self.df.columns if col not in ['Sample_ID', 'Age', 'Sex']]
        print(f"Genes identified for analysis: {len(self.gene_cols)}")
        
        # Quality control
        self._quality_check()
        
        return self.df
    
    def _quality_check(self):
        """Perform basic quality control"""
        print("\n=== QUALITY CONTROL ===")
        
        # Check missing data per gene
        missing_counts = self.df[self.gene_cols].isnull().sum()
        high_missing = missing_counts[missing_counts > len(self.df) * 0.1]
        
        if len(high_missing) > 0:
            print(f"WARNING: Genes with >10% missing data: {high_missing.index.tolist()}")
            self.gene_cols = [col for col in self.gene_cols if col not in high_missing.index]
            print(f"Retained {len(self.gene_cols)} genes after removing high-missing genes")
        
        # Check for extreme outliers
        outlier_genes = []
        for gene in self.gene_cols:
            z_scores = np.abs(stats.zscore(self.df[gene].dropna()))
            if (z_scores > 3).sum() > len(self.df) * 0.05:  # >5% extreme outliers
                outlier_genes.append(gene)
        
        if outlier_genes:
            print(f"WARNING: Genes with >5% extreme outliers: {outlier_genes}")
    
    def descriptive_analysis(self):
        """Generate descriptive statistics"""
        print("\n=== DESCRIPTIVE ANALYSIS ===")
        
        print(f"Sample size: {len(self.df)}")
        print(f"Age range: {self.df['Age'].min()} - {self.df['Age'].max()} years")
        print(f"Mean age: {self.df['Age'].mean():.1f} ± {self.df['Age'].std():.1f} years")
        print(f"Sex distribution: {self.df['Sex'].value_counts().to_dict()}")
        
        # Gene expression summary
        summary_stats = self.df[self.gene_cols].describe().T
        print("\nGene Expression Summary:")
        print(summary_stats[['mean', 'std', 'min', 'max']].round(3))
        
        return summary_stats
    
    def age_correlation_analysis(self):
        """Calculate correlations between gene expression and age"""
        print("\n=== AGE CORRELATION ANALYSIS ===")
        
        correlations = []
        for gene in self.gene_cols:
            valid_data = self.df[[gene, 'Age']].dropna()
            
            if len(valid_data) < 3:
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
        _, p_corrected, _, _ = multipletests(corr_df['P_value'], method='fdr_bh')
        corr_df['P_value_corrected'] = p_corrected
        
        # Sort by absolute correlation
        corr_df = corr_df.sort_values('Abs_Correlation', ascending=False)
        
        print("Top genes correlated with age:")
        for _, row in corr_df.head(10).iterrows():
            direction = "positive" if row['Correlation'] > 0 else "negative"
            print(f"{row['Gene']}: r={row['Correlation']:.3f} ({direction}), p={row['P_value_corrected']:.3e}")
        
        # Save correlations
        corr_df.to_csv(f"{self.output_dir}/age_correlations.csv", index=False)
        
        return corr_df
    
    def linear_regression_analysis(self, corr_df):
        """Linear regression analysis for age-related genes"""
        print("\n=== LINEAR REGRESSION ANALYSIS ===")
        
        regression_results = []
        
        # Select top 10 age-correlated genes
        top_genes = corr_df.head(10)['Gene'].tolist()
        
        for gene in top_genes:
            valid_data = self.df[[gene, 'Age']].dropna()
            X = valid_data[['Age']].values
            y = valid_data[gene].values
            
            if len(X) < 3:
                continue
                
            # Fit linear regression
            model = LinearRegression()
            model.fit(X, y)
            
            # Calculate R² and p-value
            r2 = model.score(X, y)
            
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
        
        regression_df = pd.DataFrame(regression_results)
        regression_df.to_csv(f"{self.output_dir}/linear_regression.csv", index=False)
        
        return regression_df
    
    def sex_specific_analysis(self, corr_df):
        """Sex-specific analysis of gene expression"""
        print("\n=== SEX-SPECIFIC ANALYSIS ===")
        
        # Filter to most age-correlated genes
        top_genes = corr_df.head(15)['Gene'].tolist()
        
        sex_results = []
        for gene in top_genes:
            male_data = self.df[self.df['Sex'] == 'Male'][gene].dropna()
            female_data = self.df[self.df['Sex'] == 'Female'][gene].dropna()
            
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
        _, p_corrected, _, _ = multipletests(sex_df['P_value'], method='fdr_bh')
        sex_df['P_value_corrected'] = p_corrected
        
        # Sort by significance
        sex_df = sex_df.sort_values('P_value_corrected')
        
        print("Top sex-differentiated genes:")
        for _, row in sex_df.head(5).iterrows():
            direction = "higher in males" if row['Male_Mean'] > row['Female_Mean'] else "higher in females"
            print(f"{row['Gene']}: {direction}, t={row['T_statistic']:.2f}, p={row['P_value_corrected']:.3e}, d={row['Cohens_d']:.3f}")
        
        sex_df.to_csv(f"{self.output_dir}/sex_analysis.csv", index=False)
        
        return sex_df
    
    def multivariate_analysis(self, corr_df):
        """Principal component analysis and clustering"""
        print("\n=== MULTIVARIATE ANALYSIS ===")
        
        # Select top age-correlated genes
        top_genes = corr_df.head(15)['Gene'].tolist()
        X = self.df[top_genes].dropna()
        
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
        age_corr = np.corrcoef(X_pca[:, 0], self.df.loc[X.index, 'Age'])[0, 1]
        print(f"PC1 correlation with age: {age_corr:.3f}")
        
        # K-means clustering
        kmeans = KMeans(n_clusters=3, random_state=42)
        clusters = kmeans.fit_predict(X_scaled)
        
        print(f"Cluster sizes: {np.bincount(clusters)}")
        
        return pca, X_pca, clusters, top_genes
    
    def create_visualizations(self, corr_df, regression_df, sex_df, pca, X_pca):
        """Generate comprehensive visualizations"""
        print("\n=== CREATING VISUALIZATIONS ===")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('MSC Aging Analysis: Age and Sex Effects on Gene Expression', fontsize=16, fontweight='bold')
        
        # 1. Age distribution
        axes[0, 0].hist(self.df['Age'], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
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
        
        for bar, corr in zip(bars, top_correlations):
            bar.set_color('red' if corr > 0 else 'blue')
        
        # 3. Scatter plot of most age-correlated gene
        top_gene = corr_df.iloc[0]['Gene']
        valid_data = self.df[[top_gene, 'Age']].dropna()
        
        scatter = axes[0, 2].scatter(valid_data['Age'], valid_data[top_gene], 
                                    c=self.df.loc[valid_data.index, 'Sex'].map({'Male': 'blue', 'Female': 'red'}),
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
        top_10_genes = corr_df.head(10)['Gene'].tolist()
        corr_matrix = self.df[top_10_genes].corr()
        
        im = axes[1, 0].imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        axes[1, 0].set_title('Gene Expression Correlation Matrix')
        axes[1, 0].set_xticks(range(len(top_10_genes)))
        axes[1, 0].set_yticks(range(len(top_10_genes)))
        axes[1, 0].set_xticklabels(top_10_genes, rotation=45, ha='right')
        axes[1, 0].set_yticklabels(top_10_genes)
        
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
        pca_df['Age'] = self.df.loc[self.df[top_genes[:15]].dropna().index, 'Age'].values
        pca_df['Sex'] = self.df.loc[self.df[top_genes[:15]].dropna().index, 'Sex'].values
        
        scatter_pca = axes[1, 2].scatter(pca_df['PC1'], pca_df['PC2'], 
                                        c=pca_df['Age'], cmap='viridis', 
                                        s=pca_df['Sex'].map({'Male': 60, 'Female': 80}),
                                        alpha=0.7, edgecolors='black')
        axes[1, 2].set_title('PCA of Gene Expression')
        axes[1, 2].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        axes[1, 2].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        
        cbar_pca = plt.colorbar(scatter_pca, ax=axes[1, 2], fraction=0.046, pad=0.04)
        cbar_pca.set_label('Age (years)')
        
        plt.tight_layout()
        output_path = f"{self.output_dir}/msc_aging_analysis.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()  # Close to free memory
        print(f"Visualization saved to: {output_path}")
        
        return top_gene
    
    def generate_report(self, corr_df, regression_df, sex_df, top_gene):
        """Generate comprehensive analysis report"""
        print("\n=== GENERATING REPORT ===")
        
        report = f"""# MSC Aging Analysis Report

## Dataset Overview
- Sample size: {len(self.df)}
- Age range: {self.df['Age'].min()} - {self.df['Age'].max()} years
- Mean age: {self.df['Age'].mean():.1f} ± {self.df['Age'].std():.1f} years
- Sex distribution: {self.df['Sex'].value_counts().to_dict()}
- Genes analyzed: {len(self.gene_cols)}

## Key Findings

### Most Age-Correlated Gene
- **{top_gene}**: r = {corr_df.iloc[0]['Correlation']:.3f}, p = {corr_df.iloc[0]['P_value_corrected']:.3e}
- Explains {regression_df[regression_df['Gene'] == top_gene]['R_squared'].iloc[0]:.1%} of age-related variance

### Top 10 Age-Correlated Genes
"""
        
        for i, (_, row) in enumerate(corr_df.head(10).iterrows(), 1):
            direction = "↑" if row['Correlation'] > 0 else "↓"
            report += f"{i}. {row['Gene']}: r = {row['Correlation']:.3f} {direction}, p = {row['P_value_corrected']:.3e}\n"
        
        report += "\n### Sex-Specific Differences\n"
        
        significant_sex = sex_df[sex_df['P_value_corrected'] < 0.05]
        if len(significant_sex) > 0:
            for _, row in significant_sex.iterrows():
                direction = "↑ in males" if row['Male_Mean'] > row['Female_Mean'] else "↑ in females"
                report += f"- {row['Gene']}: {direction}, p = {row['P_value_corrected']:.3e}, d = {row['Cohens_d']:.3f}\n"
        else:
            report += "- No significant sex differences detected after multiple testing correction\n"
        
        report += f"""
## Analysis Summary

This analysis identified {len(corr_df[corr_df['P_value_corrected'] < 0.05])} genes significantly correlated with donor age after FDR correction. 
The strongest age-associated marker was {top_gene}, suggesting its potential utility as a biomarker for MSC aging.

## Files Generated

- `{self.output_dir}/age_correlations.csv` - Complete correlation analysis
- `{self.output_dir}/linear_regression.csv` - Regression model results  
- `{self.output_dir}/sex_analysis.csv` - Sex-specific comparisons
- `{self.output_dir}/msc_aging_analysis.png` - Visualization summary
- `{self.output_dir}/msc_aging_report.md` - This report

## Interpretation Guidelines

### Correlation Strength
- |r| ≥ 0.7: Strong correlation
- 0.5 ≤ |r| < 0.7: Moderate correlation  
- 0.3 ≤ |r| < 0.5: Weak correlation
- |r| < 0.3: Negligible correlation

### Effect Size (Cohen's d)
- |d| ≥ 0.8: Large effect
- 0.5 ≤ |d| < 0.8: Medium effect
- 0.2 ≤ |d| < 0.5: Small effect
"""
        
        # Save report
        report_path = f"{self.output_dir}/msc_aging_report.md"
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"Report saved to: {report_path}")
        return report
    
    def run_complete_analysis(self):
        """Execute the complete analysis pipeline"""
        try:
            # Load and validate data
            self.load_and_validate_data()
            
            # Run analysis pipeline
            self.descriptive_analysis()
            corr_df = self.age_correlation_analysis()
            regression_df = self.linear_regression_analysis(corr_df)
            sex_df = self.sex_specific_analysis(corr_df)
            pca, X_pca, clusters, top_genes = self.multivariate_analysis(corr_df)
            top_gene = self.create_visualizations(corr_df, regression_df, sex_df, pca, X_pca)
            report = self.generate_report(corr_df, regression_df, sex_df, top_gene)
            
            print("\n=== ANALYSIS COMPLETE ===")
            print(f"Most age-correlated gene: {top_gene}")
            print(f"Results saved to: {self.output_dir}/")
            
            return {
                'correlations': corr_df,
                'regression': regression_df,
                'sex_analysis': sex_df,
                'top_gene': top_gene,
                'report': report,
                'output_dir': self.output_dir
            }
            
        except Exception as e:
            print(f"Error during analysis: {e}")
            raise


def main():
    """Main function for command line usage"""
    parser = argparse.ArgumentParser(description='Standard MSC Aging Analysis Workflow')
    parser.add_argument('data_file', help='Path to CSV dataset file')
    parser.add_argument('-o', '--output', help='Output directory name', default='msc_aging_results')
    parser.add_argument('-v', '--verbose', help='Verbose output', action='store_true')
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not os.path.exists(args.data_file):
        print(f"Error: Data file '{args.data_file}' not found")
        sys.exit(1)
    
    # Run analysis
    analyzer = MSCAgingAnalyzer(args.data_file, args.output)
    results = analyzer.run_complete_analysis()
    
    print(f"\nAnalysis completed successfully!")
    print(f"Check results in: {results['output_dir']}")


if __name__ == "__main__":
    main()