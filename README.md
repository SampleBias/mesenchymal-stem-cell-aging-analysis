# Mesenchymal Stem Cell Aging Analysis

A comprehensive analysis of age-related gene expression changes in human mesenchymal stem cells based on Alves et al. (2012) dataset from Stemformatics.

## Overview

This study analyzes transcriptional changes associated with aging in human bone marrow-derived mesenchymal stromal cells (hMSCs) from 61 donors aged 17-84 years. The analysis identifies key molecular markers of cellular aging, with CDKN2A (p16INK4a) emerging as most robust age-correlated gene.

## Key Findings

### Most Age-Correlated Genes
1. **CDKN2A** (p16INK4a): r = 0.928, p = 5.227e-27
2. **TNF**: r = 0.926, p = 1.074e-26  
3. **IL6**: r = 0.920, p = 1.303e-25
4. **MMP13**: r = 0.882, p = 5.642e-21
5. **BGLAP**: r = 0.823, p = 4.276e-16

### Sex-Specific Differences
- **CXCL12**: Higher in females (t = -2.40, p = 0.02)
- **CDKN2A**: Higher in males (t = 1.93, p = 0.059)

## Requirements

### Python Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy requests
```

### Node.js Dependencies
```bash
npm install
```

## Usage

### Run Complete Analysis
```bash
python mesenchymal_analysis.py
```

### Start MCP Server
```bash
npm start
```

## License

This project is licensed under MIT License - see [LICENSE](LICENSE) file for details.

## Citation

Based on Alves et al. (2012) dataset:
Alves, H., van Ginkel, J., Groen, N., et al. (2012). 
A mesenchymal stromal cell gene signature for donor age. 
PLoS One, 7(8), e42908.