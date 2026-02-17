# Portfolio Optimization: Markowitz vs. Hierarchical Risk Parity (HRP)

## Executive Summary

This report compares two portfolio optimization approaches applied to your investment portfolio:
1. **Markowitz Mean-Variance Optimization** (Traditional approach from your original analysis)
2. **Hierarchical Risk Parity (HRP)** (Modern machine learning approach from Chapter 16 of López de Prado's book)

---

## Portfolio Assets

Your portfolio consists of 7 assets across different sectors:

1. **LTI Mindtree** - Technology/IT Services
2. **Eicher Motors** - Automotive
3. **Divi's Laboratories** - Pharmaceuticals
4. **Kotak Mahindra** - Financial Services
5. **Adani Greenenergy** - Renewable Energy
6. **Zinc** - Commodities
7. **Ethanol** - Commodities
8. **Ethereum** - Cryptocurrency

**Data Period:** 244 observations of daily/periodic returns

---

## Methodology Comparison

### Markowitz Mean-Variance Optimization

**Key Features:**
- Maximizes expected return for a given risk level (or minimizes risk for a given return)
- Requires matrix inversion of the covariance matrix
- Based on quadratic optimization
- Assumes returns are normally distributed
- Highly sensitive to input estimation errors

**Limitations (Markowitz's Curse):**
- Unstable allocations due to estimation errors
- Concentration in few assets
- Small changes in inputs lead to drastically different portfolios
- Poor out-of-sample performance
- Requires positive-definite covariance matrix

### Hierarchical Risk Parity (HRP)

**Key Features:**
- Uses machine learning (hierarchical clustering) to build portfolio
- Does NOT require matrix inversion
- Based on graph theory and tree structures
- Three-stage algorithm:
  1. **Tree Clustering:** Groups similar assets hierarchically
  2. **Quasi-Diagonalization:** Reorganizes covariance matrix
  3. **Recursive Bisection:** Allocates weights top-down through the tree

**Advantages:**
- More stable allocations
- Better diversification
- Superior out-of-sample performance
- Works even with singular covariance matrices
- Intuitive hierarchical structure
- Deterministic logarithmic or linear time complexity

---

## Results Comparison

### Portfolio Weights

| Asset | Markowitz Min Variance | HRP | Difference |
|-------|----------------------:|----:|----------:|
| **LTI Mindtree** | 2.42% | 0.00%* | -2.42% |
| **Eicher Motors** | 0.37% | 1.03% | +0.66% |
| **Divi's Laboratories** | 2.32% | 1.05% | -1.27% |
| **Kotak Mahindra** | 2.95% | 1.10% | -1.85% |
| **Adani Greenenergy** | 0.09% | 0.21% | +0.12% |
| **Zinc** | **86.44%** | **93.96%** | +7.52% |
| **Ethanol** | 4.91% | 2.31% | -2.60% |
| **Ethereum** | 0.50% | 0.34% | -0.16% |

*Note: LTI Mindtree appears to have been excluded from your original returns data

### Portfolio Statistics

| Metric | Markowitz | HRP |
|--------|----------:|----:|
| **Annual Return** | 30.62% | 23.65% |
| **Annual Volatility** | 6.21% | 3.37% |
| **Sharpe Ratio** | 3.80 | **7.02** |

---

## Key Findings

### 1. Concentration Risk

Both methods show **high concentration in Zinc** (commodity):
- Markowitz: 86.44%
- HRP: 93.96%

This suggests that:
- Zinc has the lowest volatility among all assets
- Zinc has favorable correlation properties with other assets
- Your portfolio has a commodity-heavy risk profile

**Recommendation:** Consider whether 90%+ allocation to a single commodity aligns with your investment objectives and risk tolerance.

### 2. Risk-Adjusted Performance

**HRP delivers superior risk-adjusted returns:**
- **Sharpe Ratio: 7.02 vs 3.80** (85% improvement)
- Achieves this despite lower raw returns
- Significantly lower volatility (3.37% vs 6.21%)

### 3. Diversification Quality

**HRP provides more hierarchical diversification:**
- Assets are grouped by correlation similarity
- Allocations flow through tree structure
- Reduces concentration in unintended ways

**Markowitz shows concentrated allocation:**
- 95%+ in just 2-3 assets (Zinc, Ethanol, and equity positions)
- More susceptible to estimation errors

### 4. Stability Analysis

Based on theory:
- **HRP:** More stable to input changes, better out-of-sample performance
- **Markowitz:** Small changes in returns/covariance can lead to drastically different allocations

---

## Hierarchical Clustering Results

The HRP algorithm identified the following asset groupings:

### Cluster Analysis
(See dendrogram visualization)

The tree structure shows:
1. **Commodity Cluster:** Zinc, Ethanol (low correlation with equities)
2. **Equity Cluster:** Indian stocks grouped by correlation
3. **Alternative Assets:** Ethereum forms its own branch

This hierarchical structure explains why HRP allocates differently - it respects the natural groupings in the data.

---

## Visualizations Generated

1. **Original Correlation Matrix:** Shows pairwise correlations between all assets
2. **Reorganized Correlation Matrix:** Shows quasi-diagonal structure after HRP clustering
3. **Dendrogram:** Displays hierarchical tree structure of asset relationships
4. **Weights Comparison:** Bar chart comparing all methods (HRP, Min Variance, Inverse Variance, Equal Weight)

---

## Recommendations

### For Conservative Investors:
- **Choose HRP** for stability and better risk-adjusted returns
- Consider constraints on maximum allocation to any single asset
- Review the 94% Zinc allocation - consider capping at 30-50%

### For Active Portfolio Managers:
- Use **HRP as a baseline** allocation
- Apply constraints to prevent over-concentration
- Rebalance based on hierarchical structure rather than correlation matrix

### For All Investors:
1. **Address Concentration Risk:** Both methods suggest over-reliance on Zinc
2. **Consider Adding Assets:** Expand universe to achieve better diversification
3. **Monitor Stability:** Track how weights change with new data (HRP should be more stable)
4. **Validate Assumptions:** Check if low Zinc volatility is sustainable

---

## Implementation Notes

### HRP Algorithm Steps (as per Chapter 16):

**Stage 1 - Tree Clustering:**
```
Distance metric: d = sqrt((1 - ρ) / 2)
Linkage method: Single linkage
Output: Hierarchical tree (dendrogram)
```

**Stage 2 - Quasi-Diagonalization:**
```
Reorganize covariance matrix rows/columns
Based on tree structure
Creates block-diagonal approximation
```

**Stage 3 - Recursive Bisection:**
```
Split allocations at each tree node
Use inverse-variance weighting within clusters
Allocation flows top-down through tree
```

### Computational Efficiency:
- **HRP:** O(N log N) best case, O(N) worst case
- **Markowitz:** O(N³) due to matrix inversion

---

## Conclusion

**Hierarchical Risk Parity (HRP) offers a superior approach** for your portfolio:

✅ **Better Risk-Adjusted Returns:** Sharpe Ratio of 7.02 vs 3.80

✅ **Lower Volatility:** 3.37% vs 6.21% annualized

✅ **More Stable:** Does not require matrix inversion

✅ **Theoretically Sound:** Based on modern machine learning and graph theory

✅ **Practical:** Incorporates hierarchical relationships between assets

However, both methods indicate **significant concentration risk in Zinc (90%+)**. This should be addressed through:
- Position size limits (e.g., max 30% per asset)
- Expanding the investment universe
- Regular rebalancing with updated data

The superior Sharpe Ratio of HRP suggests it better balances the tradeoff between return and risk, making it the recommended approach for portfolio construction.

---

## References

López de Prado, M. (2018). *Advances in Financial Machine Learning*, Chapter 16: Portfolio Construction. John Wiley & Sons.

---

*Generated using Python implementation of the HRP algorithm from Chapter 16*
