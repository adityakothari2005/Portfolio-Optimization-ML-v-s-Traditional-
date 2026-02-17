"""
Hierarchical Risk Parity (HRP) Portfolio Optimizer
Based on Chapter 16 of "Advances in Financial Machine Learning" by Marcos López de Prado
"""

import pandas as pd
import numpy as np
import scipy.cluster.hierarchy as sch
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform
import warnings
warnings.filterwarnings('ignore')


def getIVP(cov, **kwargs):
    """
    Compute the inverse-variance portfolio
    """
    ivp = 1. / np.diag(cov)
    ivp /= ivp.sum()
    return ivp


def getClusterVar(cov, cItems):
    """
    Compute variance per cluster
    """
    cov_ = cov.loc[cItems, cItems]  # matrix slice
    w_ = getIVP(cov_).reshape(-1, 1)
    cVar = np.dot(np.dot(w_.T, cov_), w_)[0, 0]
    return cVar


def getQuasiDiag(link):
    """
    Sort clustered items by distance (quasi-diagonalization)
    """
    link = link.astype(int)
    sortIx = pd.Series([link[-1, 0], link[-1, 1]])
    numItems = link[-1, 3]  # number of original items
    
    while sortIx.max() >= numItems:
        sortIx.index = range(0, sortIx.shape[0] * 2, 2)  # make space
        df0 = sortIx[sortIx >= numItems]  # find clusters
        i = df0.index
        j = df0.values - numItems
        sortIx[i] = link[j, 0]  # item 1
        df0 = pd.Series(link[j, 1], index=i + 1)
        sortIx = pd.concat([sortIx, df0])  # item 2
        sortIx = sortIx.sort_index()  # re-sort
        sortIx.index = range(sortIx.shape[0])  # re-index
    
    return sortIx.tolist()


def getRecBipart(cov, sortIx):
    """
    Compute HRP allocation using recursive bisection
    """
    w = pd.Series(1.0, index=sortIx, dtype=float)
    cItems = [sortIx]  # initialize all items in one cluster
    
    while len(cItems) > 0:
        cItems = [i[j:k] for i in cItems for j, k in 
                  ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
        
        for i in range(0, len(cItems), 2):  # parse in pairs
            cItems0 = cItems[i]  # cluster 1
            cItems1 = cItems[i + 1]  # cluster 2
            cVar0 = getClusterVar(cov, cItems0)
            cVar1 = getClusterVar(cov, cItems1)
            alpha = 1 - cVar0 / (cVar0 + cVar1)
            w.loc[cItems0] *= alpha  # weight 1
            w.loc[cItems1] *= 1 - alpha  # weight 2
    
    return w


def correlDist(corr):
    """
    A distance matrix based on correlation, where 0 <= d[i,j] <= 1
    This is a proper distance metric
    """
    dist = ((1 - corr) / 2.) ** 0.5  # distance matrix
    return dist


def plotCorrMatrix(corr, labels=None, title='Correlation Matrix'):
    """
    Heatmap of the correlation matrix
    """
    if labels is None:
        labels = []
    
    plt.figure(figsize=(10, 8))
    plt.pcolor(corr, cmap='RdYlGn')
    plt.colorbar()
    plt.yticks(np.arange(0.5, corr.shape[0] + 0.5), labels)
    plt.xticks(np.arange(0.5, corr.shape[0] + 0.5), labels, rotation=45, ha='right')
    plt.title(title)
    plt.tight_layout()
    return plt


def plotDendrogram(link, labels):
    """
    Plot dendrogram of hierarchical clustering
    """
    plt.figure(figsize=(12, 6))
    sch.dendrogram(link, labels=labels, orientation='top')
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Assets')
    plt.ylabel('Distance')
    plt.tight_layout()
    return plt


def HRP(returns):
    """
    Main HRP algorithm
    
    Parameters:
    -----------
    returns : DataFrame
        Returns data with assets as columns
    
    Returns:
    --------
    weights : Series
        HRP portfolio weights
    """
    # Compute covariance and correlation matrices
    cov = returns.cov()
    corr = returns.corr()
    
    # Stage 1: Tree Clustering
    dist = correlDist(corr)
    link = sch.linkage(squareform(dist.values), method='single')
    
    # Stage 2: Quasi-Diagonalization
    sortIx = getQuasiDiag(link)
    sortIx = corr.index[sortIx].tolist()  # recover labels
    
    # Stage 3: Recursive Bisection
    hrp_weights = getRecBipart(cov, sortIx)
    
    return hrp_weights, cov, corr, link, sortIx


def compare_methods(returns):
    """
    Compare HRP with traditional methods
    """
    # Compute covariance matrix
    cov = returns.cov()
    
    # 1. HRP weights
    hrp_weights, _, _, _, _ = HRP(returns)
    
    # 2. Inverse Variance Portfolio (IVP)
    ivp_weights = getIVP(cov)
    ivp_weights = pd.Series(ivp_weights, index=cov.index)
    
    # 3. Equal Weights
    equal_weights = pd.Series(1.0 / len(cov), index=cov.index)
    
    # 4. Minimum Variance (traditional Markowitz)
    # Using scipy optimization
    from scipy.optimize import minimize
    
    def portfolio_variance(w, cov):
        return np.dot(w, np.dot(cov, w))
    
    n_assets = len(cov)
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    bounds = tuple((0, 1) for _ in range(n_assets))
    initial_guess = np.array([1.0 / n_assets] * n_assets)
    
    result = minimize(portfolio_variance, initial_guess, args=(cov,),
                     method='SLSQP', bounds=bounds, constraints=constraints)
    
    mv_weights = pd.Series(result.x, index=cov.index)
    
    # Create comparison DataFrame
    comparison = pd.DataFrame({
        'HRP': hrp_weights,
        'Min Variance (Markowitz)': mv_weights,
        'Inverse Variance': ivp_weights,
        'Equal Weight': equal_weights
    })
    
    return comparison


def calculate_portfolio_stats(weights, returns):
    """
    Calculate portfolio statistics
    """
    cov = returns.cov()
    
    # Annualized return (assuming daily returns)
    portfolio_return = (returns @ weights).mean() * 252
    
    # Annualized volatility
    portfolio_vol = np.sqrt(weights @ cov @ weights) * np.sqrt(252)
    
    # Sharpe ratio (assuming risk-free rate = 0)
    sharpe = portfolio_return / portfolio_vol if portfolio_vol > 0 else 0
    
    return {
        'Annual Return': portfolio_return,
        'Annual Volatility': portfolio_vol,
        'Sharpe Ratio': sharpe
    }


if __name__ == "__main__":
    # Load returns data
    returns = pd.read_csv('/home/claude/returns_data.csv')
    
    print("="*80)
    print("HIERARCHICAL RISK PARITY (HRP) PORTFOLIO OPTIMIZATION")
    print("="*80)
    print(f"\nAssets: {', '.join(returns.columns)}")
    print(f"Number of observations: {len(returns)}")
    
    # Apply HRP
    print("\n" + "="*80)
    print("Applying HRP Algorithm...")
    print("="*80)
    
    hrp_weights, cov, corr, link, sortIx = HRP(returns)
    
    print("\n--- HRP Portfolio Weights ---")
    print(hrp_weights.sort_values(ascending=False))
    print(f"\nSum of weights: {hrp_weights.sum():.6f}")
    
    # Compare with other methods
    print("\n" + "="*80)
    print("Comparison with Other Portfolio Construction Methods")
    print("="*80)
    
    comparison = compare_methods(returns)
    print("\n", comparison)
    
    # Calculate portfolio statistics for each method
    print("\n" + "="*80)
    print("Portfolio Statistics Comparison")
    print("="*80)
    
    stats_comparison = pd.DataFrame()
    for method in comparison.columns:
        stats = calculate_portfolio_stats(comparison[method], returns)
        stats_comparison[method] = pd.Series(stats)
    
    print("\n", stats_comparison)
    
    # Visualizations
    print("\n" + "="*80)
    print("Generating Visualizations...")
    print("="*80)
    
    # 1. Original correlation matrix
    fig1 = plotCorrMatrix(corr, labels=corr.columns, 
                         title='Original Correlation Matrix')
    fig1.savefig('/home/claude/corr_matrix_original.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: corr_matrix_original.png")
    plt.close()
    
    # 2. Reorganized correlation matrix (quasi-diagonal)
    corr_reorg = corr.loc[sortIx, sortIx]
    fig2 = plotCorrMatrix(corr_reorg, labels=sortIx,
                         title='Reorganized Correlation Matrix (Quasi-Diagonal)')
    fig2.savefig('/home/claude/corr_matrix_reorganized.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: corr_matrix_reorganized.png")
    plt.close()
    
    # 3. Dendrogram
    fig3 = plotDendrogram(link, labels=corr.columns.tolist())
    fig3.savefig('/home/claude/dendrogram.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: dendrogram.png")
    plt.close()
    
    # 4. Weights comparison bar chart
    fig4, ax = plt.subplots(figsize=(14, 8))
    comparison.plot(kind='bar', ax=ax, width=0.8)
    ax.set_title('Portfolio Weights Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Assets', fontsize=12)
    ax.set_ylabel('Weight', fontsize=12)
    ax.legend(title='Method', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('/home/claude/weights_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: weights_comparison.png")
    plt.close()
    
    # Save results to Excel
    with pd.ExcelWriter('/home/claude/hrp_results.xlsx', engine='openpyxl') as writer:
        hrp_weights.to_frame('HRP Weights').to_excel(writer, sheet_name='HRP Weights')
        comparison.to_excel(writer, sheet_name='Weights Comparison')
        stats_comparison.to_excel(writer, sheet_name='Portfolio Statistics')
        corr.to_excel(writer, sheet_name='Correlation Matrix')
        cov.to_excel(writer, sheet_name='Covariance Matrix')
        corr_reorg.to_excel(writer, sheet_name='Reorganized Correlation')
    
    print("✓ Saved: hrp_results.xlsx")
    
    print("\n" + "="*80)
    print("HRP OPTIMIZATION COMPLETE!")
    print("="*80)
    print("\nKey Insights:")
    print("1. HRP allocates weights hierarchically based on asset correlations")
    print("2. More stable than traditional Markowitz optimization")
    print("3. Does not require matrix inversion")
    print("4. Incorporates tree structure to reduce concentration risk")
