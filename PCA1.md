## What is the main goal of this project

The main goal of this project is to analyze the FIFA19 dataset using PCA and K-Means clustering. We first reduce the dimensionality of the dataset while preserving most of its variance. Then, we cluster the players according to their skills and evaluate the clustering results.

## Why do you exclude the laels from the PCA and clustering

Because PCA and K-Means are unsupervised learning methods. We want to discover the underlying structure of the data based on player skills. The labels are used afterwards for external evaluation(外部评估)


**Variance : 衡量数据对于均值的分散程度**

公式

对于某一个Feature:
```math
\
x_1,x_2,\ldots,x_N
\
```

首先计算Mean

```math
\
\bar{x}=\frac{1}{N}\sum_{i=1}^Nx_i
\
```
然后计算样本方差(Sample Variance):
```math
\
s^2=\frac{1}{N-1}\sum_{i=1}^{N}(x_i-\bar{x})^2
\
```

方差和协方差的关系
```math
\
\operatorname{Cov}(X,X)=\operatorname{Var}(X)
\
```

Variance mesures how spread out the data points are around their mean. A higher variance indicates the greater variability in the data.

# 从 Variance 到 Covariance

Variance 只能告诉单个Feature的分散程度，不能告诉两个Features之间的关系

需要引入Covariance

## Covariance

衡量两个变量共同变化的程度，反映它们之间的线性关系

![83148e5367e044c8d76440b75336a39a](https://i.mji.rip/2026/11/27/d7ac2ec8766971feaa758c5ada194122.png)

| Covariance | 数学含义 |
|------------|----------|
| $\mathrm{Cov}(x, y) > 0$ | $x$ 增大时,$y$ 倾向于增大 |
| $\mathrm{Cov}(x, y) = 0$ | 不存在总体线性相关性 |
| $\mathrm{Cov}(x, y) < 0$ | $x$ 增大时,$y$ 倾向于减小 |

Covariance = 0 不代表两个变量一定相互独立，也可能存在非线性相关

## Covariance 数学原理

Variance:
```math
\
\operatorname{Var}(x)=
\frac{\sum_{i=1}^{N}(x_i-\bar{x})^2}{N-1}
\
```
Covariance:
```math
\
\operatorname{Cov}(x,y)=
\frac{\sum_{i=1}^{N}(x_i-\bar{x})(y_i-\bar{y})}{N-1}
\
```

区别：Variance在中心化之后自己乘自己，Covariance在中心化之后一个变量乘以另一个变量。

所以

```math
\
{\operatorname{Cov}(x,x)=\operatorname{Var}(x)}
\
```

## Covariance matrix

假如考虑三个特征，那么
```math
\
C=
\begin{pmatrix}
\operatorname{Cov}(x,x)&\operatorname{Cov}(x,y)&\operatorname{Cov}(x,z)\\
\operatorname{Cov}(y,x)&\operatorname{Cov}(y,y)&\operatorname{Cov}(y,z)\\
\operatorname{Cov}(z,x)&\operatorname{Cov}(z,y)&\operatorname{Cov}(z,z)
\end{pmatrix}
\
```
![image](https://i.mji.rip/2026/11/27/c4aa2ca2cff2a534049e01f5be180cca.png)

两个重要特征:

**Diagonal entries(对角线元素)** 每个Feature 自身的方差

**Off-diagonal entries(非对角线元素)** 不同Features之间的协方差

也就是说保留了特征之间的方差信息和特征之间的线性关系

**使用矩阵乘法计算协方差矩阵**

```math
\
{C=\frac{X_c^TX_c}{N-1}}
\
```
![image](https://i.mji.rip/2026/11/27/d7b4a64c97bf8586ae9139afdb41655b.png)

**What is the difference between variance and covariance:**

Variance measures the dispersion of a single variable, while covariance measures how two variables vary together.

**What dose a covariance matrix represent?**

The covariance matrix describes the variance of each feature and the covariance between different features. The diagonal entries represent variances, while the off-diagonal entries represent covariances.

**Why do we compute the covariance matrix in PCA？**

Because the eigenvectors of the covariance matrix give us the principal component directions, and the corresponding eigenvalues represent the variances along these directions.

## Eigenvalue(特征值) 和 Eigenvector(特征向量)
```math
\
\underbrace{A}_{矩阵}
\underbrace{v}_{特征向量}
=\underbrace{\lambda}_{特征值}
\underbrace{v}_{特征向量}
\
```

```math
\
{Av=\lambda v,\quad v\neq0}
\
```

Eigenvecotr: 经过矩阵变换后，仍然在原来所在直线上的非零向量

Eigenvalue:表示这个向量在变换中被缩放的倍数


Eigenpair:对应的特征值和特征向量组成的一对。

## 如何计算Eigenvalue

### Step1
```math
\
Av = \lambda v
\
```
移项
```math
\
Av-\lambda v=0
\
```

引入Identity Matrix(单位矩阵):
```math
\
(A-\lambda I)v=0
\
```
因为需要非零向量v, 所以A - λI 必须是Singualr Matrix

```math
\
{\det(A-\lambda I)=0}
\
```
**这是计算特征值的核心公式**

### Step2 代入矩阵

```math
\
A-\lambda I=
\begin{pmatrix}2&1\\1&2\end{pmatrix}
-
\begin{pmatrix}\lambda&0\\0&\lambda\end{pmatrix}
\
```
```math
\
=\begin{pmatrix}
2-\lambda&1\\
1&2-\lambda
\end{pmatrix}
\
```

### Step3 计算Determinant(行列式)

二阶矩阵的行列式
```math
\
\det\begin{pmatrix}a&b\\c&d\end{pmatrix}=ad-bc
\
```
所以

```math
\
(2-\lambda)(2-\lambda)-1=0
\
```
```math
\
(2-\lambda)^2-1=0
\
```

展开
```math
\
\lambda^2-4\lambda+3=0
\
```
因式分解
```math
\
(\lambda-3)(\lambda-1)=0
\
```
最终得到两个特征值

```math
\
{\lambda_1=3,\qquad \lambda_2=1}
\
```

## 如何计算Eigenvector
现在已经知道了最大特征值
```math
\
\lambda_1=3
\
```
将它代入
```math
\
(A-\lambda_1 I)v=0
\
```
假设
```math
\
v=\begin{pmatrix}x\\y\end{pmatrix}
\
```
则
```math
\
\begin{pmatrix}-1&1\\1&-1\end{pmatrix}
\begin{pmatrix}x\\y\end{pmatrix}
=\begin{pmatrix}0\\0\end{pmatrix}
\
```
得到
```math
\
\begin{cases}
-x+y=0\\
x-y=0
\end{cases}
\
```
也就是说
```math
\
x=y
\
```
我们可以选择
```math
\
v_1=\begin{pmatrix}1\\1\end{pmatrix}
\
```
但在PCA中，我们需要Unit Vector(单位向量)， 所以还需要进行Normalization(归一化)
```math
\
\|v_1\|_2=\sqrt{1^2+1^2}=\sqrt2
\
```
因此:
```math
\
{p_1=\frac{1}{\sqrt2}\begin{pmatrix}1\\1\end{pmatrix}}
\
```
## Python实现
```python
import numpy as np

A = np.array([
    [2, 1],
    [1, 2]
])

eigenvalues, eigenvectors = np.linalg.eigh(A)

## 默认按照特征值从小到大排序

print(eigenvalues)
print(eigenvectors)
```

## 为什么PCA需要Eigenvalue
| 普通线性代数 | PCA 中的实际意义 |
|--------------|------------------|
| Matrix $A$ | Covariance Matrix $C$ |
| Eigenvector $p_i$ | 主成分方向 |
| Eigenvalue $\lambda_i$ | 数据在该方向上的方差 |
| Largest eigenvalue | 最大投影方差 |
| Corresponding eigenvector | PC1 方向 |

**What are eigenvalues and eigenvectors**
An eigenvector is a non-zero vector that remains on the same line after a linear transformation. The corresponding eigenvalue represents the scaling factor of that transformation.

**What is the relationship between eigenvalues and PCA?**

In PCA, the eigenvectors of the covariance matrix represent the principal component directions, while the corresponding eigenvalues represent the variances along these directions.


## 为什么特征值等于方差

**PCA的目的：找到一个方向，使所有数据投影到这个方向之后的方差最大。**

### Step 1 Projection

假设有一个已经中心化的数据点
```math
\
x=\begin{pmatrix}3\\4\end{pmatrix}
\
```
选择水平方向作为投影方向
```math
\
p=\begin{pmatrix}1\\0\end{pmatrix}
\
```
投影坐标为

```math
\
y=p^Tx = 3
\
```
原来需要两个数字描述一个点，投影之后只需要一个数字y来表示它在新方向上的坐标。这就是降维的基本操作。

### Step 2 将整个数据集投影

一个数据点的投影
```math
\
y_i=p^Tx_i
\
```

整个中心化数据集的投影

```math
\
{Y=X_cp}
\
```
![image](https://i.mji.rip/2026/11/27/74f9fa7c8529bc4ff058edd18040c6b4.png)

### Step3 计算投影后的方差
因为数据已经中心化，投影后的均值也为0，所以

```math
\
\operatorname{Var}(Y)=\frac{Y^TY}{N-1}
\
```

将

```math
\ Y=X_cp
```
代入

```math
\
=\frac{(X_cp)^T(X_cp)}{N-1}
\
```
根据转置规则
```math
\
(AB)^T=B^TA^T
\
```
得到
```math
\
=\frac{p^TX_c^TX_cp}{N-1}
\
```

重新组合
```math
\
=p^T\underbrace{\left(\frac{X_c^TX_c}{N-1}\right)}_{C}p
\
```
括号里的部分就是Covariance Matrix

因此
```math
\
{\operatorname{Var}(Y)=p^TCp}
\
```
协方差矩阵能够帮助我们计算数据在任意单位方向上的投影方差

### Step 4 代入 Eigenvalue Equation
假设我们选择的方向p恰好是协方差矩阵的单位特征向量

根据特征值定义
```math
\
Cp=\lambda p
\
```
代入投影方差公式

```math
\
\operatorname{Var}(Y)=p^TCp
\
```
```math
\
=p^T(\lambda p)
\
```
```math
\
=\lambda p^Tp
\
```

因为p是单位向量
```math
\
p^Tp=1
\
```
最终得到

```math
\
{\operatorname{Var}(Y)=\lambda}
\
```
对于对称协方差矩阵，所有单位方向的投影差都不会超过最大特征值，而最大特征值对应的单位特征向量恰好能达到这个最大值，所以我们选择其作为PC1

**Why do we use the eigenvectors of the covariance matrix in PCA?**

Because the eigenvectors represent the principal component directions, and the corresponding eigenvalues represent the variances of the projected data. By selecting the eigenvectors associated with the largest eigenvalues, we can preserve as much variance as possible.


### 为什么中心化之后，投影后的均值也为0？

**本质上，投影是一种线性变换(Linear Transformation), 而均值为零的中心化数据经过线性变换后，均值依然为零**

### 为什么必须使用Unit vector
Unit vector方向完全一样，唯一区别是长度不同

所以我们加一个约束条件(Constraint),让所有候选方向的长度都必须等于1，这样比较方差才公平。

**PCA降低的是Feature的数量**

### PCA整体流程
$$
X_c = \begin{pmatrix} -2 & -4 \\ 0 & 0 \\ 2 & 4 \end{pmatrix}
$$

↓ 计算协方差矩阵

$$
C = \begin{pmatrix} 4 & 8 \\ 8 & 16 \end{pmatrix}
$$

↓ 求解特征值

$$
\lambda_1 = 20, \quad \lambda_2 = 0
$$

↓ 求解并归一化特征向量

$$
p_1 = \frac{1}{\sqrt{5}} \begin{pmatrix} 1 \\ 2 \end{pmatrix}
$$

↓ 投影降维

$$
Y = X_c p_1 = \frac{1}{\sqrt{5}} \begin{pmatrix} -10 \\ 0 \\ 10 \end{pmatrix}
$$

### PC2要与PC1正交orthogonal, 并且自身需要是单位向量unit vector


### Explained Variance Ratio(解释方差比列)

每个方差是多少，以及它占总方差的多少

```math
\
{r_i=\frac{\lambda_i}{\sum_{j=1}^{n}\lambda_j}}
\
```

### Cumulative Explained Variance（累计解释方差）

知道了比例，进行累加得到的就是累计解释方差。

比如说保留PC1和PC2, 50% + 20% = 70%
保留三个主成分 50% + 20% + 20% = 90%

**在Python中使用np.cumsum()完成累计求和**

---

**What is the explained variance ratio?**
> The explained variance ratio measures the proportion of the total variance explained by each principal component.

**How do you determine the number of principal components to retain?**
> We can use the cumulative explained variance ratio and select the minimum number of principal components required to reach a predefined threshold.

**使用单个整数索引会减少一个维度，而使用切片会保留这个维度。**

#### Loading Plot(载荷图)

回答每个主成分到底是什么

**What is the difference between a loading plot and a score plot?**

A loading plot shows how ++the original features++ contribute to the principal components, while a score plot shows the ++samples are distributed++ in the principal component space

#### Biplot(双标图)

Biplot = Score Plot + Loading Plot


#### K-means

K-means iteratively ++assigns each sample to its nearest centroid++ and ++updates each centroid by computing the mean of the assigned samples.++ This process is repeated until convergence


#### WCSS(With Cluster Sum of Squares)

为什么要不断进行assignment和Centroid Update: 让每个样本所属聚类中心之间的距离平方和尽可能小,这个指标就叫WCSS, **在sklearn中叫Inertia**

## 二、WCSS 的数学公式

$$\boxed{J = \sum_{j=1}^{K} \sum_{x_i \in S_j} \|x_i - c_j\|_2^2}$$

先不要被两个求和符号吓到。

| Symbol | 含义 |
| :--- | :--- |
| $K$ | 聚类数量 |
| $S_j$ | 第 $j$ 个聚类中的所有样本 |
| $x_i$ | 某个样本 |
| $c_j$ | 第 $j$ 个聚类的中心 |
| $\|x_i - c_j\|_2^2$ | 样本到中心的欧几里得距离的平方 |
| $J$ | 所有簇内的距离平方和 |


**Broadcasting的规则**

NumPy 从最右边开始比较两个数组的维度。如果对应维度相等，或者其中一个为 1，就可以在该维度上广播。缺少的前置维度视为 1。(视为1，用当前有的值来填补)


#### Elbow Method(肘部法)

不能单纯选择WCSS最小的K，尝试多个K,观察WCSS的下降趋势。

![image](https://i.mji.rip/2026/12/02/21e9aaa6ceb66cf71f670a9915850dab.png)

从K = 3 开始，继续增加Cluster的数量，WCSS的下降幅度明显变小

**这种转折点就叫Elbow,是一种平衡聚类数量与簇内紧密程度的方法，但不保证一定能找到最佳 K，有时图中也没有明显的肘部。**

The elbow method identified a point where increasing the number of clusters no longer significantly reduces WCSS.

**Why can't we simply choose the number of clusters that minimizes WCSS?**

Because ++increasing the number of clusters generally reduce WCSS, If every sample forms its own cluster, WCSS becomes zero.++ But the clustering result is no longer meaningful.


### Silhouette Score(轮廓系数)

同时考虑
- 同一个Cluster内部样本是否足够接近
- 不同Cluster之间应该有较好的分离程度

![image](https://i.mji.rip/2026/12/02/a9ad375904d6abab8beeb00b55d2ae91.png)

**Intra-cluster distance 
该样本到自身簇内其他样本的平均距离。尽可能小**

**Nearest other cluster 
分别计算到其他各簇样本的平均距离，取其中最小的平均距离。尽可能大**

##### 数学公式
```math
\
{s_i=\frac{b_i-a_i}{\max(a_i,b_i)}}
\
```

取值范围 -1 $\le$ $s_i$ $\le$ 1


| Silhouette | 含义 |
| :--- | :--- |
| 接近 1 | 样本归属合理，分离程度较好 |
| 接近 0 | 样本可能处于两个簇的边界 |
| 小于 0 | 样本可能更适合另一个簇 |

**整个数据集的 Silhouette Score，就是所有样本轮廓系数的平均值。**

$$S = \frac{1}{N} \sum_{i=1}^{N} s_i$$


**What is the silhouette score?**
The silhouete score measures how well a sample ++fits into its own cluster compared to other clusters.++ ++It considers both intra-cluster compactness and inter-cluster separation.++

---

The sihouette score is **based on the average distance between samples,** rather than the distance between a sample and its centroid

#### SKlearn的实现

```python
from sklearn.metrics import silhouette_score

score = silhouette_score(Y, kmeans.labels_)

print(score)
```

### External Evaluation

Silhouette Score 不能得到聚类结果是否与球员的实际位置是否一致。

#### Internal Evaluation 和 External Evaluation

| | Internal Evaluation | External Evaluation |
| :--- | :--- | :--- |
| 中文 | 内部评价 | 外部评价 |
| 是否需要真实标签 | 不需要 | 需要 |
| 研究对象 | 数据的几何结构 | 聚类与真实标签的一致性 |
| 使用的数据 | `Y` 和预测标签 | 真实标签和预测标签 |
| 常见指标 | Silhouette Score | ARI、NMI、Purity |

**Ground Truth（真实标签），指已经知道的真实类别。**

K-means 在训练时不使用 Ground Truth，但我们可以在训练结束后使用它来评价聚类结果。因此 K-means 仍然属于 Unsupervised Learning。

#### Contingency Matrix (列联矩阵)

![image](https://i.mji.rip/2026/12/02/d3af349d96e9b7c6c39b46b5756608d0.png)

从整张图中可以推断:
| Cluster | 主要对应的真实位置 |
| :--- | :--- |
| Cluster 0 | Defender |
| Cluster 1 | Midfielder |
| Cluster 2 | Forward |
| Cluster 3 | Goalkeeper |


#### Python实现Contingency Matrix

sklearn:
```python
from sklearn.metrics.cluster import contingency_matrix

matrix = contingency_matrix(
    true_labels, # 真实球员位置
    kmeans.labels_ # K-means 生成的聚类标签
)
```
Pandas:
```python
import pandas as pd

pd.crosstab(
    true_labels,
    kmeans.labels_
)
```

### Purity(纯度)

**Purity 衡量每个 Cluster 是否主要由同一个真实类别组成。**

计算过程：
1.找到每个Cluster中数量最多的真实类别
2.将这些最大数量相加
3.除以总样本数量

#### Python实现Purity

```python
matrix = contingency_matrix(
    true_labels,
    kmeans.labels_
)

max_values = np.max(matrix, axis=0)

purity = np.sum(max_values) / np.sum(matrix)
```


**为什么不直接用Accuracy:**
因为分组，Cluster的编号是任意的arbitrary(Cluster labels are arbitrary)

所以我们需要不受标签编号影响的评价指标

**What is the difference between internal and external clustering evaluation?**

Internal evaluation measures clustering quality based on the structure of the data, without using ground-truth labels. External evaluation compares the clustering results with known ground-truth labels.

**Why can't we directly use accuracy to evaluate clustering?**
Because cluster labels are arbitrary. Two identical partitions may have different cluster labels.

**Purify的缺点：倾向于奖励更多，更细的聚类。导致的结果是：就算没有完美分类，聚类够细也可以提高Purity**, 所以我们可以使用其他指标

![image](https://i.mji.rip/2026/12/02/12fa0d3ef9ce49e14ce855e8707794ee.png)


### ARI(Adjusted Rand Index, 调整兰德指数)

检查所有的样本组合(Pairs), 比较任意两个样本是否被分在同一个群体中

| Pair | Ground Truth | K-means | 是否一致 |
| :--- | :--- | :--- | :--- |
| A, B | 同组 | 同组 | ✓ |
| A, C | 不同组 | 同组 | ✕ |
| A, D | 不同组 | 不同组 | ✓ |
| B, C | 不同组 | 同组 | ✕ |
| B, D | 不同组 | 不同组 | ✓ |
| C, D | 同组 | 不同组 | ✕ |

总共有六种组合，其中三种判断一致。

普通的 Rand Index（兰德指数）为：

$$RI = \frac{3}{6} = 0.5$$


#### 为什么需要Adjust
随机进行聚类也可能碰巧得到一些正确的分组关系

ARI会扣除随机情况下预期获得的一致程度
$$ARI = \frac{RI - E[RI]}{1 - E[RI]}$$

```python
from sklearn.metrics import adjusted_rand_score

ari = adjusted_rand_score(
    true_labels,
    kmeans.labels_
)
```

### NMI(Normalized Mutual Information 归一化互信息)

Mutual Information（互信息）衡量知道一个随机变量之后，能够减少多少关于另一个随机变量的不确定性。
```math
\
I(T;C)=H(T)-H(T|C)
\
```

如果知道Cluster就能确定球员位置，说明H(T|C) = 0。

#### 为什么需要Normalization

普通Mutual Infotmation的最大值会受到类别分布和数量的影响。

```math
\
{NMI=\frac{2I(T;C)}{H(T)+H(C)}}
\
```
#### Python实现
```python
from sklearn.metrics import normalized_mutual_info_score

nmi = normalized_mutual_info_score(
    true_labels,
    kmeans.labels_
)
```

#### 聚类评价指标总结

| Metric | 核心思想 | 最佳值 | 需要真实标签 |
| :--- | :--- | :---: | :--- |
| WCSS | 到中心的距离平方和 | 0 | 否 |
| Silhouette | 簇内紧密、簇间分离 | 1 | 否 |
| Purity | 每个簇中主要类别的占比 | 1 | 是 |
| ARI | 样本对分组关系的一致性，校正随机影响 | 1 | 是 |
| NMI | 两种标签共享的信息 | 1 | 是 |


#### Python实现

```python
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)

labels = kmeans.labels_

# Internal evaluation
wcss = kmeans.inertia_
sil = silhouette_score(Y, labels)

# External evaluation
ari = adjusted_rand_score(true_labels, labels)
nmi = normalized_mutual_info_score(true_labels, labels)
```

**What is the Adjusted Rand Index**
ARI measures the ++agreement between two partitions based on pairs of samples++, while adjusting for chance

**What is Normalized Mutual Information**
NMI measures how much information is shared between the predicted cluster labels and the ground-truth labels.

**What is difference between ARI and NMI**
ARI is based on pairwise clustering agreement, while NMI is based on information theory.

**What is the difference between principal component weights and principal component scores?**

Principal ++component weights++ define ++how the original features are combined to form a principal component++

Principal component scores are the ++coordinates of the samples after projection++ onto the principal components.


We perform K-means on the principal component scores because ++we want to cluster the samples, not the principal component directions++

A cluster centroid is ++the mean of all the sample coordinates within a cluster++. It represents ++the average characteristics of the samples in that cluster.++



