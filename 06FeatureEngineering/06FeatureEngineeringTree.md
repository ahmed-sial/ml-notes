# Feature Engineering Detailed Tree

# Feature Engineering Types

```
Feature Engineering
├── Data Preprocessing
│   ├── Missing Value Handling
│   │   ├── Deletion Methods
│   │   │   ├── Listwise Deletion
│   │   │   └── Pairwise Deletion
│   │   ├── Imputation Methods
│   │   │   ├── Mean/Median/Mode Imputation
│   │   │   ├── Forward Fill / Backward Fill
│   │   │   ├── Interpolation
│   │   │   ├── KNN Imputation
│   │   │   ├── Iterative Imputation (MICE)
│   │   │   └── Model-based Imputation
│   │   └── Missing Indicator Variables
│   ├── Outlier Detection & Treatment
│   │   ├── Statistical Methods
│   │   │   ├── Z-score Method
│   │   │   ├── IQR Method
│   │   │   └── Modified Z-score
│   │   ├── Machine Learning Methods
│   │   │   ├── Isolation Forest
│   │   │   ├── Local Outlier Factor (LOF)
│   │   │   └── One-Class SVM
│   │   └── Treatment Strategies
│   │       ├── Removal
│   │       ├── Capping/Winsorizing
│   │       └── Transformation
│   └── Data Quality Checks
│       ├── Duplicate Detection
│       ├── Data Type Validation
│       └── Consistency Checks
│
├── Numerical Feature Engineering
│   ├── Scaling & Normalization
│   │   ├── Min-Max Scaling
│   │   ├── Standard Scaling (Z-score)
│   │   ├── Robust Scaling
│   │   ├── Max Abs Scaling
│   │   ├── Unit Vector Scaling
│   │   └── Quantile Uniform Scaling
│   ├── Mathematical Transformations
│   │   ├── Power Transformations
│   │   │   ├── Log Transformation
│   │   │   ├── Square Root Transformation
│   │   │   ├── Box-Cox Transformation
│   │   │   └── Yeo-Johnson Transformation
│   │   ├── Trigonometric Functions
│   │   │   ├── Sine/Cosine for Cyclical Data
│   │   │   └── Arctangent Transformations
│   │   └── Custom Mathematical Functions
│   │       ├── Exponential Functions
│   │       ├── Reciprocal Transformation
│   │       └── Polynomial Transformations
│   ├── Discretization & Binning
│   │   ├── Equal-Width Binning
│   │   ├── Equal-Frequency Binning
│   │   ├── K-Means Binning
│   │   ├── Quantile-based Binning
│   │   └── Custom Threshold Binning
│   └── Statistical Features
│       ├── Rolling Statistics
│       │   ├── Moving Average
│       │   ├── Moving Standard Deviation
│       │   ├── Moving Min/Max
│       │   └── Exponential Moving Average
│       ├── Lag Features
│       └── Difference Features
│
├── Categorical Feature Engineering
│   ├── Encoding Techniques
│   │   ├── Nominal Encoding
│   │   │   ├── One-Hot Encoding
│   │   │   ├── Binary Encoding
│   │   │   ├── BaseN Encoding
│   │   │   └── Hash Encoding
│   │   ├── Ordinal Encoding
│   │   │   ├── Label Encoding
│   │   │   ├── Ordinal Encoding
│   │   │   └── Custom Ordinal Mapping
│   │   ├── Target-Based Encoding
│   │   │   ├── Target/Mean Encoding
│   │   │   ├── Weight of Evidence (WoE)
│   │   │   ├── Bayesian Target Encoding
│   │   │   └── M-Estimator Encoding
│   │   └── Advanced Encoding
│   │       ├── Entity Embeddings
│   │       ├── Frequency Encoding
│   │       ├── Count Encoding
│   │       └── CatBoost Encoding
│   ├── Category Grouping
│   │   ├── Frequency-based Grouping
│   │   ├── Similarity-based Grouping
│   │   └── Domain Knowledge Grouping
│   └── Missing Category Handling
│       ├── Separate Missing Category
│       ├── Most Frequent Category
│       └── New Category Creation
│
├── Text Feature Engineering
│   ├── Text Preprocessing
│   │   ├── Text Cleaning
│   │   │   ├── Remove Special Characters
│   │   │   ├── Handle Encoding Issues
│   │   │   ├── Remove URLs/Emails
│   │   │   └── Fix Spacing Issues
│   │   ├── Case Normalization
│   │   │   ├── Lowercase Conversion
│   │   │   ├── Uppercase Conversion
│   │   │   └── Title Case
│   │   ├── Tokenization
│   │   │   ├── Word Tokenization
│   │   │   ├── Sentence Tokenization
│   │   │   ├── Subword Tokenization (BPE)
│   │   │   └── Character-level Tokenization
│   │   ├── Stop Word Removal
│   │   ├── Stemming & Lemmatization
│   │   │   ├── Porter Stemmer
│   │   │   ├── Snowball Stemmer
│   │   │   └── WordNet Lemmatizer
│   │   └── Spell Correction
│   ├── Feature Extraction
│   │   ├── Traditional Methods
│   │   │   ├── Bag of Words (BoW)
│   │   │   ├── TF-IDF
│   │   │   │   ├── Term Frequency-Inverse Document Frequency
│   │   │   │   ├── Character-level TF-IDF
│   │   │   │   └── Word-level TF-IDF
│   │   │   └── N-grams
│   │   │       ├── Unigrams
│   │   │       ├── Bigrams
│   │   │       ├── Trigrams
│   │   │       └── Character N-grams
│   │   ├── Word Embeddings
│   │   │   ├── Pre-trained Embeddings
│   │   │   │   ├── Word2Vec
│   │   │   │   ├── GloVe
│   │   │   │   ├── FastText
│   │   │   │   └── BERT Embeddings
│   │   │   └── Custom Embeddings
│   │   └── Advanced Techniques
│   │       ├── Topic Modeling
│   │       │   ├── Latent Dirichlet Allocation (LDA)
│   │       │   ├── Non-negative Matrix Factorization
│   │       │   └── Latent Semantic Analysis
│   │       ├── Named Entity Recognition (NER)
│   │       ├── Part-of-Speech Tagging
│   │       └── Dependency Parsing
│   └── Text Statistics
│       ├── Length Features
│       │   ├── Character Count
│       │   ├── Word Count
│       │   ├── Sentence Count
│       │   └── Average Word Length
│       ├── Linguistic Features
│       │   ├── Readability Scores
│       │   ├── Sentiment Scores
│       │   ├── Language Detection
│       │   └── Complexity Metrics
│       └── Pattern Features
│           ├── Email/URL Count
│           ├── Punctuation Count
│           ├── Capital Letter Ratio
│           └── Digit Ratio
│
├── Date/Time Feature Engineering
│   ├── Temporal Decomposition
│   │   ├── Date Components
│   │   │   ├── Year
│   │   │   ├── Month
│   │   │   ├── Day
│   │   │   ├── Day of Week
│   │   │   ├── Day of Year
│   │   │   └── Week of Year
│   │   ├── Time Components
│   │   │   ├── Hour
│   │   │   ├── Minute
│   │   │   ├── Second
│   │   │   └── Millisecond
│   │   └── Derived Components
│   │       ├── Quarter
│   │       ├── Season
│   │       ├── Business Day Indicator
│   │       └── Weekend Indicator
│   ├── Cyclical Features
│   │   ├── Sine/Cosine Encoding
│   │   │   ├── Hour of Day (24-hour cycle)
│   │   │   ├── Day of Week (7-day cycle)
│   │   │   ├── Month of Year (12-month cycle)
│   │   │   └── Day of Year (365-day cycle)
│   │   └── Seasonal Patterns
│   ├── Time-based Calculations
│   │   ├── Time Differences
│   │   │   ├── Days Since Event
│   │   │   ├── Hours Between Events
│   │   │   └── Business Days Calculation
│   │   ├── Age Calculations
│   │   │   ├── Age in Years
│   │   │   ├── Age in Days
│   │   │   └── Tenure Calculation
│   │   └── Relative Time Features
│   │       ├── Time Since Last Event
│   │       ├── Time Until Next Event
│   │       └── Recency Features
│   └── Holiday & Special Events
│       ├── Holiday Indicators
│       ├── Special Event Flags
│       └── Custom Calendar Events
│
├── Feature Creation & Combination
│   ├── Mathematical Combinations
│   │   ├── Arithmetic Operations
│   │   │   ├── Addition/Subtraction
│   │   │   ├── Multiplication/Division
│   │   │   └── Ratio Features
│   │   ├── Statistical Combinations
│   │   │   ├── Mean of Multiple Features
│   │   │   ├── Standard Deviation
│   │   │   ├── Min/Max Combinations
│   │   │   └── Percentile Features
│   │   └── Advanced Mathematical
│   │       ├── Polynomial Features
│   │       ├── Interaction Terms
│   │       └── Cross Products
│   ├── Aggregation Features
│   │   ├── Group-based Aggregations
│   │   │   ├── Group Mean/Median
│   │   │   ├── Group Count/Frequency
│   │   │   ├── Group Standard Deviation
│   │   │   └── Group Percentiles
│   │   ├── Window Functions
│   │   │   ├── Rolling Aggregations
│   │   │   ├── Expanding Windows
│   │   │   └── Custom Time Windows
│   │   └── Cross-feature Aggregations
│   ├── Domain-Specific Features
│   │   ├── Business Logic Features
│   │   ├── Expert Knowledge Features
│   │   └── Industry-Specific Metrics
│   └── Automated Feature Generation
│       ├── Featuretools
│       ├── TPOT Feature Engineering
│       └── AutoML Feature Generation
│
├── Feature Selection & Dimensionality Reduction
│   ├── Filter Methods
│   │   ├── Statistical Tests
│   │   │   ├── Chi-Square Test
│   │   │   ├── ANOVA F-test
│   │   │   ├── Mutual Information
│   │   │   └── Correlation Analysis
│   │   ├── Univariate Selection
│   │   │   ├── SelectKBest
│   │   │   ├── SelectPercentile
│   │   │   └── GenericUnivariateSelect
│   │   └── Variance-based Selection
│   │       ├── Variance Threshold
│   │       └── Low Variance Filter
│   ├── Wrapper Methods
│   │   ├── Forward Selection
│   │   ├── Backward Elimination
│   │   ├── Recursive Feature Elimination (RFE)
│   │   └── Exhaustive Feature Selection
│   ├── Embedded Methods
│   │   ├── L1 Regularization (Lasso)
│   │   ├── L2 Regularization (Ridge)
│   │   ├── Elastic Net
│   │   ├── Tree-based Feature Importance
│   │   │   ├── Random Forest Importance
│   │   │   ├── XGBoost Feature Importance
│   │   │   └── Extra Trees Feature Importance
│   │   └── Linear Model Coefficients
│   └── Dimensionality Reduction
│       ├── Linear Methods
│       │   ├── Principal Component Analysis (PCA)
│       │   ├── Linear Discriminant Analysis (LDA)
│       │   ├── Independent Component Analysis (ICA)
│       │   └── Factor Analysis
│       ├── Non-linear Methods
│       │   ├── t-SNE
│       │   ├── UMAP
│       │   ├── Kernel PCA
│       │   ├── Isomap
│       │   └── Locally Linear Embedding (LLE)
│       └── Matrix Factorization
│           ├── Singular Value Decomposition (SVD)
│           ├── Non-negative Matrix Factorization (NMF)
│           └── Truncated SVD
│
├── Advanced Feature Engineering
│   ├── Deep Learning Features
│   │   ├── Autoencoder Features
│   │   ├── Pre-trained Model Features
│   │   │   ├── CNN Features (ImageNet)
│   │   │   ├── BERT Features (Text)
│   │   │   └── Transfer Learning Features
│   │   └── Representation Learning
│   ├── Time Series Specific
│   │   ├── Temporal Features
│   │   │   ├── Lag Features
│   │   │   ├── Lead Features
│   │   │   ├── Difference Features
│   │   │   └── Percentage Change
│   │   ├── Frequency Domain Features
│   │   │   ├── Fourier Transform Features
│   │   │   ├── Wavelet Transform Features
│   │   │   └── Spectral Features
│   │   ├── Decomposition Features
│   │   │   ├── Trend Component
│   │   │   ├── Seasonal Component
│   │   │   ├── Residual Component
│   │   │   └── STL Decomposition
│   │   └── Technical Indicators
│   │       ├── Moving Averages
│   │       ├── Relative Strength Index (RSI)
│   │       ├── Bollinger Bands
│   │       └── MACD
│   ├── Graph/Network Features
│   │   ├── Node Features
│   │   │   ├── Degree Centrality
│   │   │   ├── Betweenness Centrality
│   │   │   ├── Closeness Centrality
│   │   │   └── PageRank
│   │   ├── Edge Features
│   │   │   ├── Edge Weight
│   │   │   ├── Edge Betweenness
│   │   │   └── Edge Clustering Coefficient
│   │   └── Graph-level Features
│   │       ├── Graph Density
│   │       ├── Connected Components
│   │       └── Graph Diameter
│   └── Image Feature Engineering
│       ├── Traditional Computer Vision
│       │   ├── Color Features
│       │   │   ├── Color Histograms
│       │   │   ├── Color Moments
│       │   │   └── Dominant Colors
│       │   ├── Texture Features
│       │   │   ├── Local Binary Patterns (LBP)
│       │   │   ├── Gray-Level Co-occurrence Matrix
│       │   │   └── Gabor Filters
│       │   ├── Shape Features
│       │   │   ├── Contour Features
│       │   │   ├── Hu Moments
│       │   │   └── Zernike Moments
│       │   └── Edge Features
│       │       ├── Canny Edge Detection
│       │       ├── Sobel Filters
│       │       └── Laplacian Filters
│       └── Deep Learning Features
│           ├── CNN Feature Maps
│           ├── Pre-trained Feature Extractors
│           └── Transfer Learning Features
│
├── Feature Validation & Quality Assessment
│   ├── Statistical Validation
│   │   ├── Distribution Analysis
│   │   ├── Correlation Analysis
│   │   ├── Multicollinearity Detection
│   │   │   ├── Variance Inflation Factor (VIF)
│   │   │   ├── Condition Index
│   │   │   └── Correlation Matrix Analysis
│   │   └── Feature Stability
│   ├── Model-based Validation
│   │   ├── Feature Importance Ranking
│   │   ├── Permutation Importance
│   │   ├── SHAP Values
│   │   └── Cross-validation Performance
│   └── Business Logic Validation
│       ├── Domain Expert Review
│       ├── A/B Testing
│       └── Production Monitoring
│
└── Specialized Domain Features
    ├── Financial Features
    │   ├── Technical Indicators
    │   ├── Risk Metrics
    │   ├── Return Calculations
    │   └── Volatility Measures
    ├── Healthcare/Biomedical Features
    │   ├── Vital Sign Derivatives
    │   ├── Medication Interaction Features
    │   ├── Genomic Features
    │   └── Clinical Score Calculations
    ├── E-commerce Features
    │   ├── Customer Behavior Features
    │   ├── Product Affinity Features
    │   ├── Seasonality Features
    │   └── Recommendation Features
    ├── NLP/Text Mining Features
    │   ├── Semantic Features
    │   ├── Syntactic Features
    │   ├── Discourse Features
    │   └── Pragmatic Features
    └── Computer Vision Features
        ├── Object Detection Features
        ├── Facial Recognition Features
        ├── Scene Understanding Features
        └── Activity Recognition Features
```