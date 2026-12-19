# Machine Learning (PEC-CS701E) · source and lecture list

Source used for every deck: ML_Session_Plan_PEC-CS701E.docx (his session plan, Drive id 11uXynVTVjQN7i-7Bb7P2gJOw1fOLhLx9), read 18 Dec 2026.
46 lectures, 6 Jul – 16 Nov 2026, 5 modules (called "Unit" on the slides, as in CV and NLP). CO1–CO5.
Books (as in the plan): Murphy (MIT Press, 2012); Hastie, Tibshirani & Friedman, ESL 2nd ed. (Springer, 2009); Bishop, PRML (Springer; plan says 2007, first printing is 2006); Chopra, Machine Learning (Khanna, 2018).

## Syllabus file check
The file "Machine_Learninig_CSE_7th_Syllabus.pdf" in Drive is the MAKAUT **B.Tech IT** syllabus (code PEC-IT701D, 6 units, 44 h).
The session plan is for PEC-CS701E (5 modules, 46 h). The topics mostly match. Syllabus topics that the session plan does not teach:
kernel K-means, kernel PCA, matrix factorization and completion, generative/latent factor models, generalized linear models,
ranking and structured outputs, sparse modeling, semi-supervised / active / reinforcement learning, graphical models,
Bayesian inference (beyond MAP and Naive Bayes), and Unit 6 "recent trends". Decks follow the session plan; please confirm.

## Units and lectures (from the session plan)
| Unit | Lectures | Hours | Folder |
|---|---|---|---|
| 1 Introduction | 1–8 | 8 | unit-1-introduction |
| 2 Supervised learning | 9–20 | 12 | unit-2-supervised-learning |
| 3 Unsupervised & ensembles | 21–29 | 9 | unit-3-unsupervised-and-ensembles |
| 4 Theory, time series, deep learning | 30–39 | 10 | unit-4-theory-time-series-deep-learning |
| 5 Scalable ML & evaluation | 40–46 | 7 | unit-5-scalable-ml-and-evaluation |

L1 What is ML; rule-based vs data-driven; ML types (ILO 1.1, 1.2)
L2 Classification problems; labelled data; decision boundary; T-E-P (ILO 1.3)
L3 Regression problems; classification vs regression (ILO 1.4)
L4 Unsupervised learning: clustering, dimensionality reduction, density estimation (ILO 1.5)
L5 Train vs test; generalisation; overfitting, underfitting; train-test split (ILO 1.6)
L6 Hypothesis spaces; version space; model complexity (ILO 1.7)
L7 Inductive bias: KNN, decision trees, linear models (ILO 1.8)
L8 Python/sklearn orientation: Iris, split, first classifier; Unit 1 wrap-up (ILO 1.9)
L9 Linear regression: model, hypothesis, MSE (ILO 2.1)
L10 Linear regression: gradient descent, normal equation, Python (ILO 2.2)
L11 Logistic regression: sigmoid, decision boundary, log loss (ILO 2.3)
L12 Logistic regression: Python, L1/L2, one-vs-rest (ILO 2.4)
L13 Decision trees: entropy, information gain, ID3 (tennis data) (ILO 2.5)
L14 Decision trees: Gini, CART, pruning (ccp_alpha) (ILO 2.6)
L15 KNN: algorithm, distance metrics, choosing k (ILO 2.7)
L16 KNN: curse of dimensionality, weighted KNN, scaling, Python (ILO 2.8)
L17 SVM: maximum margin, support vectors, hard margin (ILO 2.9)
L18 SVM: soft margin, C, kernel trick, RBF, Python (ILO 2.10)
L19 Bayesian learning: Bayes' theorem, MAP, prior/likelihood/posterior (ILO 2.11)
L20 Naive Bayes: Gaussian, Multinomial, text classification (ILO 2.12)
L21 K-Means: initialise, assign, update, WCSS, k-means++ (ILO 3.1)
L22 K-Means: elbow, silhouette, limitations (ILO 3.2)
L23 Hierarchical clustering: agglomerative, dendrogram, linkage (ILO 3.3)
L24 Dimensionality reduction: curse of dimensionality, selection vs extraction (ILO 3.4)
L25 PCA: covariance, eigenvalues/vectors, principal components (2D worked example) (ILO 3.5)
L26 PCA: explained variance ratio, sklearn, 2D projection, reconstruction error (ILO 3.6)
L27 Bagging: bootstrap, OOB, variance reduction (ILO 3.7)
L28 Random forest: feature randomness, OOB, importance, tuning (ILO 3.8)
L29 Boosting: AdaBoost, gradient boosting, XGBoost overview; bagging vs boosting (ILO 3.9)
L30 PAC learning; sample complexity (ILO 4.1)
L31 VC dimension: shattering, intervals, 2D hyperplanes (ILO 4.2)
L32 Bias-variance (formal); L1, L2, Elastic Net (ILO 4.3)
L33 Time series: stationarity, autocorrelation, trend/seasonality, ADF test (ILO 4.4)
L34 Time series: sliding window, lag features, ARIMA(p,d,q) (ILO 4.5)
L35 Neuron to perceptron; MLP; sigmoid, ReLU, tanh (ILO 4.6)
L36 Forward propagation, backpropagation, chain rule (ILO 4.7)
L37 Loss functions, SGD vs Adam, dropout, batch norm (ILO 4.8)
L38 Representation learning: embeddings, autoencoders, transfer learning (ILO 4.9)
L39 Python neural network (plan: Keras on MNIST); Unit 4 wrap-up (ILO 4.10)
L40 Online learning: incremental SGD, streams, concept drift (ILO 5.1)
L41 Distributed learning: data/model parallel, MapReduce, federated (ILO 5.2)
L42 Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix (ILO 5.3)
L43 Cross-validation: k-fold, stratified, LOO, nested (ILO 5.4)
L44 Hyperparameter tuning: grid, random, Bayesian (Optuna) (ILO 5.5)
L45 Model selection: learning curves, validation curves, McNemar / paired t-test (ILO 5.6)
L46 End-to-end sklearn pipeline; course wrap-up (ILO 5.7)
