# Machine Learning (PEC-CS701E) · animations plan

His rule for ML (18 Dec 2026): more than one per unit; one for every critical algorithm he named:
neural network forward pass and backward pass, KNN, K-Means, decision tree, SVM, regression, and PCA.
This overrides the "at most one per unit" line of the animation SOP. Everything else in the SOP holds.

| # | Unit | Lecture | Session-plan words | Animation (one example all through) |
|---|---|---|---|---|
| 1 | 2 | L10 | "Gradient descent" (linear regression) | Line starts flat; each step: errors drawn, gradient computed, line tilts; cost falls to the bottom of the bowl |
| 2 | 2 | L13 | "Entropy, information gain, ID3" (tennis data) | Entropy of the root; IG of each feature; best feature splits; repeat on each branch until pure leaves |
| 3 | 2 | L15 | "KNN algorithm, distance, choosing k" | New flower; distances to every point; sort; k nearest light up; vote; answer; k changes the answer |
| 4 | 2 | L17 | "Maximum margin, support vectors" | Many separating lines; each margin measured; the widest wins; support vectors ring; then soft margin with C |
| 5 | 3 | L21 | "Initialise, assign, update, convergence, WCSS" | Centres start; points take nearest colour; centres move to the mean; WCSS falls; stop when nothing moves |
| 6 | 3 | L25 | "Covariance, eigenvectors, principal components" | Centre the data; covariance; the long axis found; rotate; drop the short axis; the 1-D shadow |
| 7 | 4 | L36 | "Forward propagation" | Inputs enter a tiny 2-2-1 net; weighted sums; activations; output; loss |
| 8 | 4 | L36 | "Backpropagation, chain rule" | Same net and numbers; error flows back; each gradient by the chain rule; weights update; loss drops |

## v2 additions (19 Dec 2026, from his rework request)
| # | Unit | Lecture | His ask | Animation |
|---|---|---|---|---|
| 9 | 2 | L10 | loss in weight space and the model in data space, side by side | 2-10-gradient-descent-two-spaces-animation.mp4 (94 s); replaces #1 in the deck |
| 10 | 2 | L11 | why log is used in likelihood | 2-11-likelihood-and-log-animation.mp4 (90 s) |
| 11 | 2 | L17 | visualise and calculate the Lagrange multiplier | 2-17-lagrange-multiplier-animation.mp4 (100 s) |
| 12 | 4 | L32 | emphasis on bias–variance | 4-32-bias-variance-animation.mp4 (94 s) |
| 13 | 4 | L37 | the 3 types of gradient descent | 4-37-gd-three-types-animation.mp4 (93 s), same data and bowl as #9 |
