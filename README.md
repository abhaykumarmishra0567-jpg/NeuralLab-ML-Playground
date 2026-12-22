# NeuralLab

Interactive machine learning playground built with JavaScript and Canvas. Compare six algorithms, change hyperparameters, import CSV data, and export held-out predictions. Training and preprocessing run locally.

## Run

Open `index.html` in a browser or publish the repository with GitHub Pages (main branch, root directory). No build or installation is needed.

## CSV format

Include a header row, 6–2,000 records, and 2–30 columns. Maximum file size: 2 MB. Select numeric features and a numeric target for regression, or exactly two target labels for classification. Regression uses one feature; classification and clustering use two. Numeric values must be finite and within ±1 billion. Invalid rows are skipped.

The split is reproducible; standardization is fitted on training data only. Classification metrics use the second sorted label as the positive class. K-means reports squared distance in standardized feature space. Undefined metrics are shown as a dash.
