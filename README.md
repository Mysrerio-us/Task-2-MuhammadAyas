# DecodeLabs-Internship-Project2

A professional-grade supervised learning project that classifies Iris flowers using the K-Nearest Neighbors algorithm.

## Features
- **Data Preprocessing:** Uses StandardScaler to normalize features.
- **Robustness:** Implements defensive programming with error handling.
- **Optimization:** Utilizes GridSearchCV for optimal hyperparameter (K) selection.
- **Validation:** Visualizes performance via a Confusion Matrix.

## Installation
1. Clone this repository:
   `git clone <your-repo-url>`
2. Create and activate a virtual environment:
   `python -m venv venv`
   `.\venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux)
3. Install dependencies:
   `pip install -r requirements.txt`

## Usage
Run the classification pipeline directly:
`python DataClassification.py`