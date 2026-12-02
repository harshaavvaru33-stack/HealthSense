# HealthSense: Smart Medical Text Classification using NLP

**B.Tech academic project \| Python, NLP, Machine Learning, Flask and
Streamlit**

HealthSense is an educational text-classification project. It accepts a
written symptom description, preprocesses the text using Natural
Language Processing (NLP), converts it into numerical TF-IDF features,
and predicts one category from the labels learned by the trained
machine-learning model.

> **Important:** HealthSense is not a medical diagnosis system. Its
> output is only a machine-learning classification based on a limited
> educational dataset. It must not be used to decide treatment,
> medication, urgency, or emergency care.

------------------------------------------------------------------------

## 1. Project at a glance

  -----------------------------------------------------------------------
  Item                                Description
  ----------------------------------- -----------------------------------
  Project name                        HealthSense

  Project type                        Medical text classification
                                      prototype

  Main task                           Classify symptom descriptions into
                                      dataset categories

  Dataset                             Symptom2Disease

  NLP methods                         Lowercasing, punctuation removal,
                                      tokenization, stopword removal and
                                      lemmatization

  Text features                       TF-IDF

  Compared algorithms                 Multinomial Naive Bayes and
                                      Logistic Regression

  Selected saved model                Logistic Regression

  Backend API                         Flask

  User interface                      Streamlit

  Saved model format                  Joblib (`.pkl`)
  -----------------------------------------------------------------------

### Main objectives

1.  Accept a symptom description as text.
2.  Clean and normalize the text using NLP preprocessing.
3.  Convert the processed text into numerical TF-IDF features.
4.  Train and compare machine-learning classification algorithms.
5.  Evaluate the model using standard classification metrics.
6.  Save the selected model and fitted vectorizer.
7.  Provide a prediction endpoint through Flask.
8.  Provide an interactive interface through Streamlit.

------------------------------------------------------------------------

## 2. How the system works

``` text
                 User enters symptom text
                           |
                           v
                    Input validation
                           |
                           v
                    Text preprocessing
                           |
                           v
                     TF-IDF vectorizer
                           |
                           v
                  Trained classification model
                           |
                           v
                  Predicted dataset category
                           |
                +----------+----------+
                |                     |
                v                     v
             Flask API           Streamlit UI
```

The Flask API and Streamlit application load the saved model and
vectorizer. They do not need to train the model every time they start.

------------------------------------------------------------------------

## 3. Dataset

## Dataset

- **Dataset Name:** Symptom2Disease
- **Source:** [Kaggle – Symptom2Disease](https://www.kaggle.com/datasets/niyarrbarman/symptom2disease)
- **Original Records:** 1,200
- **Disease Categories:** 24
- **License:** CC0 – Public Domain

The dataset is used for academic and educational purposes in the HealthSense project.
  Column         Meaning                                    Use
  -------------- ------------------------------------------ -----------------------------
  `text`         Written symptom description                Input feature
  `label`        Category associated with the description   Target label
  `Unnamed: 0`   Dataset index column                       Not used as a model feature

The project uses the `text` column as input and the `label` column as
the target.

### Dataset files in this project

-   `dataset/Symptom2Disease.csv` --- original dataset.
-   `dataset/Symptom2Disease_clean.csv` --- cleaned dataset used by the
    training workflow.

The cleaned dataset removes empty and duplicate text records. Keep the
dataset files in the `dataset` folder so that the notebook can find
them.

------------------------------------------------------------------------

## 4. NLP text preprocessing

Preprocessing makes the text more consistent before it is passed to the
TF-IDF vectorizer.

The project applies these steps:

### 4.1 Lowercasing

Converts uppercase letters into lowercase.

``` text
Before: I Have Skin Irritation
After:  i have skin irritation
```

### 4.2 Punctuation removal

Removes punctuation marks.

``` text
Before: itching, redness, and rash!
After:  itching redness and rash
```

### 4.3 Tokenization

Splits a sentence into individual words.

``` text
Input:  itching and skin rash
Tokens: ['itching', 'and', 'skin', 'rash']
```

### 4.4 Stopword removal

Removes common words that may contribute little to classification. NLTK
English stopwords are used.

The preprocessing function keeps negation words such as `no`, `not`,
`nor` and `never`, because they can change the meaning of a symptom
description.

``` text
Before: itching and skin rash
After:  itching skin rash
```

### 4.5 Lemmatization

Converts words into their dictionary base form using NLTK
`WordNetLemmatizer`.

``` text
Before: rashes
After:  rash
```

**Consistency is important:** The same shared preprocessing function in
`src/preprocessing.py` is used when training and when processing new
text in the applications.

------------------------------------------------------------------------

## 5. TF-IDF feature extraction

TF-IDF means **Term Frequency--Inverse Document Frequency**.

It converts processed text into numerical values that machine-learning
algorithms can use.

-   **Term Frequency (TF):** Measures how often a word appears in a
    text.
-   **Inverse Document Frequency (IDF):** Reduces the influence of words
    that appear in many documents.

The project uses Scikit-learn's `TfidfVectorizer`. The vectorizer is
fitted on the training text and then reused to transform test text and
new user input.

The fitted vectorizer must be saved and loaded together with the model.
Do not fit a new vectorizer inside the prediction application.

------------------------------------------------------------------------

## 6. Machine-learning algorithms

The notebook compares two algorithms.

### 6.1 Multinomial Naive Bayes

A probabilistic classification algorithm commonly used for
text-classification tasks. It estimates the category that best matches
the input features.

### 6.2 Logistic Regression

A supervised machine-learning algorithm that supports multiclass
classification. It learns relationships between TF-IDF features and the
category labels.

### Model comparison

Both algorithms are evaluated using the same training and test split.
The notebook compares:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion matrix

The saved evaluation file in the current project identifies **Logistic
Regression** as the selected model.

### Current saved evaluation result

The current `model/evaluation_results.pkl` file reports:

  Metric                 Logistic Regression
  -------------------- ---------------------
  Accuracy                            96.10%
  Macro precision                     96.46%
  Macro recall                        96.25%
  Macro F1-score                      96.08%
  Weighted precision                  96.33%
  Weighted recall                     96.10%
  Weighted F1-score                   95.93%

The saved confusion matrix contains 231 test records, with 222 correct
classifications.

> These are results recorded in the current saved evaluation artifact.
> They describe performance on that dataset test split only. They do not
> represent clinical accuracy or performance on real patients. If the
> same test set was used to choose the model, the reported score may be
> optimistic. For a stronger final evaluation, choose the model using
> training/validation data and evaluate it once on a separate untouched
> test set.

------------------------------------------------------------------------

## 7. Saved model files

The trained model and fitted TF-IDF vectorizer are saved using Joblib.

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `model/healthsense_model.pkl`       Selected trained Logistic
                                      Regression classifier

  `model/tfidf_vectorizer.pkl`        Fitted TF-IDF vectorizer

  `model/evaluation_results.pkl`      Model comparison and evaluation
                                      information
  -----------------------------------------------------------------------

The application loads these files at startup. The model and vectorizer
must come from the same training run and must have matching feature
dimensions.

If you retrain the model, export the model, vectorizer and evaluation
results together.

------------------------------------------------------------------------

## 8. Project folder structure

The main project structure is:

``` text
HealthSense/
|
|-- app.py
|-- streamlit_app.py
|-- test_api.py
|-- requirements.txt
|-- README.md
|
|-- dataset/
|   |-- Symptom2Disease.csv
|   |-- Symptom2Disease_clean.csv
|
|-- model/
|   |-- healthsense_model.pkl
|   |-- tfidf_vectorizer.pkl
|   |-- evaluation_results.pkl
|
|-- notebooks/
|   |-- Healthsense.ipynb
|   |-- Healthsense_corrected.ipynb
|   |-- Healthsense_training_reviewed.ipynb
|
|-- src/
|   |-- preprocessing.py
|
|-- venv/
```

`venv/` is the local Python virtual environment. It normally should not
be uploaded to GitHub; another user can create it by following the
installation steps below.

### Important file descriptions

  -----------------------------------------------------------------------
  File/folder                         Description
  ----------------------------------- -----------------------------------
  `app.py`                            Flask API that accepts symptom text
                                      and returns a predicted category

  `streamlit_app.py`                  Interactive website for entering
                                      text and viewing predictions

  `test_api.py`                       Script for testing the Flask API

  `requirements.txt`                  Python package dependencies

  `src/preprocessing.py`              Shared NLP preprocessing function

  `dataset/`                          Original and cleaned dataset files

  `model/`                            Saved classifier, vectorizer and
                                      evaluation results

  `notebooks/`                        Jupyter notebooks for data
                                      analysis, training and evaluation
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 9. Requirements

### Software

-   Windows 10/11 or another operating system that supports Python.
-   Python 3.13 is the version used in the current development
    environment.
-   Visual Studio Code or another Python editor.
-   PowerShell or a terminal.
-   Jupyter Notebook support to run the training notebook.

### Main Python libraries

  Library                Purpose
  ---------------------- -------------------------------------------
  Python                 Main programming language
  Pandas                 Dataset loading and analysis
  NumPy                  Numerical operations
  NLTK                   Stopword removal and lemmatization
  Scikit-learn           TF-IDF, model training and evaluation
  Joblib                 Saving and loading model files
  Flask                  Prediction API
  Streamlit              Interactive web application
  Matplotlib / Seaborn   Evaluation visualizations in the notebook
  Requests               API testing, if used by `test_api.py`

------------------------------------------------------------------------

## 10. Installation and setup on Windows

Follow these steps in order.

### Step 1 --- Open the project

1.  Download or copy the `HealthSense` project folder.
2.  Open Visual Studio Code.
3.  Select **File → Open Folder**.
4.  Select the `HealthSense` folder.
5.  Open **Terminal → New Terminal**.

Make sure the terminal is inside the project root folder, where `app.py`
and `requirements.txt` are present.

Example:

``` powershell
cd E:\HealthSense
```

### Step 2 --- Create a virtual environment

A virtual environment keeps this project's Python packages separate from
other projects.

``` powershell
python -m venv venv
```

### Step 3 --- Activate the virtual environment

For Windows PowerShell:

``` powershell
.\venv\Scripts\Activate.ps1
```

After activation, the terminal should show `(venv)` at the beginning of
the prompt.

If PowerShell blocks activation, run this command in the same terminal:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

``` powershell
.\venv\Scripts\Activate.ps1
```

This changes the execution policy only for the current PowerShell
process.

### Step 4 --- Upgrade pip

``` powershell
python -m pip install --upgrade pip
```

### Step 5 --- Install project dependencies

``` powershell
python -m pip install -r requirements.txt
```

The Streamlit application requires Streamlit. If it is not included in
the requirements file, install it:

``` powershell
python -m pip install streamlit
```

If the training notebook requires Jupyter and plotting libraries,
install any missing notebook dependencies as well:

``` powershell
python -m pip install notebook matplotlib seaborn
```

If `test_api.py` uses the Requests library and it is not installed:

``` powershell
python -m pip install requests
```

### Step 6 --- Download NLTK language resources

The preprocessing code uses the NLTK English stopwords list and WordNet
lemmatizer data.

Run this once in the activated virtual environment:

``` powershell
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

If your installed preprocessing or notebook code also uses WordNet's
Open Multilingual WordNet data, you can download it with:

``` powershell
python -c "import nltk; nltk.download('omw-1.4')"
```

### Step 7 --- Check installed packages

``` powershell
python -m pip check
```

A successful check should report:

``` text
No broken requirements found.
```

------------------------------------------------------------------------

## 11. Prepare or regenerate the model

**Skip this section if the saved model files are already present and you
only want to run the applications.**

1.  Open the `notebooks` folder.
2.  Open the training notebook in Jupyter or VS Code.
3.  Run the notebook cells in order, from the beginning.
4.  Check the dataset loading and cleaning outputs.
5.  Check the preprocessing output.
6.  Run the train-test split and TF-IDF feature extraction cells.
7.  Train and compare the machine-learning models.
8.  Review the evaluation metrics and confusion matrix.
9.  Run the model-saving cell.
10. Confirm that the model files are present in the `model` folder.

The application needs these files:

``` text
model/healthsense_model.pkl
model/tfidf_vectorizer.pkl
model/evaluation_results.pkl
```

Do not mix a model from one training run with a vectorizer from another
training run.

------------------------------------------------------------------------

## 12. Run the Flask API

Flask provides an HTTP API for sending symptom text and receiving a
classification result.

### Step 1 --- Open a terminal

Open a new terminal in VS Code and activate the virtual environment:

``` powershell
cd E:\HealthSense
.\venv\Scripts\Activate.ps1
```

### Step 2 --- Start the API

``` powershell
python app.py
```

The local development API runs at:

``` text
http://127.0.0.1:5000
```

Keep this terminal open while testing the API.

### Step 3 --- Check API health

Open a second PowerShell terminal, activate the same virtual
environment, and run:

``` powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/health" -Method Get
```

The health endpoint should report that the model and vectorizer are
loaded.

### Step 4 --- Test a prediction

Run this in the second PowerShell terminal:

``` powershell
$body = '{"symptoms":"I have itching and a skin rash"}'

Invoke-RestMethod -Uri "http://127.0.0.1:5000/predict" -Method Post -ContentType "application/json" -Body $body
```

A successful response has `status: success` and includes a predicted
dataset category. The exact category and model score depend on the saved
model and input.

### API endpoints

  -----------------------------------------------------------------------
  Endpoint                Method                  Purpose
  ----------------------- ----------------------- -----------------------
  `/`                     GET                     Returns API information

  `/health`               GET                     Checks model and
                                                  vectorizer loading

  `/predict`              POST                    Accepts symptom text
                                                  and returns a predicted
                                                  category
  -----------------------------------------------------------------------

### Example request body

``` json
{
  "symptoms": "I have itching and a skin rash"
}
```

### Example response format

``` json
{
  "status": "success",
  "predicted_category": "Fungal infection",
  "notice": "This is a dataset classification result, not a medical diagnosis."
}
```

The example category is illustrative. The actual response depends on the
model and input.

### Test using the Python test script

If `test_api.py` is configured to call the local Flask server, keep the
Flask terminal running and execute this in another terminal:

``` powershell
python test_api.py
```

------------------------------------------------------------------------

## 13. Run the Streamlit website

Streamlit provides the interactive user interface.

### Step 1 --- Open another terminal

Keep the Flask terminal running if you also want to test the API. Open a
separate terminal for Streamlit.

``` powershell
cd E:\HealthSense
.\venv\Scripts\Activate.ps1
```

### Step 2 --- Start Streamlit

``` powershell
python -m streamlit run streamlit_app.py
```

Streamlit normally opens the website automatically. If it does not, open
this address in your browser:

``` text
http://localhost:8501
```

### Main website sections

  -----------------------------------------------------------------------
  Section                             What it does
  ----------------------------------- -----------------------------------
  Home                                Shows the project overview and
                                      system information

  Predict Category                    Accepts a written symptom
                                      description and displays the
                                      predicted dataset category

  Model Insights                      Displays model details, evaluation
                                      metrics and classification
                                      information

  Prediction History                  Shows predictions from the current
                                      app session and allows CSV export

  About Project                       Explains the objective,
                                      technologies and workflow
  -----------------------------------------------------------------------

### How to use the prediction page

1.  Open **Predict Category**.
2.  Optionally select a sample description.
3.  Enter a symptom description in the text box.
4.  Select **Classify text**.
5.  Review the predicted dataset category.
6.  Open the preprocessing details if you want to inspect the cleaned
    text.
7.  Review the top raw model outputs if they are available.

The displayed model score is a raw model output. It is not a calibrated
medical probability or diagnostic confidence.

### Prediction history

-   History is stored in the active Streamlit session.
-   The user can review the current session's predictions.
-   The user can download the history as a CSV file.
-   Clearing the session history removes the entries from that active
    session.
-   History is not a permanent database.

------------------------------------------------------------------------

## 14. Running both applications

If you want to use both Flask and Streamlit at the same time:

**Terminal 1 --- Flask API**

``` powershell
cd E:\HealthSense
.\venv\Scripts\Activate.ps1
python app.py
```

**Terminal 2 --- Streamlit website**

``` powershell
cd E:\HealthSense
.\venv\Scripts\Activate.ps1
python -m streamlit run streamlit_app.py
```

The Flask API uses port `5000`. Streamlit normally uses port `8501`.

The current Streamlit application loads the saved model and vectorizer
directly. Running Flask is not required just to use the Streamlit
prediction page.

------------------------------------------------------------------------

## 15. Common errors and solutions

### Error 1 --- `ModuleNotFoundError`

**Reason:** A required Python package is not installed in the active
environment.

**Solution:**

``` powershell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If the missing package is Streamlit:

``` powershell
python -m pip install streamlit
```

### Error 2 --- NLTK `LookupError`

**Reason:** NLTK language resources are missing.

**Solution:**

``` powershell
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

Restart the application after downloading the resources.

### Error 3 --- Model file not found

**Reason:** A required `.pkl` file is missing or the terminal is not in
the project root.

**Solution:**

``` powershell
cd E:\HealthSense
dir model
```

Check that the model and vectorizer files exist in the `model` folder.

### Error 4 --- Model/vectorizer feature mismatch

**Reason:** The model and TF-IDF vectorizer may have been saved from
different training runs.

**Solution:** Run the training notebook and save the selected model and
fitted vectorizer together. Then restart the application.

### Error 5 --- Flask address already in use

**Reason:** Another process is already using port `5000`.

**Solution:** Stop the earlier Flask process with `Ctrl + C`, or
identify the process using the port before starting another server.

### Error 6 --- Streamlit page does not open

**Solution:**

1.  Check the terminal for an error message.
2.  Confirm that the virtual environment is active.
3.  Confirm Streamlit is installed.
4.  Run the command again:

``` powershell
python -m streamlit run streamlit_app.py
```

5.  Open `http://localhost:8501` manually.

### Error 7 --- PowerShell shows `>>`

**Reason:** PowerShell is waiting for the rest of an unfinished command,
quote or code block.

**Solution:** Press `Ctrl + C` once and paste the complete command
again.

------------------------------------------------------------------------

## 16. Limitations and responsible use

-   The model depends on the quality, size and coverage of the
    Symptom2Disease dataset.
-   A predicted category may be incorrect, especially for unfamiliar,
    short or ambiguous descriptions.
-   Dataset categories are not confirmed medical diagnoses.
-   Raw model scores are not necessarily calibrated probabilities.
-   The system has not been clinically validated.
-   Prediction history is temporary and session-based.
-   The project must not be used for treatment, medication, triage or
    emergency decisions.

For medical concerns, consult a qualified healthcare professional. Do
not delay urgent care because of an application result.

------------------------------------------------------------------------

## 17. Future enhancements

1.  Add more diverse and carefully validated text datasets.
2.  Evaluate models using a separate untouched test set.
3.  Compare additional machine-learning algorithms.
4.  Improve input validation and automated testing.
5.  Improve accessibility and user-interface usability.
6.  Add more detailed model monitoring and evaluation displays.
7.  Deploy the application using an appropriate hosting platform with
    suitable security controls.

------------------------------------------------------------------------

## 18. Conclusion

HealthSense demonstrates an end-to-end NLP and machine-learning
text-classification workflow. It covers dataset preparation, text
preprocessing, TF-IDF feature extraction, model comparison, evaluation,
model saving, API development and an interactive web application.

The project combines Python, NLTK, Scikit-learn, Flask and Streamlit to
show how written text can be transformed into numerical features and
classified into categories learned from a dataset.

------------------------------------------------------------------------

## 19. Academic disclaimer

**HealthSense is an educational B.Tech project prototype. It is not a
medical device, diagnostic system or substitute for professional medical
advice. A predicted category does not confirm that a person has a
disease.**


python app.py
python -m streamlit run streamlit_app.py
streamlit run streamlit_app.py
Copy-Item streamlit_app.py streamlit_app_backup.py
