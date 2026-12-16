# Advanced-NLP-Project
A complete Natural Language Processing project covering text preprocessing, tokenization, vocabulary creation, text representation and embeddings using the AG News dataset.

# Complete NLP Text Preprocessing and Representation Pipeline
Natural Language Processing (NLP) is a branch of Artificial Intelligence (AI) that enables computers to understand, interpret, process, and generate human language.

Complete NLP Text Preprocessing and Representation Pipeline
The main objective is to transform raw text into numerical representations that machine learning and deep learning models can understand.

## Project Overview
This project explores an end-to-end Natural Language Processing (NLP) pipeline, including text cleaning, normalization, tokenization, and text representation.

## Dataset Information
- Training dataset: 120,000 records
- Testing dataset: 7,600 records
- Columns: `text`, `label`

### What are we building?
I am not building a chatbot or a website in this project. I am building an NLP pipeline that takes raw news articles, processes their text, and converts that text into numerical representations that computers can understand and analyze.

We are building an end-to-end NLP preprocessing and text representation pipeline.

Think of it as a factory. Raw text enters the factory, passes through different processing stages, and comes out in numerical forms that can be used by machine learning algorithms.

1. Raw news articles: Original text from the AG News dataset

2. Text preprocessing: Cleaning, stopword removal, stemming, lemmatization and normalization

3. Tokenization: Breaking text into smaller units called tokens

4. Vocabulary and token IDs: Creating a vocabulary and assigning numerical IDs to tokens

5. Text representation: One-Hot Encoding, Bag of Words, TF-IDF and Word2Vec

6. Analysis and visualization: Compare representations, calculate cosine similarity and visualize embeddings using PCA and t-SNE

### Raw text → Clean text → Tokens → Numbers → Analysis.


## Learning Notes and Key Concepts

##### 1. Exploratory Data Analysis (EDA) ####
EDA stands for Exploratory Data Analysis. It is the process of examining and understanding a dataset before applying data preprocessing or machine learning.

### a. Dataset Structure
- **Row:** One individual record in a dataset.
- **Column:** A feature or attribute describing the records.
- **Feature:** Information used by a machine learning model.
- **Label:** The category or answer that a model is expected to predict.
- **DataFrame:** A two-dimensional table provided by the Pandas library.

### b. Data Types
- **object:** Used for text strings in this dataset.
- **int64:** Used for integer values.


What is Parquet?
Parquet is a file format used to store structured data, similar to CSV and Excel.
For example:
•	CSV stores data in a text-based table.
•	Excel stores data in spreadsheets.
•	Parquet stores data in a format optimized for efficient data storage and reading.
We can use Python's Pandas library to read Parquet files.


Step 2 — Explore the structure of our datasets
Our next task is called Exploratory Data Analysis (EDA).
What is EDA?
EDA stands for Exploratory Data Analysis.

It is the process of examining a dataset before doing any data processing or machine learning.

Think of it like opening an Excel file for the first time and investigating:
- How much data do we have?
- What information does it contain?
- Are there missing values?
- Are there repeated records?
- What does the data look like?

Understanding your dataset
You have two datasets:
Dataset	   Rows	  Columns
Training	120,000	  2
Testing   	7,600  	2
Your dataset contains two columns:
- text: The actual news article or news text. This is the information our NLP project will process.
- label: A numerical category assigned to each news article. It tells us which category the article belongs to.
  

### c. Class 
A category that a machine learning model predicts. In your project, each label represents a class of news.

Class distribution: Shows how many records belong to each class.

Balanced dataset: A dataset in which the classes have approximately equal numbers of records.

Imbalanced dataset: A dataset in which some classes have considerably more records than others.

### Class Distribution

The dataset contains four classes (labels 0, 1, 2, and 3).

**Training dataset:**
- Label 0: 30,000 records
- Label 1: 30,000 records
- Label 2: 30,000 records
- Label 3: 30,000 records

**Testing dataset:**
- Label 0: 1,900 records
- Label 1: 1,900 records
- Label 2: 1,900 records
- Label 3: 1,900 records

**Observation:** Both datasets are perfectly balanced because all four classes contain equal numbers of records.


### d. Missing Value Analysis
- Missing value: A piece of information that is absent from a dataset.
- NaN: Means "Not a Number." Pandas commonly uses it to represent missing data.
- Data imputation: The process of filling missing values with replacement values, such as a mean, median, or another suitable value.
  
The `isnull().sum()` method was used to identify missing values.

**Results:**
- Training dataset: 0 missing values.
- Testing dataset: 0 missing values.

**Observation:** Both datasets are complete with no missing values in the `text` or `label` columns. Therefore, missing-value imputation is not required.


### e. Duplicate Analysis

The `duplicated().sum()` method was used to identify duplicate records.

**Results:**
- Training dataset: 0 duplicate records.
- Testing dataset: 0 duplicate records.

**Observation:** No duplicate records were found. Therefore, duplicate removal is not required.


### f. Text Length Analysis

The `str.len()` method was used to calculate the number of characters in each news article.

**Results:**
- Minimum text length: 100 characters
- Maximum text length: 1,012 characters
- Average text length: 236.48 characters

**Observation:** The articles vary in length, with an average of approximately 236 characters.

### g. Visualize text length distribution
Before writing the code, understand this concept:

Distribution: Shows how values are spread across a dataset.

### Histogram: A graph that groups numerical values into ranges (called bins) and shows how many observations fall into each range.

### Bar chart: A graph that uses rectangular bars to compare values between different categories.

In our project:
- X-axis: News category (labels 0, 1, 2, 3).
- Y-axis: Number of news articles.
- Each bar represents one category.

### Text classification
Text classification is an NLP task in which a computer learns to assign text to predefined categories.


### 8. News Categories

The dataset contains four news categories:

| Label | Category |
|---|---|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

The category mapping was verified by examining sample news articles from each label.

**Project Task:** This is a four-class text classification problem. The goal is to process news articles and represent their text in numerical formats for NLP analysis.

### Exploratory Data Analysis
Dataset structure

Class distribution

Missing values

Duplicate records

Text length statistics

Text length histogram

Class distribution visualization

News category identification


###### STEP 2 #########
### Text preprocessing
Now we are ready to begin the next major assignment section: Text Cleaning.

Before writing code, we'll learn what text cleaning means, why it is important, and what types of unwanted content we need to remove.

We will handle these operations one at a time:
1. Convert text to lowercase.
2. Remove HTML tags.
3. Remove URLs.
4. Remove punctuation.
5. Remove special characters.
6. Handle extra spaces and newlines.
7. Handle numbers and emojis.
   
### Convert text to lowercase: Lowercase conversion means changing all uppercase letters into lowercase letters.
### Text normalization: The process of making text consistent by applying standard rules. Lowercase conversion is one example of normalization.


### 1. Text Cleaning – Lowercase Conversion

**Purpose:** Convert all uppercase letters into lowercase letters to make text consistent.

**Python method:** `str.lower()`

**Example:**

Original:
"Wall St. Bears Claw Back Into the Black"

After conversion:
"wall st. bears claw back into the black"

### 2. Remove HTML tags
HTML stands for HyperText Markup Language. It is used to structure content on web pages.

Sometimes text collected from websites contains HTML tags that we don't need for NLP.

### Regular Expressions (Regex): It is a pattern used to find specific text inside a string.

For example, we can use a regex pattern to identify HTML tags and remove them.

re	Python library for regular expressions
re.sub()	Finds a pattern and replaces it
"r""..."""	Creates a raw string, useful for regex patterns
apply()	Applies a function to every value in a Pandas Series
def	Defines a reusable Python function
return	Sends the result back from a function

Understanding the regex pattern:

r"<[^>]+>"
- < means find an opening angle bracket.
- [^>] means match characters that are not >.
- + means one or more characters.
- > means find the closing angle bracket.
Together, this pattern identifies text that looks like an HTML tag.
### HTML Tag Removal

**Purpose:** Remove HTML tags from text while preserving the actual textual content.

**Python library:** `re`

**Function:** `re.sub()`

**Regex pattern:** `r"<[^>]+>"`

### 3. URL Removal: URL stands for Uniform Resource Locator. It is the web address used to locate a resource on the internet.
### 4. Remove punctuation
### 5: Special Character Removal.
### 6. EXTRA WHITESPACE REMOVAL
### 7.NUMBER REMOVAL
### 8: EMOJI REMOVAL
### 9: FINAL WHITESPACE CLEANUP

### 10. Stopword Removal using NLTK
Stopwords are common words that often carry less useful information for certain NLP tasks.
Examples: the, is, am, are, of, in, to

### 11. Natural Language Toolkit.NLTK is a Python library used for processing and analyzing human language (text). It is commonly used in Natural Language Processing (NLP).
### Set: A set is a Python collection that stores unique values. We use it because checking whether a word belongs to a set is efficient.

### Step 12: Stemming using Porter Stemmer: Stemming is an NLP technique that reduces words to their basic root-like form by removing prefixes or suffixes.
For example:
playing -->	play
Notice that a stemmed word is not always a grammatically correct English word. For example, happiness becomes happi.

### 13. Porter Stemmer is a popular stemming algorithm that removes common English word endings using a set of rules.
We will use the Porter Stemmer provided by NLTK.

### 14: Lemmatization using WordNet: Lemmatization is an NLP technique that reduces words to their correct dictionary form, called a lemma.
For example: running-->	run

Stemming vs. Lemmatization
There is an important difference:
### Stemming	                           Lemmatization
Removes word endings using rules	   Finds the dictionary form
May produce incomplete words	       Produces valid dictionary words
Usually faster	                     Requires more linguistic information

For example:
- Stemming: studies → studi
- Lemmatization: studies → study

### WordNet is a large English lexical database that organizes words and their meanings.
NLTK provides a WordNet lemmatizer that uses this database to find the dictionary form of words.

Why create a separate column?
We now have three useful versions:
### Column	                           Purpose
cleaned_text	           Text after cleaning and stopword removal
stemmed_text	           Text processed using Porter Stemmer
lemmatized_text        	 Text processed using WordNet

### Text Normalization.
### 15. Contraction Expansion: Contractions are shortened forms of words in English. They are commonly created by combining two words and removing some letters.
ex: do not--> don't

### 16. Repeated Character Removal.
Sometimes people write words with extra repeated letters, especially in informal text or social media.
Examples:
Original	Normalized
helloooo	hello

### 17. Abbreviation Expansion: Abbreviations are shortened forms of words or phrases.
Examples:
Abbreviation	Full form
USA	         United States of America

### 18. Name Preservation and Normalization.
1. What are named entities? Named entities are specific names of people, organizations, countries, cities, and other places.
Examples:
- People: Barack Obama, Cristiano Ronaldo
- Organizations: United Nations, Google
- Countries: Afghanistan, United States
- Cities: Kabul, London
### In NLP, names carry important information. We should avoid accidentally changing or removing them during text normalization.

### train-test splitting?
In machine learning, we divide our dataset into two parts:
- Training set: Used to teach the machine learning model.
- Testing set: Used to evaluate how well the model performs on data it hasn't seen during training.

### stratified splitting: Stratification means preserving the original class proportions in both datasets.
Since each category represents 25% of our original dataset, we want each category to represent 25% of both the training and testing sets.
stratify=y ensures that the training and testing datasets maintain approximately the same proportion of categories as the original dataset.

### random_state controls the randomness when splitting the dataset.
In simple words: It makes sure you get the same random split every time you run your code, as long as the data and other settings remain unchanged.


##### STEP 3 ######
### Tokenization: Tokenization is the process of breaking text into smaller pieces called tokens.
These tokens can be sentences, words, characters, or subwords.

1. Sentence tokenization
Divides a paragraph into individual sentences.
2. Word tokenization
Divides text into individual words and punctuation marks.
3. Character tokenization
Divides text into individual characters, including spaces and punctuation.
4. Subword tokenization
Divides words into smaller meaningful or frequently occurring pieces. This is useful for handling unfamiliar and long words.
5. Byte-level tokenization
Converts text into bytes (numerical values representing text characters). This helps computers process text at the byte level, including different languages and symbols.

In WordPiece, ## indicates that a token is a continuation of the previous token, not the beginning of a new word.
tokenization
     ↓
token + ##ization
Together, they represent the original word tokenization.

### Subword Tokenization Algorithms
Now we will study and compare three important subword algorithms:
1. BPE (Byte Pair Encoding)
2. WordPiece
3. Unigram

### BPE (Byte Pair Encoding): BPE repeatedly merges the most frequent adjacent character or token pairs to build a vocabulary.
Example: l o w → lo w → low
### Train BPE
BPE (Byte Pair Encoding) learns by repeatedly merging frequently occurring adjacent tokens.

### WordPiece: WordPiece builds a vocabulary by selecting subword units based on how useful they are for representing the training text.
It is used by BERT.
### Train WordPiece: WordPiece learns subword units based on how useful they are for representing the training data.

### Unigram: Unigram starts with a large vocabulary and removes less useful tokens while keeping effective text segmentations.
It is used by models such as T5 and ALBERT-related tokenization setups (SentencePiece Unigram is common in multilingual models).
### Train Unigram: Unigram begins with a larger set of candidate subwords and removes less useful pieces.

- BPE: Frequency (what appears often?)
- WordPiece: Usefulness (which pieces are useful?)
- Unigram: Probability (which split is most likely?)

- Algorithm	Main characteristic
BPE	Merges frequent adjacent token pairs.
WordPiece	Uses subword units selected for their usefulness.
Unigram	Selects likely segmentations using a probabilistic model.

### unique tokens: A unique token is a distinct token that appears at least once in the tokenization results.

### FINAL VISUALIZATION 

### PCA


























