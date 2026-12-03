# 🌍 SAFAR – Personalized Travel Recommendation System

### Your Journey, Your Destination

Safar is a machine learning-based travel recommendation system designed to help users discover personalized tourist destinations across India based on their travel preferences, budget, trip duration, and preferred month of visit.

The application uses content-based filtering, TF-IDF Vectorization, and Cosine Similarity to generate relevant travel recommendations through an interactive Streamlit web interface.

## 🎯 Project Objectives

- Provide personalized travel recommendations.
- Simplify travel planning and destination selection.
- Recommend destinations within the user's budget and trip duration.
- Identify suitable destinations based on the preferred month of travel.
- Deliver an interactive and user-friendly travel planning experience.

## ✨ Key Features

- Personalized destination recommendations.
- Multiple travel category selection.
- Budget-based filtering.
- Trip duration filtering.
- Month-based destination recommendations.
- Destination photographs using image URLs.
- Estimated travel budgets and recommended stay duration.
- Best visiting months and seasons.
- Destination ratings and attraction details.
- Search and explore destinations across India.
- Download recommendations in CSV format.
- Interactive Streamlit user interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| TF-IDF | Feature extraction |
| Cosine Similarity | Recommendation ranking |
| Streamlit | Interactive web application |
| HTML & CSS | User interface customization |
| Jupyter Notebook | Data preprocessing and model development |
| GitHub | Version control and project hosting |

## 📊 Dataset Description

The project uses a consolidated dataset containing 417 tourist destinations across India, covering various travel categories, states, regions, and traveller preferences.

### Dataset Attributes

- Destination Name
- State and City
- Zone and Region
- Travel Category
- Recommended Stay Duration
- Estimated Budget per Person
- Best Visiting Months
- Best Visiting Season
- Tourist Attractions
- Traveller Types
- Sample Ratings
- Estimated Transportation Cost
- Estimated Food Cost
- Estimated Accommodation Cost
- Destination Image URLs

### Data Preprocessing

- Merging multiple travel datasets.
- Handling missing values.
- Removing duplicate records.
- Standardizing column names.
- Cleaning textual attributes.
- Converting numerical attributes into appropriate data types.
- Integrating destination image URLs.
- Combining relevant features for recommendation generation.

## 🧠 Machine Learning Methodology

Safar uses a **Content-Based Recommendation System** to recommend destinations based on their characteristics and user preferences.

### 1. Feature Extraction

Relevant destination attributes, including travel category, attractions, traveller types, best season, and visiting months, are combined into a textual feature representation.

### 2. TF-IDF Vectorization

Term Frequency–Inverse Document Frequency converts textual destination features into numerical vectors while assigning importance to relevant terms.

### 3. Cosine Similarity

Cosine Similarity measures the similarity between the user's travel preferences and destination feature vectors.

Destinations with higher similarity scores are considered more relevant to the user's interests.

### 4. Recommendation Filtering

Recommendations are filtered based on:

- Maximum travel budget.
- Maximum stay duration.
- Preferred month of visit.
- Selected travel interests.

### 5. Recommendation Ranking

Matching destinations are ranked using similarity scores and sample ratings. The most relevant destinations are displayed through the Streamlit interface.

## 🔄 System Workflow

User Travel Preferences  
↓  
Dataset Loading and Preprocessing  
↓  
Feature Extraction  
↓  
TF-IDF Vectorization  
↓  
Cosine Similarity Calculation  
↓  
Budget, Duration and Month Filtering  
↓  
Recommendation Ranking  
↓  
Personalized Destination Recommendations

## 📁 Project Structure

```text
Safar-Travel-Recommendation-System/
│
├── Safar.py
├── Safar.ipynb
├── Safar_Destinations_With_Images.csv
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/
    ├── home.png
    ├── preferences.png
    ├── recommendations.png
    └── explore.png
```

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/anandkhushboo1311/Safar-Travel-Recommendation-System.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Safar-Travel-Recommendation-System
```

### Step 3: Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
python -m streamlit run Safar.py
```

### Step 5: Open the Application

Visit the following URL in your browser:

http://localhost:8501

## 🖥️ Streamlit User Interface

### Home Page

Displays the project overview, total tourist destinations, states covered, and available travel categories.

Travel Preferences

Allows users to select their travel interests, maximum budget, preferred month, and stay duration.

Personalized Recommendations

Displays recommended destinations along with photographs where available, estimated budgets, best visiting months, recommended duration, and attraction details.

Explore Destinations

Allows users to search and explore destinations available in the dataset.

🔮 Future Enhancements

Integration of real-time weather APIs.

Real-time hotel and transportation price estimation.

Interactive maps and geographical visualization.

AI-powered travel itinerary generation.

Hybrid recommendation system.

User authentication and saved destinations.

Multilingual support.

Integration with travel booking platforms.

User feedback-based recommendation improvements.

Cloud deployment for public accessibility.

📌 Limitations

Travel budgets, durations, and sample ratings are dataset estimates.

Image availability depends on external image URLs.

Recommendations depend on the quality and completeness of the dataset.

The application does not currently provide real-time booking information.

📚 Data and Image Credits

The application uses consolidated Indian travel destination datasets and externally hosted destination photographs. Original dataset sources, image creators, and applicable licenses should be credited before public redistribution.

SAFAR – Discover India, One Destination at a Time. 🌏
