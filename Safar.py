import streamlit as st
import pandas as pd
import numpy as np
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Safar - Travel Recommendation",
    page_icon="🌍",
    layout="wide"
)


# -----------------------------------------
# LOAD DATASET
# -----------------------------------------

@st.cache_data
def load_data():

    path = Path(__file__).parent / "Safar_Destinations_With_Images.csv"

    df = pd.read_csv(path)

    # Standardize column names
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    # Combine duplicate columns
    for col in df.columns[df.columns.duplicated()].unique():
        combined = df.loc[:, df.columns == col].bfill(axis=1).iloc[:, 0]
        df = df.drop(columns=col)
        df[col] = combined

    # Combine image columns, preferring image_url_y.
    images = pd.Series(pd.NA, index=df.index, dtype="string")
    for col in ("image_url_y", "image_url_x", "image_url"):
        if col in df.columns:
            values = df[col].astype("string").str.strip()
            values = values.where(values.str.startswith(("https://", "http://"), na=False))
            images = images.fillna(values)
    df["image_url"] = images

    numeric_columns = [
        "recommended_days",
        "estimated_budget_inr_per_person",
        "sample_rating",
        "estimated_local_transport_inr",
        "estimated_food_inr_per_day",
        "estimated_stay_inr_per_night"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

df = load_data()

st.sidebar.caption(f"Image URLs available: {df['image_url'].notna().sum()} / {len(df)}")


# -----------------------------------------
# CUSTOM CSS
# -----------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f8f5;
}

.hero {
    background: linear-gradient(
        135deg, #124d46, #27866c
    );
    padding: 45px;
    border-radius: 20px;
    text-align: center;
    color: white;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 55px;
    letter-spacing: 8px;
    color: white;
}

.hero p {
    font-size: 20px;
    color: white;
}

.stButton > button {
    background-color: #176b57;
    color: white;
    border-radius: 10px;
    width: 100%;
    font-size: 18px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------------
# WEBSITE HEADER
# -----------------------------------------

st.markdown("""
<div class="hero">
    <h1>🌍 SAFAR</h1>
    <p>Your Journey, Your Destination</p>
    <p>Discover your next adventure across India</p>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------
# MONTH MATCHING
# -----------------------------------------

months = [
    "January", "February", "March",
    "April", "May", "June",
    "July", "August", "September",
    "October", "November", "December"
]


def matches_month(value, selected_month):

    if pd.isna(value):
        return False

    text = str(value).lower().strip()

    if any(word in text for word in [
        "all year", "throughout the year",
        "year round", "all months", "year-round"
    ]):
        return True

    short_months = [m[:3].lower() for m in months]

    selected = selected_month[:3].lower()

    # Handle ranges such as October-March
    ranges = re.findall(
        r"([a-z]{3})[a-z]*\s*(?:-|–|—|to)\s*([a-z]{3})[a-z]*",
        text
    )

    for start, end in ranges:

        if start in short_months and end in short_months:

            a = short_months.index(start)
            b = short_months.index(end)

            if a <= b:
                valid = short_months[a:b + 1]
            else:
                valid = short_months[a:] + short_months[:b + 1]

            if selected in valid:
                return True

    # Handle individual months
    tokens = re.findall(r"[a-z]+", text)

    return selected in [word[:3] for word in tokens]


# -----------------------------------------
# MACHINE LEARNING RECOMMENDATION ENGINE
# -----------------------------------------

@st.cache_resource
def build_model(data):

    features = [
        "category",
        "attractions_tags",
        "traveller_types",
        "best_season",
        "best_months"
    ]

    available = [
        col for col in features
        if col in data.columns
    ]

    combined_features = (
        data[available]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    feature_matrix = vectorizer.fit_transform(
        combined_features
    )

    return vectorizer, feature_matrix


vectorizer, feature_matrix = build_model(df)


def recommend(preferences, budget, days, month):

    results = df.copy()

    # Generate user preference vector
    user_input = " ".join(preferences)

    user_vector = vectorizer.transform(
        [user_input]
    )

    # Calculate similarity
    results["similarity_score"] = cosine_similarity(
        user_vector,
        feature_matrix
    ).flatten()

    # Filter by budget
    results = results[
        results["estimated_budget_inr_per_person"]
        <= budget
    ]

    # Filter by maximum trip duration
    results = results[
        results["recommended_days"] <= days
    ]

    # Filter by month of visit
    results = results[
        results["best_months"].apply(
            lambda x: matches_month(x, month)
        )
    ]

    # Filter irrelevant preferences
    if preferences:
        results = results[
            results["similarity_score"] > 0
        ]

    # Sort recommendations
    results = results.sort_values(
        by=["similarity_score", "sample_rating"],
        ascending=[False, False]
    )

    return results.head(12)


# -----------------------------------------
# NAVIGATION
# -----------------------------------------

home, recommendation, explore, about = st.tabs([
    "🏠 Home",
    "🧭 Recommendations",
    "📍 Explore Destinations",
    "ℹ️ About"
])


# -----------------------------------------
# HOME PAGE
# -----------------------------------------

with home:

    st.header("Explore Incredible India")

    st.write("""
    Safar helps you discover personalized travel
    destinations based on your interests, budget,
    trip duration and preferred month of travel.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Tourist Destinations",
        len(df)
    )

    col2.metric(
        "States Covered",
        df["state"].nunique()
    )

    col3.metric(
        "Travel Categories",
        df["category"].nunique()
    )

    st.subheader("Find your next destination")

    st.info(
        "Open the Recommendations tab "
        "to plan your personalized trip."
    )


# -----------------------------------------
# RECOMMENDATION PAGE
# -----------------------------------------

with recommendation:

    st.header("Plan Your Perfect Trip")

    with st.form("travel_preferences"):

        col1, col2 = st.columns(2)

        with col1:

            preferences = st.multiselect(
                "🌴 Select your travel preferences",
                options=sorted(
                    df["category"].dropna().unique()
                )
            )

            budget = st.slider(
                "💰 Maximum budget per person (₹)",
                min_value=1000,
                max_value=100000,
                value=15000,
                step=500
            )

        with col2:

            month = st.selectbox(
                "📅 Month of visit",
                months
            )

            days = st.slider(
                "🗓️ Maximum stay duration (days)",
                min_value=1,
                max_value=30,
                value=5
            )

        submitted = st.form_submit_button(
            "🔍 Find My Destinations"
        )

    if submitted:

        st.session_state["results"] = recommend(
            preferences,
            budget,
            days,
            month
        )

    if "results" in st.session_state:

        results = st.session_state["results"]

        st.header("✨ Recommended Destinations")

        if results.empty:

            st.warning(
                "No matching destinations found. "
                "Try increasing your budget or duration, "
                "or selecting another month."
            )

        else:

            st.success(
                f"Found {len(results)} recommended destinations!"
            )

            columns = st.columns(3)

            for i, (_, row) in enumerate(
                results.iterrows()
            ):

                with columns[i % 3]:

                    with st.container(border=True):

                        # Destination photograph
                        image_url = row.get("image_url", "")
                        image_url = str(image_url).strip() if pd.notna(image_url) else ""

                        if image_url.startswith(("https://", "http://")):
                            try:
                                st.image(image_url, use_container_width=True)
                            except Exception as e:
                                st.warning(f"Image error: {e}")
                        else:
                            st.caption("📷 Image unavailable")

                        if image_url.startswith(("https://", "http://")):
                            st.markdown(f"[Open destination image]({image_url})")

                        # Destination name
                        st.subheader(
                            row["place_name"]
                        )

                        st.write(
                            f"📍 {row['state']}"
                        )

                        st.write(
                            f"🌴 Category: {row['category']}"
                        )

                        st.write(
                            f"💰 Budget: ₹"
                            f"{row['estimated_budget_inr_per_person']:,.0f}"
                        )

                        st.write(
                            f"🗓️ Duration: "
                            f"{row['recommended_days']:g} days"
                        )

                        st.write(
                            f"📅 Best months: "
                            f"{row['best_months']}"
                        )

                        st.write(
                            f"☀️ Best season: "
                            f"{row.get('best_season', 'Unknown')}"
                        )

                        rating = row.get("sample_rating")

                        if pd.notna(rating):
                            st.write(
                                f"⭐ Sample rating: {rating}/5"
                            )

                        with st.expander(
                            "View More Details"
                        ):

                            st.write(
                                "Attractions:",
                                row.get(
                                    "attractions_tags",
                                    "Not available"
                                )
                            )

                            st.write(
                                "Suitable for:",
                                row.get(
                                    "traveller_types",
                                    "Not available"
                                )
                            )

            # Download recommendations
            st.download_button(
                label="📥 Download Recommendations",
                data=results.to_csv(index=False),
                file_name="Safar_recommendations.csv",
                mime="text/csv"
            )


# -----------------------------------------
# EXPLORE DESTINATIONS
# -----------------------------------------

with explore:

    st.header("Explore All Destinations")

    search = st.text_input(
        "Search for a destination"
    )

    filtered = df[
        df["place_name"].astype(str).str.contains(
            search,
            case=False,
            na=False,
            regex=False
        )
    ]

    display_columns = [
        "place_name",
        "state",
        "category",
        "best_months",
        "recommended_days",
        "estimated_budget_inr_per_person"
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True
    )


# -----------------------------------------
# ABOUT PAGE
# -----------------------------------------

with about:

    st.header("About Safar")

    st.write("""
    Safar is a personalized travel recommendation
    system that uses content-based filtering to
    suggest tourist destinations across India.

    Recommendations are generated using TF-IDF
    Vectorization and Cosine Similarity, combined
    with budget, duration and travel month filters.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - TF-IDF Vectorization
    - Cosine Similarity
    - Streamlit
    """)

    st.caption(
        "Budgets, durations and sample ratings "
        "are dataset estimates, not live travel prices."
    )
