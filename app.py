import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = "models/best_model.joblib"
DATA_PATH = "data/final_house_data.csv"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def get_house_size_category(bhk):
    if bhk == 1:
        return "Small"
    if bhk == 2:
        return "Medium"
    if bhk == 3:
        return "Large"
    if 4 <= bhk <= 5:
        return "Very Large"
    return "Luxury"


def safe_dropdown_options(df, column, default="Unknown"):
    if column not in df.columns:
        return [default]

    values = df[column].dropna().astype(str).unique().tolist()
    values = sorted(values)

    if not values:
        return [default]

    return values


def main():
    st.set_page_config(
        page_title="House Price Prediction System",
        page_icon="🏠",
        layout="wide"
    )

    st.title("🏠 House Price Prediction System")
    st.write(
        "Predict house prices in INR lakhs using city, location, area, "
        "BHK, bathrooms, and property details."
    )

    try:
        model = load_model()
        df = load_data()
    except FileNotFoundError as error:
        st.error(f"Required file not found: {error}")
        return
    except Exception as error:
        st.error(f"Error loading app files: {error}")
        return

    st.subheader("Enter Property Details")

    city_options = safe_dropdown_options(df, "City")
    city = st.selectbox("City", city_options)

    city_df = df[df["City"].astype(str) == city] if "City" in df.columns else df
    location_options = safe_dropdown_options(city_df, "Location")
    location = st.selectbox("Location", location_options)

    col1, col2, col3 = st.columns(3)

    with col1:
        area = st.number_input(
            "Area",
            min_value=100.0,
            max_value=50000.0,
            value=1000.0,
            step=50.0
        )

        bhk = st.slider("BHK", min_value=1, max_value=10, value=2)

        bathroom = st.slider("Bathroom", min_value=1, max_value=10, value=2)

    with col2:
        balcony = st.slider("Balcony", min_value=0, max_value=5, value=1)

        parking = st.slider("Parking", min_value=0, max_value=5, value=1)

        area_type = st.selectbox(
            "Area Type",
            safe_dropdown_options(df, "Area_Type")
        )

    with col3:
        availability = st.selectbox(
            "Availability",
            safe_dropdown_options(df, "Availability")
        )

        furnishing = st.selectbox(
            "Furnishing",
            safe_dropdown_options(df, "Furnishing")
        )

        property_type = st.selectbox(
            "Property Type",
            safe_dropdown_options(df, "Property_Type")
        )

    house_size_category = get_house_size_category(bhk)

    input_data = pd.DataFrame([{
        "City": city,
        "Location": location,
        "Area": area,
        "BHK": bhk,
        "Bathroom": bathroom,
        "Balcony": balcony,
        "Parking": parking,
        "Area_Type": area_type,
        "Availability": availability,
        "Furnishing": furnishing,
        "Property_Type": property_type,
        "House_Size_Category": house_size_category,
    }])

    if st.button("Predict Price", type="primary"):
        try:
            prediction = model.predict(input_data)[0]
            st.success(f"Predicted House Price: ₹{prediction:.2f} lakhs")
        except Exception as error:
            st.error(f"Prediction failed: {error}")

    st.divider()

    with st.expander("Dataset Stats"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.metric("Rows", df.shape[0])

        with col_b:
            st.metric("Columns", df.shape[1])

        with col_c:
            if "Price" in df.columns:
                avg_price = df["Price"].mean()
                st.metric("Average Price", f"₹{avg_price:.2f} lakhs")
            else:
                st.metric("Average Price", "Not available")

        if "Price" in df.columns:
            st.subheader("Price Distribution")
            st.bar_chart(df["Price"])


if __name__ == "__main__":
    main()