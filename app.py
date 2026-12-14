
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
kmeans_model = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")
st.set_page_config(
    page_title="CustomerIQ | Customer Segmentation",
    page_icon="📊",
    layout="wide"
)


st.title("CustomerIQ")

st.write(
    "Customer Segmentation using K-Means Clustering"
)

st.markdown(
    "Explore customer groups based on their annual income "
    "and spending score. Enter individual customer details "
    "or upload a CSV file to identify customer segments."
)
st.divider()
single_tab, bulk_tab = st.tabs(
    ["Single Customer", "Bulk Customer Upload"]
)

with single_tab:

    st.subheader("Analyze an Individual Customer")

    st.write(
        "Enter the customer's annual income and spending score "
        "to identify their customer segment."
    )

    annual_income = st.number_input(
        "Annual Income (in $1,000s)",
        min_value=0.0,
        value=50.0,
        step=1.0
    )

    spending_score = st.number_input(
        "Spending Score (1-100)",
        min_value=1,
        max_value=100,
        value=50,
        step=1
    )

    predict_button = st.button(
        "Predict Customer Segment",
        key="single_predict"
    )

    # Customer segment names
    cluster_names = {
        0: "Average Customers",
        1: "Premium Customers",
        2: "Enthusiastic Spenders",
        3: "Careful Spenders",
        4: "Low-Income, Low-Spending Customers"
    }

    # Run prediction when button is clicked
    if predict_button:

        # Prepare customer data
        customer_data = pd.DataFrame({
            "Annual Income (k$)": [annual_income],
            "Spending Score (1-100)": [spending_score]
        })

        # Scale the customer data
        customer_scaled = scaler.transform(customer_data)

        # Predict the cluster
        predicted_cluster = kmeans_model.predict(customer_scaled)[0]

        # Get the customer segment name
        segment = cluster_names[predicted_cluster]

        # Display prediction
        st.success(f"Customer Segment: {segment}")

        st.write(f"Assigned Cluster: {predicted_cluster}")
        
        # Load original customer dataset
        original_data = pd.read_csv("Mall_Customers.csv")

        # Select the two clustering features
        original_features = original_data[
            ["Annual Income (k$)", "Spending Score (1-100)"]
        ]

        # Assign existing customers to their clusters
        original_data["Cluster"] = kmeans_model.predict(
            scaler.transform(original_features)
        )

        original_data["Customer Segment"] = (
            original_data["Cluster"].map(cluster_names)
        )

        # Create scatter plot
        st.subheader("Customer Position in Existing Segments")

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.scatterplot(
            data=original_data,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            hue="Customer Segment",
            palette="muted",
            s=60,
            ax=ax
        )

        # Highlight the newly entered customer
        ax.scatter(
            annual_income,
            spending_score,
            color="red",
            marker="*",
            s=250,
            edgecolor="black",
            label="New Customer",
            zorder=5
        )

        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
        ax.legend(
            title="Customer Segment",
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )

        ax.grid(alpha=0.2)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)


# Bulk customer upload section
with bulk_tab:

    st.subheader("Analyze Multiple Customers")

    st.write(
        "Upload a CSV file containing customer income and "
        "spending score data to classify multiple customers."
    )

    uploaded_file = st.file_uploader(
        "Choose a customer CSV file",
        type=["csv"]
    )

    # Process uploaded CSV file
    if uploaded_file is not None:

        try:
            # Read the uploaded CSV
            uploaded_data = pd.read_csv(uploaded_file)

            # Required columns
            required_columns = [
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]

            # Check for missing columns
            missing_columns = [
                col for col in required_columns
                if col not in uploaded_data.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            elif uploaded_data.empty:
                st.error("The uploaded CSV file contains no customer records.")

            else:
                st.success("CSV file uploaded successfully!")

                st.write("Preview of uploaded customer data:")
                st.dataframe(uploaded_data.head())

        

                # Select the required customer features
                customer_features = uploaded_data[
                    required_columns
                ].copy()

                # Convert values into numeric format
                for col in required_columns:
                    customer_features[col] = pd.to_numeric(
                        customer_features[col],
                        errors="coerce"
                    )

                # Check for missing or invalid values
                if customer_features.isna().any().any():

                    st.error(
                        "Some customer records contain missing "
                        "or non-numeric values. Please correct your CSV."
                    )

                # Check for infinite values
                elif not np.isfinite(customer_features).all().all():

                    st.error(
                        "The CSV contains invalid infinite values."
                    )

                
                # Check valid income and spending score ranges
                if (customer_features["Annual Income (k$)"] < 0).any():
                    st.error("Annual income cannot be negative.")

                elif not customer_features[
                    "Spending Score (1-100)"
                ].between(1, 100).all():
                    st.error("Spending score must be between 1 and 100.")

                else:
                    st.success(
                        "Customer data validation completed successfully!"
                    )

                    # Scale all customer records
                    scaled_customers = scaler.transform(
                        customer_features
                    )

                    # Predict clusters
                    predictions = kmeans_model.predict(
                        scaled_customers
                    )

                    # Add predictions to the original data
                    uploaded_data["Cluster"] = predictions

                    uploaded_data["Customer Segment"] = (
                        uploaded_data["Cluster"].map(cluster_names)
                    )

                    # Display prediction results
                    st.subheader("Customer Segmentation Results")

                    st.dataframe(
                        uploaded_data,
                        use_container_width=True
                    )
                    
                    # Convert prediction results into CSV
                    csv_output = uploaded_data.to_csv(
                        index=False
                    ).encode("utf-8")

                    # Download button
                    st.download_button(
                        label="Download Prediction Results",
                        data=csv_output,
                        file_name="CustomerIQ_Results.csv",
                        mime="text/csv"
                    )
                    
                    # Customer cluster visualization
                    st.subheader("Customer Cluster Visualization")

                    fig, ax = plt.subplots(figsize=(9, 5))

                    sns.scatterplot(
                        data=uploaded_data,
                        x="Annual Income (k$)",
                        y="Spending Score (1-100)",
                        hue="Customer Segment",
                        palette="muted",
                        s=80,
                        ax=ax
                    )

                    ax.set_title("Customer Distribution by Segment")
                    ax.set_xlabel("Annual Income (k$)")
                    ax.set_ylabel("Spending Score (1-100)")
                    ax.grid(alpha=0.2)

                    ax.legend(
                        title="Customer Segment",
                        bbox_to_anchor=(1.02, 1),
                        loc="upper left"
                    )

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)
                    
                    # Customer segment summary
                    st.subheader("Customer Segment Summary")

                    segment_counts = (
                        uploaded_data["Customer Segment"]
                        .value_counts()
                        .reindex(
                            list(cluster_names.values()),
                            fill_value=0
                        )
                        .rename_axis("Customer Segment")
                        .reset_index(name="Number of Customers")
                    )

                    st.dataframe(
                        segment_counts,
                        use_container_width=True,
                        hide_index=True
                    )




        except Exception as e:
            st.error(f"Unable to read the CSV file: {e}")


