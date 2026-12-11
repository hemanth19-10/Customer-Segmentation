
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)


@st.cache_resource
def load_model():

    return joblib.load(
        "customer_segmentation.pkl"
    )


bundle = load_model()

scaler = bundle["scaler"]

kmeans = bundle["kmeans"]

features = bundle["features"]

cluster_profiles = bundle["cluster_profiles"]



training_data = pd.read_csv(
    "clustered_customers.csv"
)


st.title("Customer Segmentation Dashboard")

st.write(
    "Discover customer groups using "
    "Unsupervised Machine Learning and K-Means Clustering."
)

st.info(
    "This application groups customers using annual "
    "income and spending score."
)



st.sidebar.title("Project Information")

st.sidebar.write(
    "Algorithm: K-Means Clustering"
)

st.sidebar.write(
    f"Number of Clusters: {kmeans.n_clusters}"
)

st.sidebar.write(
    "Learning Type: Unsupervised Learning"
)


tab1, tab2, tab3 = st.tabs([
    "Single Customer",
    "Bulk Customer Segmentation",
    "Cluster Analysis"
])



with tab1:

    st.header("Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:

        annual_income = st.number_input(
            "Annual Income (in thousand dollars)",
            min_value=0.0,
            max_value=300.0,
            value=50.0
        )

    with col2:

        spending_score = st.slider(
            "Spending Score",
            min_value=1,
            max_value=100,
            value=50
        )

    if st.button(
        "Find Customer Cluster",
        use_container_width=True
    ):

       

        new_customer = pd.DataFrame(
            [[annual_income, spending_score]],
            columns=features
        )

     

        scaled_customer = scaler.transform(
            new_customer
        )

      

        cluster = int(
            kmeans.predict(scaled_customer)[0]
        )

        st.divider()

        st.subheader("Customer Segmentation Result")

        st.success(
            f"This customer belongs to Cluster {cluster}"
        )

        st.metric(
            "Assigned Cluster",
            f"Cluster {cluster}"
        )

        

        st.subheader("Average Cluster Profile")

        profile = cluster_profiles.loc[cluster]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Average Income",
            f"{profile['Annual Income (k$)']:.2f} k$"
        )

        col2.metric(
            "Average Spending",
            f"{profile['Spending Score (1-100)']:.2f}"
        )

        col3.metric(
            "Average Age",
            f"{profile['Age']:.1f} years"
        )

        st.caption(
            "Cluster IDs are arbitrary. Interpret the group "
            "using its average customer characteristics."
        )



with tab2:

    st.header("Upload Customer Dataset")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        uploaded_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")

        st.dataframe(
            uploaded_df.head(),
            use_container_width=True
        )

      

        missing_features = [
            column for column in features
            if column not in uploaded_df.columns
        ]

        if missing_features:

            st.error(
                f"Missing required columns: {missing_features}"
            )

        elif st.button("Segment All Customers"):

            customer_features = uploaded_df[features].copy()

            # Convert feature columns to numeric

            for column in features:

                customer_features[column] = pd.to_numeric(
                    customer_features[column],
                    errors="coerce"
                )

            if customer_features.isnull().any().any():

                st.error(
                    "The required feature columns contain "
                    "missing or non-numeric values. Please clean "
                    "the CSV and upload it again."
                )

            else:


                scaled_data = scaler.transform(
                    customer_features
                )



                uploaded_df["Cluster"] = kmeans.predict(
                    scaled_data
                )

                st.success(
                    "Customer segmentation completed!"
                )

                st.subheader("Segmented Customer Data")

                st.dataframe(
                    uploaded_df,
                    use_container_width=True
                )


                csv_data = uploaded_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Segmented Dataset",
                    data=csv_data,
                    file_name="segmented_customers.csv",
                    mime="text/csv"
                )



with tab3:

    st.header("Customer Cluster Visualization")


    st.subheader("Number of Customers in Each Cluster")

    cluster_counts = (
        training_data["Cluster"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(cluster_counts)


    st.subheader("Customer Segmentation Visualization")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=training_data,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="Set1",
        s=100,
        ax=ax
    )

    ax.set_title("K-Means Customer Segmentation")

    st.pyplot(fig)

    plt.close(fig)


    st.subheader("Cluster Profiles")

    st.dataframe(
        cluster_profiles.round(2),
        use_container_width=True
    )
