import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from lime.lime_tabular import LimeTabularExplainer
import eli5
import requests
import io


st.set_page_config(
    page_title="Explainable AI Dashboard",
    page_icon="🧠",
    layout="wide"
)


@st.cache_data(show_spinner=False)
def load_data():
    # Load adult dataset directly from UCI ML Repository (avoids SHAP's permission issues)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    column_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education_num', 'marital_status',
        'occupation', 'relationship', 'race', 'sex', 'capital_gain', 'capital_loss',
        'hours_per_week', 'native_country', 'income'
    ]

    try:
        X = pd.read_csv(url, names=column_names,
                        na_values='?', skipinitialspace=True)
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        st.stop()

    # Separate features and target
    y = (X['income'].str.strip() == '>50K').astype(int)
    X = X.drop('income', axis=1)

    X_encoded = X.copy()
    encoders = {}
    for col in X_encoded.columns:
        if X_encoded[col].dtype == 'object':
            encoder = LabelEncoder()
            X_encoded[col] = encoder.fit_transform(
                X_encoded[col].astype(str).fillna('unknown'))
            encoders[col] = encoder

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42
    )
    return X, y, X_encoded, X_train, X_test, y_train, y_test, encoders


@st.cache_resource(show_spinner=False)
def train_model(X_train, y_train):
    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    return model


@st.cache_resource(show_spinner=False)
def build_explainers(_model, X_train, X_test):
    explainer = shap.TreeExplainer(_model)
    X_shap = X_test.sample(n=min(100, len(X_test)), random_state=42)
    lime_explainer = LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=X_train.columns.tolist(),
        class_names=['<=50K', '>50K'],
        mode='classification',
        random_state=42,
        verbose=False
    )
    return explainer, X_shap, lime_explainer


@st.cache_data(show_spinner=False)
def compute_shap_values(_explainer, X_shap):
    return _explainer.shap_values(X_shap)


def plot_shap_summary(shap_values, X_shap):
    plt.figure(figsize=(10, 5))
    shap.summary_plot(shap_values[:, :, 1], X_shap,
                      plot_type='bar', show=False)
    st.pyplot(plt.gcf())
    plt.close()


def plot_shap_beeswarm(shap_values, X_shap):
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values[:, :, 1], X_shap, show=False)
    st.pyplot(plt.gcf())
    plt.close()


def plot_force_plot(explainer, sample):
    plt.figure(figsize=(10, 3))
    sample_df = sample.to_frame().T
    sample_shap = explainer.shap_values(sample_df)
    shap.force_plot(
        explainer.expected_value[1],
        sample_shap[0, :, 1],
        sample_df,
        matplotlib=True,
        show=False
    )
    st.pyplot(plt.gcf())
    plt.close()


def get_lime_html(lime_explainer, model, sample):
    lime_exp = lime_explainer.explain_instance(
        data_row=sample.values,
        predict_fn=model.predict_proba,
        num_features=10,
        num_samples=200
    )
    return lime_exp.as_html()


def get_eli5_html(model, sample, feature_names):
    explanation = eli5.explain_prediction(
        model,
        sample,
        feature_names=feature_names,
        target_names=['<=50K', '>50K']
    )
    return eli5.format_as_html(explanation)


@st.cache_data(show_spinner=False)
def build_pdp_plot(_model, X_test, feature_name):
    from sklearn.inspection import PartialDependenceDisplay
    X_plot = X_test.sample(n=min(200, len(X_test)), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    PartialDependenceDisplay.from_estimator(
        _model, X_plot, [feature_name], ax=ax)
    plt.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def build_ice_plot(_model, X_test, feature_name):
    from sklearn.inspection import PartialDependenceDisplay
    X_plot = X_test.sample(n=min(200, len(X_test)), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    PartialDependenceDisplay.from_estimator(
        _model,
        X_plot,
        [feature_name],
        kind='both',
        subsample=50,
        random_state=42,
        ax=ax
    )
    plt.tight_layout()
    return fig


def main():
    st.markdown(
        """
        <div style='padding: 1rem; border-radius: 1rem; background: linear-gradient(135deg, #4f46e5 0%, #22c55e 100%); color: white;'>
            <h1 style='margin: 0;'>Explainable AI Dashboard</h1>
            <p style='margin: 0.2rem 0 0;'>Interactive visual explanations for the Adult Income model using SHAP, LIME, and ELI5.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    X, y, X_encoded, X_train, X_test, y_train, y_test, encoders = load_data()
    model = train_model(X_train, y_train)
    explainer, X_shap, lime_explainer = build_explainers(
        model, X_train, X_test)

    st.sidebar.header("Controls")
    section = st.sidebar.radio(
        "Select view",
        ["Overview", "Global Explainability",
            "Local Explanation", "Feature Analysis"]
    )
    sample_index = st.sidebar.slider(
        "Select test instance", 0, len(X_test) - 1, 10
    )
    selected_feature = st.sidebar.selectbox(
        "Choose feature for PDP/ICE",
        options=X_train.columns.tolist()
    )

    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    class_counts = pd.Series(y, name='income').value_counts()

    with st.expander("Project Summary", expanded=False):
        st.markdown(
            "This dashboard uses a Decision Tree classifier on the Adult Income dataset, then explains its predictions with SHAP, LIME, and ELI5."
        )

    if section == "Overview":
        col1, col2, col3 = st.columns(3)
        col1.metric("Train samples", X_train.shape[0])
        col2.metric("Test samples", X_test.shape[0])
        col3.metric("Model accuracy", f"{accuracy:.2%}")

        st.markdown("### Dataset distribution")
        st.bar_chart(class_counts)

        st.markdown("### Sample data preview")
        st.dataframe(X.head(8), use_container_width=True)

    elif section == "Global Explainability":
        with st.spinner("Computing SHAP explanations..."):
            shap_values = compute_shap_values(explainer, X_shap)
            st.markdown("### SHAP global importance")
            plot_shap_summary(shap_values, X_shap)

            st.markdown("### SHAP beeswarm interpretation")
            plot_shap_beeswarm(shap_values, X_shap)

        st.markdown("### ELI5 global feature ranking")
        eli5_html = eli5.format_as_html(eli5.explain_weights(
            model, feature_names=X_train.columns.tolist()))
        components.html(eli5_html, height=420, scrolling=True)

    elif section == "Local Explanation":
        st.markdown(f"### Test instance #{sample_index}")
        sample = X_test.iloc[sample_index]
        sample_values = pd.DataFrame(sample).T
        st.dataframe(sample_values, use_container_width=True)

        pred_prob = model.predict_proba(sample.values.reshape(1, -1))[0, 1]
        pred_label = '>50K' if pred_prob >= 0.5 else '<=50K'
        st.metric("Predicted label", pred_label,
                  delta=f"{pred_prob:.2%} probability")

        st.markdown("#### SHAP force plot")
        plot_force_plot(explainer, sample)

        st.markdown("#### LIME local explanation")
        lime_html = get_lime_html(lime_explainer, model, sample)
        components.html(lime_html, height=500, scrolling=True)

        st.markdown("#### ELI5 local breakdown")
        eli5_local_html = get_eli5_html(
            model, sample, X_train.columns.tolist())
        components.html(eli5_local_html, height=500, scrolling=True)

    elif section == "Feature Analysis":
        st.markdown(f"### Partial Dependence Plot for {selected_feature}")
        pdp_fig = build_pdp_plot(model, X_test, selected_feature)
        st.pyplot(pdp_fig)

        st.markdown(f"### ICE + PDP for {selected_feature}")
        ice_fig = build_ice_plot(model, X_test, selected_feature)
        st.pyplot(ice_fig)

    st.markdown("---")
    st.caption(
        "Built with Streamlit, SHAP, LIME, and ELI5 for a polished explainable AI demo.")


if __name__ == '__main__':
    main()
