from src.data.preprocessor import build_preprocessor, prepare_features


def test_prepare_features(sample_df):
    X, y = prepare_features(sample_df)
    assert len(X) == len(sample_df)
    assert len(y) == len(sample_df)
    assert "grade" not in X.columns


def test_preprocessor_fit_transform(sample_df):
    X, y = prepare_features(sample_df)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] == X.shape[1]
