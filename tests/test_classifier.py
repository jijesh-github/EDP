import pandas as pd

from services.classifier import (
    feature_text,
    map_with_classifier,
    train_classifier,
)


def _sample_df() -> pd.DataFrame:
    """Small hand-made dataset covering missing, boundary, and mixed-system rows."""
    return pd.DataFrame(
        [
            {
                "text_norm": "dengue fever",
                "temperature_c": float("nan"),
                "platelet_count": 60000,
                "system": "Allopathic",
                "rash": 1,
                "bleeding": float("nan"),
                "cough": 0,
                "diarrhoea_or_vomiting": 1,
                "rule_syndrome": "AFIH",
                "confident": True,
                "true_syndrome": "AFIH",
            },
            {
                "text_norm": "viral fever",
                "temperature_c": 38.2,
                "platelet_count": float("nan"),
                "system": "Ayurveda",
                "rash": 0,
                "bleeding": 0,
                "cough": 1,
                "diarrhoea_or_vomiting": 0,
                "rule_syndrome": "NONE",
                "confident": False,
                "true_syndrome": "ILI",
            },
            {
                "text_norm": "acute gastroenteritis",
                "temperature_c": 37.0,
                "platelet_count": 200000,
                "system": "Unani",
                "rash": 0,
                "bleeding": 0,
                "cough": 0,
                "diarrhoea_or_vomiting": 1,
                "rule_syndrome": "ENTERIC",
                "confident": True,
                "true_syndrome": "ENTERIC",
            },
        ]
    )


def test_feature_text_tokens():
    # Confirm text, vitals, system, and symptom tokens format accurately with blanks handled.
    tokens = feature_text(_sample_df())
    assert list(tokens) == [
        "dengue fever temp_na plt_low sys_allopathic rash_1 bleed_na cough_0 diar_1",
        "viral fever temp_hi plt_na sys_ayurveda rash_0 bleed_0 cough_1 diar_0",
        "acute gastroenteritis temp_ok plt_ok sys_unani rash_0 bleed_0 cough_0 diar_1",
    ]


def test_train_classifier_fits():
    # Confirm the pipeline trains cleanly on a tiny labelled DataFrame and predicts labels.
    df = _sample_df()
    model = train_classifier(df)
    preds = model.predict(feature_text(df))
    assert len(preds) == len(df)
    assert set(preds).issubset({"AFIH", "ILI", "ENTERIC"})


def test_map_with_classifier_respects_confident_and_does_not_mutate():
    # Confirm confident rows keep rule_syndrome, uncertain rows use the model,
    # and the caller's original DataFrame stays untouched.
    df = _sample_df()
    # Give a deliberately different rule answer on the confident row to prove it is kept.
    df.loc[0, "rule_syndrome"] = "AFIR"
    model = train_classifier(df)
    snapshot = df.copy(deep=True)

    mapped = map_with_classifier(df, model)

    assert mapped.loc[0, "syndrome"] == "AFIR"
    assert mapped.loc[1, "syndrome"] == model.predict(feature_text(df.iloc[[1]]))[0]
    assert mapped.loc[2, "syndrome"] == "ENTERIC"
    pd.testing.assert_frame_equal(df, snapshot)
