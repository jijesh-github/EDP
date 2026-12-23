import pandas as pd

from services.mapping import (
    VOCAB,
    VOCAB_SET,
    icd_class,
    map_syndromes,
    normalise,
    normalise_unique,
    text_class,
)


def test_vocab_set_matches_vocab():
    # Ensure VOCAB_SET contains the exact same words as VOCAB.
    assert VOCAB_SET == set(VOCAB)


def test_normalise_cases():
    # Check lowercasing, typo repair, punctuation cleanup, unknown words, and missing values.
    assert normalise("DENGUE FEVER") == "dengue fever"
    assert normalise("dengeu fever") == "dengue fever"
    assert normalise("Loose stools (acute)") == "loose stools acute"
    assert normalise("Zeeq-un-nafas") == "zeeq-un-nafas"
    assert normalise(None) == ""
    assert normalise(float("nan")) == ""


def test_normalise_unique_preserves_length_and_index():
    # Use a custom index with repeated text and missing values to verify mapping back.
    series = pd.Series(
        [
            "DENGUE FEVER",
            "dengeu fever",
            "DENGUE FEVER",
            None,
            "Loose stools (acute)",
            float("nan"),
        ],
        index=[10, 20, 30, 40, 50, 60],
    )

    result = normalise_unique(series)

    assert len(result) == len(series)
    assert list(result.index) == list(series.index)
    assert list(result) == [
        "dengue fever",
        "dengue fever",
        "dengue fever",
        "",
        "loose stools acute",
        "",
    ]


def test_icd_class():
    # Check syndrome ranges, case-insensitivity, sub-codes, vague/none, and invalid inputs.
    assert icd_class("A90") == "AFIR"
    assert icd_class("A92.0") == "AFIR"
    assert icd_class("a91") == "AFIH"
    assert icd_class("B54") == "AFIH"
    assert icd_class("A09") == "ENTERIC"
    assert icd_class("R19.7") == "ENTERIC"
    assert icd_class("J11.1") == "ILI"
    assert icd_class("U07.1") == "ILI"
    assert icd_class("R50.9") == "VAGUE"
    assert icd_class("B34.9") == "VAGUE"
    assert icd_class("I10") == "NONE"
    assert icd_class("J45.9") == "NONE"
    assert icd_class("") is None
    assert icd_class(None) is None
    assert icd_class(float("nan")) is None
    assert icd_class("XYZ") is None


def test_text_class():
    # Check exclusion, priority over rash, enteric, ILI (direct vs fever-paired), fever, and none.
    assert text_class("tamaka shwasa") == "EXCL"
    assert text_class("drug rash") == "EXCL"
    assert text_class("severe dengue") == "AFIH"
    assert text_class("dengue haemorrhagic fever") == "AFIH"
    assert text_class("scrub typhus with complications") == "AFIH"
    assert text_class("dengue fever") == "AFIR"
    assert text_class("viral fever with rash") == "AFIR"
    assert text_class("acute gastroenteritis") == "ENTERIC"
    assert text_class("atisara with chardi") == "ENTERIC"
    assert text_class("influenza") == "ILI"
    assert text_class("jwara with kasa") == "ILI"
    assert text_class("fever with cough") == "ILI"
    assert text_class("kasa") is None
    assert text_class("pratishyaya") is None
    assert text_class("viral fever") == "FEVER"
    assert text_class("hypertension") is None


def test_map_syndromes():
    # Cover ICD rules, text overrides, symptom escalation, vague resolution, and NaN handling.
    raw = pd.DataFrame(
        [
            {
                "diagnosis_text": "Dengue fever",
                "diagnosis_code": "A90",
                "temperature_c": 38.5,
                "rash": 1,
                "bleeding": 0,
                "cough": 0,
                "diarrhoea_or_vomiting": 0,
                "platelet_count": 150000,
            },
            {
                "diagnosis_text": "Dengue fever",
                "diagnosis_code": "A90",
                "temperature_c": 39.0,
                "rash": 1,
                "bleeding": 1,
                "cough": 0,
                "diarrhoea_or_vomiting": 0,
                "platelet_count": 140000,
            },
            {
                "diagnosis_text": "Dengue fever",
                "diagnosis_code": "A90",
                "temperature_c": 38.8,
                "rash": 1,
                "bleeding": 0,
                "cough": 0,
                "diarrhoea_or_vomiting": 0,
                "platelet_count": 60000,
            },
            {
                "diagnosis_text": "Viral fever",
                "diagnosis_code": "R50.9",
                "temperature_c": 38.2,
                "rash": 1,
                "bleeding": 0,
                "cough": 0,
                "diarrhoea_or_vomiting": 0,
                "platelet_count": float("nan"),
            },
            {
                "diagnosis_text": "Viral fever",
                "diagnosis_code": "R50.9",
                "temperature_c": 38.9,
                "rash": 0,
                "bleeding": 1,
                "cough": 0,
                "diarrhoea_or_vomiting": 0,
                "platelet_count": float("nan"),
            },
            {
                "diagnosis_text": "Viral fever",
                "diagnosis_code": "R50.9",
                "temperature_c": 38.0,
                "rash": float("nan"),
                "bleeding": float("nan"),
                "cough": float("nan"),
                "diarrhoea_or_vomiting": float("nan"),
                "platelet_count": float("nan"),
            },
            {
                "diagnosis_text": "Viral fever",
                "diagnosis_code": "",
                "temperature_c": 38.1,
                "rash": 0,
                "bleeding": 0,
                "cough": 1,
                "diarrhoea_or_vomiting": 0,
                "platelet_count": float("nan"),
            },
            {
                "diagnosis_text": "Hypertension",
                "diagnosis_code": "I10",
                "temperature_c": 36.8,
                "rash": 0,
                "bleeding": 0,
                "cough": 0,
                "diarrhoea_or_vomiting": 0,
                "platelet_count": float("nan"),
            },
            {
                "diagnosis_text": "drug rash",
                "diagnosis_code": "",
                "temperature_c": 37.0,
                "rash": 1,
                "bleeding": 0,
                "cough": 0,
                "diarrhoea_or_vomiting": 0,
                "platelet_count": float("nan"),
            },
            {
                "diagnosis_text": "Loose stools",
                "diagnosis_code": "R19.7",
                "temperature_c": 37.4,
                "rash": 0,
                "bleeding": 0,
                "cough": 0,
                "diarrhoea_or_vomiting": 1,
                "platelet_count": float("nan"),
            },
        ]
    )

    snapshot = raw.copy(deep=True)
    mapped = map_syndromes(raw)

    assert list(mapped["rule_syndrome"]) == [
        "AFIR",
        "AFIH",
        "AFIH",
        "AFIR",
        "AFIH",
        "NONE",
        "ILI",
        "NONE",
        "NONE",
        "ENTERIC",
    ]
    assert list(mapped["confident"]) == [
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert "text_norm" in mapped.columns
    pd.testing.assert_frame_equal(raw, snapshot)
