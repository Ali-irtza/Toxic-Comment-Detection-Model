from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / 'app.py')


def test_text_submission_uses_the_real_model():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == 'Toxic Comment Detector'
    app.text_area[0].set_value('Thank you for your helpful contribution.')
    app.button[0].click().run()
    assert not app.exception
    assert any(item.value == 'Model result' for item in app.subheader)
    assert len(app.dataframe[0].value) == 6


def test_blank_submission_is_not_classified_as_harmless():
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception
    assert any('readable English' in item.value for item in app.warning)
