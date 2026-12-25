"""Review text or extract it from an image, then classify six toxicity labels."""
import hashlib
import json

import pandas as pd
import streamlit as st

from toxicity.model import MAX_TEXT, ROOT, classify
from toxicity.ocr import extract_text, read_image

st.set_page_config(page_title='Toxic Comment Detector', page_icon='🔎', layout='centered')
st.markdown('''<style>
.block-container{max-width:950px;padding-top:2.5rem}
h1{letter-spacing:-.04rem}
</style>''', unsafe_allow_html=True)
st.title('Toxic Comment Detector')
st.write('Explore six toxicity categories in English comments or text inside an image.')
st.caption('Local OCR + machine learning · No API key required')


def show_result(text):
    try:
        result = classify(text)
    except ValueError as exc:
        st.warning(str(exc))
        return
    except Exception:
        st.error('The classifier could not load. Check the model artifacts and installed dependencies.')
        return
    flagged = [row['name'] for row in result if row['flagged']]
    st.subheader('Model result')
    if flagged:
        st.write('**Flagged categories:** ' + ', '.join(flagged))
    else:
        st.info('No categories flagged by this model. This does not establish that the comment is harmless.')
    st.dataframe(pd.DataFrame([{'Category': r['name'], 'Result': 'Flagged' if r['flagged'] else 'Not flagged'}
                               for r in result]), hide_index=True, use_container_width=True)
    with st.expander('Decision scores'):
        st.caption('SVM margins are distances from a decision boundary, not probabilities or confidence percentages. A score above zero flags a label. Scores are not comparable across labels.')
        st.dataframe(pd.DataFrame([{'Category': r['name'], 'SVM margin': round(r['margin'], 3)} for r in result]),
                     hide_index=True, use_container_width=True)
    st.caption('A statistical prediction, not a judgment about a person. Context, quotations, identity terms and OCR mistakes can cause errors.')


text_tab, image_tab = st.tabs(['Type or paste text', 'Text from an image'])
with text_tab:
    with st.form('text_form'):
        comment = st.text_area('English comment', placeholder='Paste a comment to analyze…', max_chars=MAX_TEXT, height=150)
        analyze = st.form_submit_button('Analyze text', type='primary')
    if analyze:
        show_result(comment)

with image_tab:
    st.write('Upload a clear screenshot, extract the text, then review it before analyzing.')
    upload = st.file_uploader('PNG or JPEG · up to 8 MB and 12 million pixels', type=['png', 'jpg', 'jpeg'])
    if st.button('Try sample image'):
        st.session_state.use_sample_image = True
    content = upload.getvalue() if upload is not None else (
        (ROOT / 'samples/clear-comment.png').read_bytes() if st.session_state.get('use_sample_image') else None)
    if content is not None:
        digest = hashlib.sha256(content).hexdigest()
        if st.session_state.get('image_digest') != digest:
            st.session_state.image_digest = digest
            st.session_state.review_text = ''
        try:
            image = read_image(content)
            st.image(image, caption='Uploaded image', width=500)
            if st.button('Extract text'):
                with st.spinner('Reading the image…'):
                    extracted = extract_text(content)
                st.session_state.review_text = extracted[:MAX_TEXT]
                if len(extracted) > MAX_TEXT:
                    st.warning('Extracted text exceeded the limit. Only the first 5,000 characters are shown.')
                if not extracted:
                    st.warning('No readable text was found. Try a clearer image or paste the text.')
            with st.form('image_form'):
                reviewed = st.text_area('Review and correct extracted text', key='review_text', max_chars=MAX_TEXT, height=150)
                analyze_image = st.form_submit_button('Analyze reviewed text', type='primary')
            if analyze_image:
                show_result(reviewed)
        except ValueError as exc:
            st.warning(str(exc))

with st.expander('About the model and evaluation'):
    st.write('TF-IDF word features with six one-vs-rest linear SVM classifiers, trained on Jigsaw Wikipedia comments. The application classifies the text you provide without rewriting its grammar or silently discarding low-confidence OCR words.')
    try:
        report = json.loads((ROOT / 'docs/metrics.json').read_text())
        cols = st.columns(3)
        for column, key, label in zip(cols, ['micro_f1', 'macro_f1', 'subset_accuracy'], ['Micro F1', 'Macro F1', 'Exact-match accuracy']):
            column.metric(label, f"{report['metrics'][key]:.3f}")
        st.caption(f"Text-only holdout: {report['holdout_rows']:,} comments. Duplicate text groups do not cross the split. OCR accuracy is evaluated separately on simple fixtures, not on this dataset.")
    except (OSError, KeyError, ValueError):
        st.caption('See the repository for the evaluation report.')
    st.markdown('[Evaluation and limitations](https://github.com/Ali-irtza/Toxic-Comment-Detection-Model/blob/main/docs/MODEL_CARD.md)')

st.caption('English portfolio demo · Text and images are processed on the app server without an external AI API. The app does not save submissions; hosting services may retain technical logs. Avoid uploading private information.')
st.markdown('[Source code](https://github.com/Ali-irtza/Toxic-Comment-Detection-Model) · Original project: Ali Irtza and Saad Naseer')
