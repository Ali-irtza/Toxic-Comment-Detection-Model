from io import BytesIO
import shutil

from PIL import Image, ImageDraw, ImageFont
import pytest

from toxicity.ocr import extract_text, read_image


def fixture_image():
    image = Image.new('RGB', (1050, 140), 'white')
    font = ImageFont.truetype('DejaVuSans.ttf', 36)
    ImageDraw.Draw(image).text((25, 40), 'Thank you for your helpful comment.', font=font, fill='black')
    output = BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()


def test_real_ocr_reads_a_clear_original_fixture():
    if not shutil.which('tesseract'):
        pytest.skip('Tesseract is not installed')
    text = extract_text(fixture_image())
    assert 'helpful comment' in text.casefold()


@pytest.mark.parametrize('content', [b'not an image', b'', b'x' * (8 * 1024 * 1024 + 1)])
def test_bad_uploads_are_rejected(content):
    with pytest.raises(ValueError):
        read_image(content)


def test_oversized_dimensions_are_rejected():
    output = BytesIO()
    Image.new('L', (4000, 3100)).save(output, format='PNG')
    with pytest.raises(ValueError, match='pixels'):
        read_image(output.getvalue())
