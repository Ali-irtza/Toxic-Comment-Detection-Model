"""Bounded local OCR; extracted text is reviewed before classification."""
from io import BytesIO
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000


def read_image(content):
    if not content or len(content) > MAX_BYTES:
        raise ValueError('Choose a PNG or JPEG image smaller than 8 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            image = Image.open(BytesIO(content))
            if image.format not in {'PNG', 'JPEG'}:
                raise ValueError('Only PNG and JPEG images are supported.')
            if image.width * image.height > MAX_PIXELS:
                raise ValueError('Choose an image with at most 12 million pixels.')
            image.load()
            return ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError('This image could not be read. Try another PNG or JPEG.') from exc


def extract_text(content):
    import pytesseract
    image = read_image(content)
    gray = ImageOps.autocontrast(ImageOps.grayscale(image))
    # Keep low-confidence words visible: silently dropping them can change meaning.
    try:
        return pytesseract.image_to_string(gray, lang='eng', config='--psm 6', timeout=12).strip()
    except pytesseract.TesseractNotFoundError as exc:
        raise ValueError('OCR needs Tesseract installed. Text input is still available.') from exc
    except (RuntimeError, pytesseract.TesseractError) as exc:
        raise ValueError('OCR could not finish. Try a smaller, clearer image or paste the text.') from exc
