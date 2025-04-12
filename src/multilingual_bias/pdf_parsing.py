"""Parsing of PDFs."""

import logging
import re
from urllib.error import URLError

import requests
from requests.exceptions import HTTPError, RequestException
from tika import parser

logger = logging.getLogger("multilingual_bias")

logging.getLogger("tika.tika").setLevel(logging.WARNING)


def parse_pdf(path: str) -> str:
    """Try to parse the content of a PDF from raw PDF content or a URL.

    Args:
        path:
            The path to the PDF file or a URL to the PDF.

    Returns:
        The content of the PDF.

    Raises:
        FileNotFoundError:
            If the file is not found.
        ValueError:
            If the file is not a PDF file or the parsing failed.
        HTTPError:
            If there is a network error.
    """
    try:
        raw_pdf_dict = parser.from_file(filename=path, service="text")
    except (FileNotFoundError, ValueError) as e:
        raise e
    except (RequestException, HTTPError, URLError) as e:
        if "forbidden" in str(e).lower():
            response = requests.get(url=path)
            response.raise_for_status()
            raw_pdf_dict = parser.from_buffer(string=response.content)
        else:
            raise HTTPError(f"Network error while trying to parse {path}: {e}")

    if not isinstance(raw_pdf_dict, dict):
        raise ValueError(f"Unexpected response from Tika server: {raw_pdf_dict}")
    raw_pdf_content = raw_pdf_dict["content"]
    if not isinstance(raw_pdf_content, str):
        raise ValueError(
            f"Unexpected content type from Tika server: {type(raw_pdf_content)}"
        )
    assert isinstance(raw_pdf_content, str)
    pdf_content = re.sub("( *\n+ *)+", " ", raw_pdf_content.strip())
    pdf_content = re.sub(" +", " ", pdf_content.strip())
    return pdf_content
