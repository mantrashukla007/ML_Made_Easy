import requests
import streamlit as st
import json
import os

# Backend API URL
PRIMARY_API_BASE_URL = os.getenv("ML_BACKEND_API_URL", "http://127.0.0.1:5000/api").rstrip("/")
API_BASE_URLS = [PRIMARY_API_BASE_URL]
if "localhost" in PRIMARY_API_BASE_URL:
    API_BASE_URLS.append(PRIMARY_API_BASE_URL.replace("localhost", "127.0.0.1"))
elif "127.0.0.1" in PRIMARY_API_BASE_URL:
    API_BASE_URLS.append(PRIMARY_API_BASE_URL.replace("127.0.0.1", "localhost"))

def make_api_request(endpoint, method="GET", data=None, files=None, timeout=30):
    """
    Make an API request to the Flask backend.

    Args:
        endpoint (str): The API endpoint to call (e.g., 'upload').
        method (str): The HTTP method ('GET', 'POST').
        data (dict, optional): JSON data for POST requests.
        files (dict, optional): Files for multipart/form-data POST requests.
        timeout (int): Request timeout in seconds.

    Returns:
        dict: The JSON response from the API, or None on failure.
    """
    last_error = None
    request_method = method.upper()
    if request_method == "GET" and (data is not None or files is not None):
        request_method = "POST"

    for base_url in API_BASE_URLS:
        try:
            url = f"{base_url}/{endpoint}"

            if request_method == "GET":
                response = requests.get(url, timeout=timeout)
            elif request_method == "POST":
                response = requests.post(url, json=data, files=files, timeout=timeout)
            else:
                st.error(f"Unsupported HTTP method: {method}")
                return None

            response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)

            return response.json()

        except requests.exceptions.ConnectionError as e:
            last_error = e
            continue
        except requests.exceptions.HTTPError as e:
            try:
                error_details = e.response.json().get('error', e.response.text)
            except Exception:
                error_details = e.response.text
            st.error(f"API Error ({e.response.status_code}): {error_details}")
            return None
        except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
            st.error(f"An unexpected error occurred: {str(e)}")
            return None

    st.error("❌ Cannot connect to backend API. Please ensure the Flask server is running on port 5000.")
    if last_error:
        st.caption(f"Connection detail: {last_error}")
    return None