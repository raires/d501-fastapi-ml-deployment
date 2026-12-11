import requests


API_URL = "http://127.0.0.1:8000"

get_response = requests.get(API_URL, timeout=10)
print(f"GET status: {get_response.status_code}")
print(f"GET response: {get_response.json()}")

data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

post_response = requests.post(
    f"{API_URL}/data/",
    json=data,
    timeout=10,
)
print(f"POST status: {post_response.status_code}")
print(f"POST response: {post_response.json()}")
