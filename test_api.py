import requests

BASE_URL = "http://127.0.0.1:5000"
TIMEOUT = 10


def print_result(test_name, response):
    print(f"\n--- {test_name} ---")
    print("Status Code:", response.status_code)

    try:
        print("Response:", response.json())
    except ValueError:
        print("Response is not valid JSON.")


def test_home():
    response = requests.get(f"{BASE_URL}/", timeout=TIMEOUT)
    print_result("Home Endpoint", response)

    assert response.status_code == 200
    assert response.json().get("project") == "HealthSense"


def test_health():
    response = requests.get(f"{BASE_URL}/health", timeout=TIMEOUT)
    print_result("Health Endpoint", response)

    assert response.status_code == 200
    data = response.json()

    assert data.get("status") == "ok"
    assert data.get("model_loaded") is True
    assert data.get("vectorizer_loaded") is True


def test_valid_prediction():
    payload = {"symptoms": "I have itching and a skin rash"}

    response = requests.post(f"{BASE_URL}/predict", json=payload, timeout=TIMEOUT)

    print_result("Valid Prediction", response)

    assert response.status_code == 200

    data = response.json()

    assert data.get("status") == "success"
    assert "predicted_category" in data


def test_empty_input():
    response = requests.post(
        f"{BASE_URL}/predict", json={"symptoms": ""}, timeout=TIMEOUT
    )

    print_result("Empty Input", response)

    assert response.status_code == 400


def test_invalid_input_type():
    response = requests.post(
        f"{BASE_URL}/predict", json={"symptoms": 123}, timeout=TIMEOUT
    )

    print_result("Invalid Input Type", response)

    assert response.status_code == 400


def test_missing_symptoms():
    response = requests.post(f"{BASE_URL}/predict", json={}, timeout=TIMEOUT)

    print_result("Missing Symptoms", response)

    assert response.status_code == 400


def test_invalid_json_content_type():
    response = requests.post(
        f"{BASE_URL}/predict",
        data="symptoms=test",
        headers={"Content-Type": "text/plain"},
        timeout=TIMEOUT,
    )

    print_result("Invalid Content Type", response)

    assert response.status_code == 415


def test_long_input():
    response = requests.post(
        f"{BASE_URL}/predict", json={"symptoms": "fever " * 600}, timeout=TIMEOUT
    )

    print_result("Long Input", response)

    assert response.status_code == 413


def test_not_found():
    response = requests.get(f"{BASE_URL}/invalid-route", timeout=TIMEOUT)

    print_result("Invalid Endpoint", response)

    assert response.status_code == 404


if __name__ == "__main__":
    tests = [
        test_home,
        test_health,
        test_valid_prediction,
        test_empty_input,
        test_invalid_input_type,
        test_missing_symptoms,
        test_invalid_json_content_type,
        test_long_input,
        test_not_found,
    ]

    passed = 0
    failed = 0

    print("\n===================================")
    print("       HEALTHSENSE API TESTING")
    print("===================================")

    for test in tests:
        try:
            test()
            passed += 1
            print("Result: PASSED")

        except requests.RequestException as error:
            failed += 1
            print("Result: FAILED")
            print("Connection Error:", error)

        except AssertionError:
            failed += 1
            print("Result: FAILED")
            print("Assertion failed.")

    print("\n===================================")
    print("          TEST SUMMARY")
    print("===================================")
    print(f"Total Tests : {len(tests)}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")

    if failed == 0:
        print("\nAll API checks passed!")
    else:
        print("\nSome API checks failed. Review the errors.")
