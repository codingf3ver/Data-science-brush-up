#!/usr/bin/env python3
"""
Test script for Face Verification API
"""

import requests
import json
import sys
from pathlib import Path

BASE_URL = "http://localhost:8000/api"

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

def print_success(message):
    print(f"{Colors.GREEN}✓ {message}{Colors.END}")

def print_error(message):
    print(f"{Colors.RED}✗ {message}{Colors.END}")

def print_info(message):
    print(f"{Colors.BLUE}ℹ {message}{Colors.END}")

def print_warning(message):
    print(f"{Colors.YELLOW}⚠ {message}{Colors.END}")

def test_register(username, email, password):
    """Test user registration"""
    print_info(f"Testing registration for user: {username}")

    data = {
        "username": username,
        "email": email,
        "password": password,
        "password_confirm": password,
        "first_name": "Test",
        "last_name": "User"
    }

    response = requests.post(f"{BASE_URL}/register/", json=data)

    if response.status_code == 201:
        result = response.json()
        print_success(f"Registration successful: User ID {result['user_id']}")
        return True
    else:
        print_error(f"Registration failed: {response.status_code}")
        print(response.json())
        return False

def test_login(username, password):
    """Test user login"""
    print_info(f"Testing login for user: {username}")

    data = {
        "username": username,
        "password": password
    }

    response = requests.post(f"{BASE_URL}/login/", json=data)

    if response.status_code == 200:
        result = response.json()
        print_success(f"Login successful: {result['user']['username']}")
        return response.cookies
    else:
        print_error(f"Login failed: {response.status_code}")
        print(response.json())
        return None

def test_enroll_face(cookies, image_paths):
    """Test face enrollment"""
    print_info(f"Testing face enrollment with {len(image_paths)} images")

    files = []
    for path in image_paths:
        if Path(path).exists():
            files.append(('images', open(path, 'rb')))
        else:
            print_warning(f"Image not found: {path}")

    if not files:
        print_error("No valid image files found")
        return False

    response = requests.post(
        f"{BASE_URL}/profile/enroll_face/",
        files=files,
        cookies=cookies
    )

    for _, file_obj in files:
        file_obj.close()

    if response.status_code == 201:
        result = response.json()
        print_success(f"Face enrollment successful: {result['message']}")
        print(f"  Enrolled: {len(result['enrolled_images'])} faces")
        if result.get('errors'):
            print_warning(f"  Errors: {result['errors']}")
        return True
    else:
        print_error(f"Face enrollment failed: {response.status_code}")
        print(response.json())
        return False

def test_verify_face(cookies, selfie_path):
    """Test face verification"""
    print_info(f"Testing face verification with selfie: {selfie_path}")

    if not Path(selfie_path).exists():
        print_error(f"Selfie image not found: {selfie_path}")
        return False

    with open(selfie_path, 'rb') as f:
        files = {'selfie': f}
        response = requests.post(
            f"{BASE_URL}/profile/verify_face/",
            files=files,
            cookies=cookies
        )

    if response.status_code == 200:
        result = response.json()
        if result.get('verified'):
            print_success(f"Face verification successful!")
            print(f"  Similarity: {result.get('similarity', 0):.2f}%")
            print(f"  Confidence: {result.get('confidence', 0):.2f}%")
        else:
            print_warning(f"Face not verified: {result.get('message')}")
        return result.get('verified', False)
    else:
        print_error(f"Face verification failed: {response.status_code}")
        print(response.json())
        return False

def test_verification_history(cookies):
    """Test getting verification history"""
    print_info("Testing verification history")

    response = requests.get(
        f"{BASE_URL}/profile/verification_history/",
        cookies=cookies
    )

    if response.status_code == 200:
        history = response.json()
        print_success(f"Retrieved {len(history)} verification logs")
        for log in history[:3]:
            print(f"  - {log['status']} at {log['timestamp']}")
        return True
    else:
        print_error(f"Failed to get history: {response.status_code}")
        return False

def main():
    print(f"\n{Colors.BLUE}{'='*60}")
    print("Face Verification API Test Suite")
    print(f"{'='*60}{Colors.END}\n")

    # Test credentials
    username = f"testuser_{int(Path().absolute().name[-3:], 36)}"
    email = f"{username}@example.com"
    password = "TestPassword123!"

    print_info(f"Base URL: {BASE_URL}")
    print_info(f"Test User: {username}\n")

    # Check if server is running
    try:
        response = requests.get(BASE_URL.replace('/api', ''))
        print_success("Server is running\n")
    except requests.exceptions.ConnectionError:
        print_error("Server is not running. Please start with: python manage.py runserver")
        sys.exit(1)

    # Run tests
    results = []

    print(f"\n{Colors.YELLOW}1. Testing User Registration{Colors.END}")
    results.append(test_register(username, email, password))

    print(f"\n{Colors.YELLOW}2. Testing User Login{Colors.END}")
    cookies = test_login(username, password)
    results.append(cookies is not None)

    if cookies:
        print(f"\n{Colors.YELLOW}3. Testing Face Enrollment{Colors.END}")
        print_warning("Note: This test requires actual face images")
        print_info("Please provide image paths or skip (press Enter)")

        image_paths = []
        for i in range(3):
            path = input(f"  Image {i+1} path (or Enter to skip): ").strip()
            if path:
                image_paths.append(path)

        if image_paths:
            results.append(test_enroll_face(cookies, image_paths))

            print(f"\n{Colors.YELLOW}4. Testing Face Verification{Colors.END}")
            selfie_path = input("  Selfie path (or Enter to skip): ").strip()

            if selfie_path:
                results.append(test_verify_face(cookies, selfie_path))

                print(f"\n{Colors.YELLOW}5. Testing Verification History{Colors.END}")
                results.append(test_verification_history(cookies))
        else:
            print_warning("Skipping face enrollment and verification tests")

    # Summary
    print(f"\n{Colors.BLUE}{'='*60}")
    print("Test Summary")
    print(f"{'='*60}{Colors.END}")

    passed = sum(results)
    total = len(results)

    print(f"\nTests Passed: {passed}/{total}")

    if passed == total:
        print_success("All tests passed! ✨")
    elif passed > 0:
        print_warning("Some tests passed")
    else:
        print_error("All tests failed")

    print()

if __name__ == "__main__":
    main()
