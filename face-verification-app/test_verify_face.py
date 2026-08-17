#!/usr/bin/env python3
"""
Test script for face verification endpoint
Tests authentication and CSRF handling
"""

import requests
import sys

BASE_URL = "http://localhost:8000"

def test_login(username, password):
    """Test login and get session"""
    print(f"\n1. Testing login for user: {username}")

    response = requests.post(
        f"{BASE_URL}/api/login/",
        json={"username": username, "password": password}
    )

    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")

    if response.status_code == 200:
        print("   ✅ Login successful!")
        return response.cookies
    else:
        print("   ❌ Login failed!")
        return None

def test_profile_access(cookies):
    """Test if user can access profile endpoint"""
    print("\n2. Testing profile access (authentication check)")

    response = requests.get(
        f"{BASE_URL}/api/profile/",
        cookies=cookies
    )

    print(f"   Status: {response.status_code}")

    if response.status_code == 200:
        print("   ✅ Profile access successful - user is authenticated!")
        return True
    elif response.status_code == 403:
        print("   ❌ 403 Forbidden - authentication issue!")
        return False
    else:
        print(f"   ❌ Unexpected status code: {response.status_code}")
        return False

def test_verify_face(cookies, image_path=None):
    """Test face verification endpoint"""
    print("\n3. Testing face verification endpoint")

    if image_path:
        print(f"   Using image: {image_path}")
        try:
            with open(image_path, 'rb') as f:
                files = {'selfie': f}
                response = requests.post(
                    f"{BASE_URL}/api/profile/verify_face/",
                    files=files,
                    cookies=cookies
                )
        except FileNotFoundError:
            print(f"   ❌ Image file not found: {image_path}")
            return
    else:
        print("   Testing without image (will fail validation, but checks auth)")
        response = requests.post(
            f"{BASE_URL}/api/profile/verify_face/",
            cookies=cookies
        )

    print(f"   Status: {response.status_code}")

    if response.status_code == 403:
        print("   ❌ 403 Forbidden Error - CSRF or Authentication issue!")
        print(f"   Response: {response.text}")
        return False
    elif response.status_code == 400:
        print("   ⚠️  400 Bad Request - Authentication OK, but validation failed")
        print(f"   Response: {response.json()}")
        return True  # Auth works, just missing/invalid image
    elif response.status_code == 200:
        print("   ✅ 200 OK - Verification successful!")
        print(f"   Response: {response.json()}")
        return True
    elif response.status_code == 401:
        print("   ⚠️  401 Unauthorized - Face not verified (but endpoint works)")
        print(f"   Response: {response.json()}")
        return True  # Auth works, verification failed
    else:
        print(f"   ❌ Unexpected status code: {response.status_code}")
        print(f"   Response: {response.text}")
        return False

def main():
    print("=" * 60)
    print("Face Verification API Test")
    print("=" * 60)

    # Get credentials
    if len(sys.argv) >= 3:
        username = sys.argv[1]
        password = sys.argv[2]
        image_path = sys.argv[3] if len(sys.argv) > 3 else None
    else:
        print("\nUsage: python test_verify_face.py <username> <password> [image_path]")
        print("\nUsing default test credentials...")
        username = "testuser"
        password = "Test123!"
        image_path = None

    # Test sequence
    cookies = test_login(username, password)
    if not cookies:
        print("\n❌ Cannot proceed without successful login")
        sys.exit(1)

    is_authenticated = test_profile_access(cookies)
    if not is_authenticated:
        print("\n❌ Authentication check failed")
        sys.exit(1)

    endpoint_works = test_verify_face(cookies, image_path)

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    if endpoint_works:
        print("✅ Face verification endpoint is accessible!")
        print("   (403 error is fixed)")
        if not image_path:
            print("\n💡 To test full verification flow:")
            print(f"   python test_verify_face.py {username} {password} path/to/selfie.jpg")
    else:
        print("❌ Face verification endpoint still has issues")
        print("\nTroubleshooting:")
        print("1. Make sure server is running: python manage.py runserver")
        print("2. Check CSRF_TRUSTED_ORIGINS in settings.py")
        print("3. Verify CSRF middleware is enabled")
        print("4. Check server logs for detailed error messages")

    print("=" * 60)

if __name__ == "__main__":
    main()
